mod metrics;
mod nginx;
mod ui;

use std::{
    error::Error,
    sync::mpsc,
    time::{Duration, Instant},
};

use crossterm::{
    event::{self, Event, KeyCode, KeyEventKind},
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use ratatui::{backend::CrosstermBackend, Terminal};

const DEFAULT_DCGM: &str = "http://127.0.0.1:9400/metrics";
const DEFAULT_VLLM: &[&str] = &[
    "http://127.0.0.1:8104/metrics",
    "http://127.0.0.1:8107/metrics",
];
const DEFAULT_TRITON: &[&str] = &[
    "http://127.0.0.1:8105/metrics",
    "http://127.0.0.1:8106/metrics",
];

/// The model llm-switch last served, from `~/.config/llm-switch/last`.
fn served_model() -> Option<String> {
    metrics::last_model_path().and_then(|p| metrics::read_last_model(&p))
}

/// Best-effort desktop notification via notify-send. Ignored when the
/// binary is missing or the call fails.
fn notify(message: &str) {
    let _ = std::process::Command::new("notify-send")
        .args(["llmtop alert", message])
        .status();
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    let mut dcgm = DEFAULT_DCGM.to_string();
    let mut vllm: Vec<String> = DEFAULT_VLLM.iter().map(|s| s.to_string()).collect();
    let mut triton: Vec<String> = DEFAULT_TRITON.iter().map(|s| s.to_string()).collect();
    let mut nginx: Option<String> = None;
    let mut interval_ms: u64 = 500;
    let mut once = false;
    let mut watch = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dcgm" => {
                i += 1;
                dcgm = args.get(i).cloned().unwrap_or(dcgm);
            }
            "--vllm" => {
                i += 1;
                if let Some(a) = args.get(i) {
                    vllm = a.split(',').map(|s| s.to_string()).collect();
                }
            }
            "--triton" => {
                i += 1;
                if let Some(a) = args.get(i) {
                    triton = a.split(',').map(|s| s.to_string()).collect();
                }
            }
            "--nginx" => {
                i += 1;
                nginx = args.get(i).cloned();
            }
            "--interval" => {
                i += 1;
                if let Some(a) = args.get(i).and_then(|s| s.parse().ok()) {
                    interval_ms = a;
                }
            }
            "--once" => once = true,
            "--watch" => watch = true,
            "-h" | "--help" => {
                println!("usage: llmtop [--dcgm URL] [--vllm URL1,URL2] [--triton URL1,URL2] [--nginx PATH] [--interval MS] [--once] [--watch]");
                return Ok(());
            }
            other => return Err(format!("unknown argument: {other}").into()),
        }
        i += 1;
    }

    if watch {
        // Alert mode: poll without a UI, print alerts, notify, and exit
        // non-zero on the first triggered condition. Intended for systemd
        // user services.
        let client = reqwest::blocking::Client::new();
        let mut tok_state = metrics::RateState::new();
        let mut hist_state = metrics::HistWindow::new();
        let mut triton_state = metrics::TritonState::new();
        loop {
            let snap = metrics::poll_once(
                &client,
                &dcgm,
                &vllm,
                &triton,
                &mut tok_state,
                &mut hist_state,
                &mut triton_state,
            );
            let alerts = metrics::watch_alerts(&snap.models, &snap.errors, metrics::KV_ALERT_PCT);
            if !alerts.is_empty() {
                for a in &alerts {
                    println!("ALERT: {a}");
                }
                notify(&alerts.join(" | "));
                std::process::exit(1);
            }
            std::thread::sleep(Duration::from_millis(interval_ms));
        }
    }

    if once {
        // Debug mode: poll twice (so tok/s diffs exist) and dump the snapshot.
        let client = reqwest::blocking::Client::new();
        let mut tok_state = metrics::RateState::new();
        let mut hist_state = metrics::HistWindow::new();
        let mut triton_state = metrics::TritonState::new();
        let a = metrics::poll_once(
            &client,
            &dcgm,
            &vllm,
            &triton,
            &mut tok_state,
            &mut hist_state,
            &mut triton_state,
        );
        std::thread::sleep(Duration::from_millis(600));
        let mut b = metrics::poll_once(
            &client,
            &dcgm,
            &vllm,
            &triton,
            &mut tok_state,
            &mut hist_state,
            &mut triton_state,
        );
        b.served_model = served_model();
        metrics::attach_served_models_from_config(&mut b);
        metrics::attach_clients(
            &mut b,
            nginx.as_deref().map(std::path::Path::new),
            &mut nginx::NginxState::new(),
        );
        println!("{b:#?}");
        let _ = a;
        return Ok(());
    }

    // Poller thread: fetch + diff counters, ship snapshots over a channel.
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let client = reqwest::blocking::Client::new();
        let mut tok_state: metrics::RateState = metrics::RateState::new();
        let mut hist_state = metrics::HistWindow::new();
        let mut triton_state = metrics::TritonState::new();
        let mut nginx_state = nginx::NginxState::new();
        let nginx_path = nginx.map(std::path::PathBuf::from);
        loop {
            let started = Instant::now();
            let mut snap = metrics::poll_once(
                &client,
                &dcgm,
                &vllm,
                &triton,
                &mut tok_state,
                &mut hist_state,
                &mut triton_state,
            );
            snap.served_model = served_model();
            metrics::attach_served_models_from_config(&mut snap);
            metrics::attach_clients(&mut snap, nginx_path.as_deref(), &mut nginx_state);
            if tx.send(snap).is_err() {
                break;
            }
            let elapsed = started.elapsed();
            let target = Duration::from_millis(interval_ms);
            if elapsed < target {
                std::thread::sleep(target - elapsed);
            }
        }
    });

    // Terminal setup (with restore on panic).
    enable_raw_mode()?;
    let mut stdout = std::io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let _ = disable_raw_mode();
        let _ = execute!(std::io::stdout(), LeaveAlternateScreen);
        default_hook(info);
    }));

    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;
    let mut state = ui::UiState::default();
    let mut snap = metrics::Snapshot::default();
    let result = run(&mut terminal, &mut state, &mut snap, &rx);

    // Teardown.
    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;
    result
}

fn run(
    terminal: &mut Terminal<CrosstermBackend<std::io::Stdout>>,
    state: &mut ui::UiState,
    snap: &mut metrics::Snapshot,
    rx: &mpsc::Receiver<metrics::Snapshot>,
) -> Result<(), Box<dyn Error>> {
    loop {
        terminal.draw(|f| ui::draw(f, snap, state))?;

        if event::poll(Duration::from_millis(250))? {
            if let Event::Key(key) = event::read()? {
                if key.kind == KeyEventKind::Press {
                    match key.code {
                        KeyCode::Char('q') | KeyCode::Esc => return Ok(()),
                        KeyCode::Char('d') => {
                            state.detail = !state.detail;
                            state.clients = false;
                        }
                        KeyCode::Char('c') => {
                            state.clients = !state.clients;
                            state.detail = false;
                        }
                        _ => {}
                    }
                }
            }
        }

        // Drain all pending snapshots, keep the newest.
        while let Ok(newer) = rx.try_recv() {
            *snap = newer;
        }
    }
}
