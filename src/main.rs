mod alerts;
mod config;
mod metrics;
mod nginx;
mod ui;

use std::{
    error::Error,
    sync::mpsc,
    time::{Duration, Instant},
};

use clap::{CommandFactory, Parser, Subcommand};
use crossterm::{
    event::{self, Event, KeyCode, KeyEventKind},
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use ratatui::{backend::CrosstermBackend, Terminal};

#[derive(Parser, Debug)]
#[command(name = "llmtop", about = "htop-style monitor for local LLM inference")]
struct Cli {
    /// DCGM exporter metrics URL
    #[arg(long, value_name = "URL")]
    dcgm: Option<String>,

    /// vLLM metrics URLs, comma-separated
    #[arg(long, value_name = "URLS")]
    vllm: Option<String>,

    /// Triton metrics URLs, comma-separated
    #[arg(long, value_name = "URLS")]
    triton: Option<String>,

    /// nginx access log for per-client attribution
    #[arg(long, value_name = "PATH")]
    nginx: Option<String>,

    /// Poll interval in milliseconds
    #[arg(long, value_name = "MS")]
    interval: Option<u64>,

    /// Poll once, dump the snapshot, and exit
    #[arg(long)]
    once: bool,

    /// Alert mode: print alerts and exit without a UI
    #[arg(long)]
    watch: bool,

    /// Print the addressable alert metric list and exit
    #[arg(long)]
    print_metrics: bool,

    /// Disable the built-in default alert rules
    #[arg(long)]
    no_default_alerts: bool,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand, Debug, PartialEq)]
enum Command {
    /// Print a shell completion script to stdout
    Completion {
        /// Shell to generate the script for
        shell: clap_complete::Shell,
    },
}

/// The model llm-switch last served, from `~/.config/llm-switch/last`.
fn served_model() -> Option<String> {
    metrics::last_model_path().and_then(|p| metrics::read_last_model(&p))
}

/// Current Unix time in seconds for the alert engine.
fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Best-effort desktop notification via notify-send. Ignored when the
/// binary is missing or the call fails.
fn notify(message: &str) {
    let _ = std::process::Command::new("notify-send")
        .args(["llmtop alert", message])
        .status();
}

fn main() -> Result<(), Box<dyn Error>> {
    // Die silently on SIGPIPE so that piping output into a truncating pipe
    // (for example: llmtop --print-metrics | head) exits quietly instead of
    // panicking inside println!.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }

    let cli = Cli::parse();

    if let Some(Command::Completion { shell }) = cli.command {
        clap_complete::generate(shell, &mut Cli::command(), "llmtop", &mut std::io::stdout());
        return Ok(());
    }

    if cli.print_metrics {
        // Dump the canonical metric list rules can address, for
        // discoverability when writing [[alert]] rules.
        for m in alerts::metric_catalog() {
            println!("{:<16} {:<9} {}", m.name, m.scope.name(), m.description);
        }
        return Ok(());
    }

    // Precedence: CLI flags > config file > built-in defaults.
    let cli_args = config::CliArgs {
        dcgm: cli.dcgm,
        vllm: cli.vllm,
        triton: cli.triton,
        nginx: cli.nginx,
        interval_ms: cli.interval,
    };
    let file = match config::config_path() {
        Some(path) => match config::load(&path) {
            Ok(loaded) => {
                for w in &loaded.warnings {
                    eprintln!("llmtop: warning: {w}");
                }
                Some(loaded.file)
            }
            Err(e) => {
                eprintln!("llmtop: {e}");
                std::process::exit(1);
            }
        },
        None => None,
    };
    let settings = config::resolve(&cli_args, file.as_ref());

    // Validate the alert rules at startup so a bad config fails fast. The
    // TUI poller thread feeds the validated list to the alert engine.
    let active_rules = match config::alert_rules(file.as_ref(), !cli.no_default_alerts) {
        Ok(rules) => rules,
        Err(e) => {
            eprintln!("llmtop: {e}");
            std::process::exit(1);
        }
    };

    let dcgm = settings.dcgm;
    let vllm: Vec<String> = settings.vllm.split(',').map(str::to_string).collect();
    let triton: Vec<String> = settings.triton.split(',').map(str::to_string).collect();
    let nginx = settings.nginx;
    let interval_ms = settings.interval_ms;
    let once = cli.once;
    let watch = cli.watch;

    if watch {
        // Alert mode: poll without a UI, log fired alert events, send
        // per-rule desktop notifications, and exit non-zero when a
        // crit-severity alert fires. Warn and info alerts log only. The
        // engine fires once per transition, so a condition that holds
        // does not spam at poll rate. Intended for systemd user services.
        let client = reqwest::blocking::Client::new();
        let mut tok_state = metrics::RateState::new();
        let mut hist_state = metrics::HistWindow::new();
        let mut triton_state = metrics::TritonState::new();
        let mut alert_state = alerts::AlertState::default();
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
            let events = alerts::evaluate(&active_rules, &snap, &mut alert_state, now_unix());
            for event in &events {
                if event.transition == alerts::Transition::Fired {
                    println!("ALERT: {}", event.message);
                }
            }
            if alerts::watch_exit(&active_rules, &events, &mut notify) {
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

    // Poller thread: fetch + diff counters, run the alert engine over the
    // snapshot, and ship the snapshot plus the engine events over a
    // channel.
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let client = reqwest::blocking::Client::new();
        let mut tok_state: metrics::RateState = metrics::RateState::new();
        let mut hist_state = metrics::HistWindow::new();
        let mut triton_state = metrics::TritonState::new();
        let mut nginx_state = nginx::NginxState::new();
        let nginx_path = nginx.map(std::path::PathBuf::from);
        let mut alert_state = alerts::AlertState::default();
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
            let events = alerts::evaluate(&active_rules, &snap, &mut alert_state, now_unix());
            if tx.send((snap, events)).is_err() {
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
    rx: &mpsc::Receiver<(metrics::Snapshot, Vec<alerts::AlertEvent>)>,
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
                            state.alerts = false;
                        }
                        KeyCode::Char('c') => {
                            state.clients = !state.clients;
                            state.detail = false;
                            state.alerts = false;
                        }
                        KeyCode::Char('a') => {
                            state.alerts = !state.alerts;
                            state.detail = false;
                            state.clients = false;
                        }
                        _ => {}
                    }
                }
            }
        }

        // Drain all pending snapshots, keep the newest, and record the
        // engine events into the UI state.
        while let Ok((newer, events)) = rx.try_recv() {
            ui::apply_events(state, &events);
            *snap = newer;
        }
    }
}

#[cfg(test)]
mod cli_tests {
    use super::*;
    use clap::Parser;

    fn parse(args: &[&str]) -> Cli {
        Cli::try_parse_from(args).expect("should parse")
    }

    #[test]
    fn flags_are_none_when_not_passed() {
        let cli = parse(&["llmtop"]);
        assert_eq!(cli.dcgm, None);
        assert_eq!(cli.vllm, None);
        assert_eq!(cli.triton, None);
        assert_eq!(cli.interval, None);
        assert_eq!(cli.nginx, None);
        assert!(!cli.once);
        assert!(!cli.watch);
        assert!(cli.command.is_none());
    }

    #[test]
    fn all_flags_parse_like_before() {
        let cli = parse(&[
            "llmtop",
            "--dcgm",
            "http://h1:9400/metrics",
            "--vllm",
            "http://h1:8104/metrics,http://h2:8107/metrics",
            "--triton",
            "http://h1:8105/metrics",
            "--nginx",
            "/var/log/nginx/access.log",
            "--interval",
            "200",
            "--once",
            "--watch",
        ]);
        assert_eq!(cli.dcgm.as_deref(), Some("http://h1:9400/metrics"));
        assert_eq!(
            cli.vllm.as_deref(),
            Some("http://h1:8104/metrics,http://h2:8107/metrics")
        );
        assert_eq!(cli.triton.as_deref(), Some("http://h1:8105/metrics"));
        assert_eq!(cli.nginx.as_deref(), Some("/var/log/nginx/access.log"));
        assert_eq!(cli.interval, Some(200));
        assert!(cli.once);
        assert!(cli.watch);
    }

    #[test]
    fn short_and_long_help_flag_parse() {
        for flag in ["-h", "--help"] {
            let err = Cli::try_parse_from(["llmtop", flag]).unwrap_err();
            assert_eq!(err.kind(), clap::error::ErrorKind::DisplayHelp);
        }
    }

    #[test]
    fn completion_subcommand_parses_each_shell() {
        let cases = [
            ("bash", clap_complete::Shell::Bash),
            ("zsh", clap_complete::Shell::Zsh),
            ("fish", clap_complete::Shell::Fish),
        ];
        for (name, shell) in cases {
            let cli = parse(&["llmtop", "completion", name]);
            assert_eq!(
                cli.command,
                Some(Command::Completion { shell }),
                "completion {name} should parse"
            );
        }
    }

    #[test]
    fn print_metrics_and_no_default_alerts_flags_parse() {
        let cli = parse(&["llmtop", "--print-metrics", "--no-default-alerts"]);
        assert!(cli.print_metrics);
        assert!(cli.no_default_alerts);
        let plain = parse(&["llmtop"]);
        assert!(!plain.print_metrics);
        assert!(!plain.no_default_alerts);
    }

    #[test]
    fn unknown_argument_is_rejected() {
        assert!(Cli::try_parse_from(["llmtop", "--nope"]).is_err());
    }

    #[test]
    fn invalid_interval_is_rejected() {
        assert!(Cli::try_parse_from(["llmtop", "--interval", "abc"]).is_err());
    }
}
