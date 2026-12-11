//! TUI rendering.

use std::{
    collections::{HashMap, VecDeque},
    time::{Duration, Instant},
};

use ratatui::{
    layout::{Constraint, Direction, Layout, Rect},
    style::{Color, Style, Stylize},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph},
    Frame,
};

use crate::metrics::{host_of, Snapshot};

const SPARK: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// How long the Models panel flashes after the served model changes.
const SWAP_FLASH: Duration = Duration::from_secs(4);

pub struct UiState {
    /// Rolling tok/s history per model key (endpoint|model).
    pub tps_history: HashMap<String, VecDeque<f64>>,
    /// Rolling KV-cache usage % history per model key (endpoint|model).
    pub kv_history: HashMap<String, VecDeque<f64>>,
    /// Rolling queue time p50 (seconds) history per model key (endpoint|model).
    pub queue_history: HashMap<String, VecDeque<f64>>,
    pub history_len: usize,
    /// The llm-switch served model seen on the previous draw, for swap
    /// detection.
    pub last_seen_model: Option<String>,
    /// When the current model-swap flash expires, if one is active.
    pub swap_flash_until: Option<Instant>,
    /// When true the Models panel is replaced by the per-model detail page
    /// (toggled with `d`).
    pub detail: bool,
    /// When true the middle panel is replaced by the per-client view built
    /// from the nginx access log (toggled with `c`).
    pub clients: bool,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            tps_history: HashMap::new(),
            kv_history: HashMap::new(),
            queue_history: HashMap::new(),
            history_len: 90,
            last_seen_model: None,
            swap_flash_until: None,
            detail: false,
            clients: false,
        }
    }
}

pub fn draw(f: &mut Frame, snap: &Snapshot, state: &mut UiState) {
    let gpu_h = (snap.gpus.len() as u16 + 2).clamp(3, f.area().height / 2);
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(gpu_h), // GPUs
            Constraint::Min(5),        // models
            Constraint::Length(1),     // status/errors
        ])
        .split(f.area());

    draw_gpus(f, outer[0], snap);
    if state.clients {
        draw_clients(f, outer[1], snap);
    } else if state.detail {
        draw_detail(f, outer[1], snap);
    } else {
        draw_models(f, outer[1], snap, state);
    }
    draw_status(f, outer[2], snap);
}

fn heat(pct: f64) -> Color {
    if pct > 90.0 {
        Color::Red
    } else if pct > 60.0 {
        Color::Yellow
    } else {
        Color::Green
    }
}

/// Map one sample onto the sparkline ramp on a 0..=hi scale; clamps to the
/// ramp ends and renders a flat bottom step when the scale is zero.
fn spark_char(v: f64, hi: f64) -> char {
    let i = if hi > 0.0 {
        v / hi * (SPARK.len() - 1) as f64
    } else {
        0.0
    };
    SPARK[i.clamp(0.0, (SPARK.len() - 1) as f64) as usize]
}

/// Render history samples as a sparkline on a 0..=hi scale.
fn sparkline(vals: impl Iterator<Item = f64>, hi: f64) -> String {
    vals.map(|v| spark_char(v, hi)).collect()
}

fn draw_gpus(f: &mut Frame, area: Rect, snap: &Snapshot) {
    let block = Block::new()
        .title(" GPUs ")
        .borders(Borders::ALL)
        .border_style(Style::new().dim());
    let inner = block.inner(area);
    f.render_widget(block, area);

    if snap.gpus.is_empty() {
        f.render_widget(
            Paragraph::new("no GPU metrics (DCGM exporter unreachable?)").dim(),
            inner,
        );
        return;
    }

    // One row per GPU: name | util bar | mem-copy bar | VRAM | temp | power
    // Fixed text overhead per row ≈ 63 cols plus the served-model label;
    // split the remainder across 3 bars. The label field is padded to a
    // common width so the bars line up across rows.
    let annot_w = snap
        .gpus
        .iter()
        .filter_map(|g| g.model.as_deref())
        .map(|m| 4 + truncate(m, 16).chars().count())
        .max()
        .unwrap_or(0);
    let bar_w = ((inner.width as usize).saturating_sub(66 + annot_w) / 3).clamp(6, 32);
    let mut lines: Vec<Line> = Vec::new();
    for g in &snap.gpus {
        let vram = if g.fb_total_mib > 0.0 {
            g.fb_used_mib / g.fb_total_mib * 100.0
        } else {
            0.0
        };
        let mut name = format!("GPU{}", g.index);
        if let Some(m) = &g.model {
            name.push_str(&format!(" -> {}", truncate(m, 16)));
        }
        let field = 5 + annot_w;
        name.push_str(&" ".repeat(field.saturating_sub(name.chars().count())));
        lines.push(Line::from(vec![
            Span::styled(name, Style::new().bold().fg(Color::Cyan)),
            Span::styled("util ", Style::new().dim()),
            bar(g.util_pct, bar_w, heat(g.util_pct)),
            Span::styled(format!(" {:>3.0}%  copy ", g.util_pct), Style::new().dim()),
            bar(g.mem_copy_pct, bar_w, heat(g.mem_copy_pct)),
            Span::styled(format!(" {:>3.0}%  ", g.mem_copy_pct), Style::new().dim()),
            Span::styled("vram ", Style::new().dim()),
            bar(vram, bar_w, heat(vram)),
            Span::styled(
                format!(
                    " {:>3.0}%  {:.1}/{:.1} GiB  ",
                    vram,
                    g.fb_used_mib / 1024.0,
                    g.fb_total_mib / 1024.0
                ),
                Style::new().dim(),
            ),
            Span::styled(format!("{:.0}°C", g.temp_c), heat(g.temp_c * 10.0)),
            Span::styled(format!("  {:.0}W", g.power_w), Style::new().dim()),
        ]));
    }
    let p = Paragraph::new(lines);
    f.render_widget(p, inner);
}

fn bar(pct: f64, width: usize, color: Color) -> Span<'static> {
    let pct = pct.clamp(0.0, 100.0);
    let filled = (pct / 100.0 * width as f64).round() as usize;
    let mut s = String::with_capacity(width * 3);
    s.push_str(&"█".repeat(filled));
    s.push_str(&"░".repeat(width - filled));
    Span::styled(s, Style::new().fg(color))
}

/// True when the served model moved from one known value to a different
/// known one. Unknown samples (None) on either side are not swaps: the
/// first observation seeds state, and a gap in the state file leaves the
/// last known model in place so a returning model still flashes.
fn swap_detected(prev: &Option<String>, cur: &Option<String>) -> bool {
    match (prev, cur) {
        (Some(a), Some(b)) => a != b,
        _ => false,
    }
}

fn draw_models(f: &mut Frame, area: Rect, snap: &Snapshot, state: &mut UiState) {
    // Detect llm-switch model swaps and (re)start the flash window. A
    // missing or unreadable state file (None) is not a model change: it
    // leaves the last known model in place, so a model that returns after
    // a gap still flashes against it.
    if swap_detected(&state.last_seen_model, &snap.served_model) {
        state.swap_flash_until = Some(Instant::now() + SWAP_FLASH);
    }
    if let Some(cur) = &snap.served_model {
        state.last_seen_model = Some(cur.clone());
    }
    let flashing = state
        .swap_flash_until
        .map(|until| Instant::now() < until)
        .unwrap_or(false);

    // Annotate the panel with the served model; flash it on a swap.
    let block = match (&snap.served_model, flashing) {
        (Some(model), true) => Block::new()
            .title(format!(" Models ⇄ {model} "))
            .borders(Borders::ALL)
            .border_style(Style::new().dim())
            .title_style(Style::new().fg(Color::Yellow).bold()),
        (Some(model), false) => Block::new()
            .title(format!(" Models · {model} "))
            .borders(Borders::ALL)
            .border_style(Style::new().dim())
            .title_style(Style::new().dim()),
        (None, _) => Block::new()
            .title(" Models ")
            .borders(Borders::ALL)
            .border_style(Style::new().dim()),
    };
    let inner = block.inner(area);
    f.render_widget(block, area);

    if snap.models.is_empty() {
        f.render_widget(Paragraph::new("no vLLM endpoints reachable").dim(), inner);
        return;
    }

    let mut lines = Vec::new();
    let host_w = host_width(&snap.models);
    lines.push(Line::from(vec![Span::styled(
        format!(
            "{:<28} {:<host_w$} {:>5} {:>5} {:>7} {:>6} {:>7} {:>7} {:>11} {:>11} {:>6}  {}",
            "MODEL",
            "HOST",
            "RUN",
            "WAIT",
            "KV%",
            "PREEM",
            "PROMPT",
            "GEN",
            "QUEUE",
            "E2E",
            "CACHE",
            "HISTORY",
            host_w = host_w
        ),
        Style::new().bold().dim(),
    )]));

    // Group rows by host: sort stably by the hostname (port stripped) so
    // every endpoint of one machine forms a contiguous block, with the
    // scrape order kept inside each block. Headers appear only when more
    // than one host is present.
    let hosts: Vec<String> = snap.models.iter().map(|m| host_of(&m.endpoint)).collect();
    let mut order: Vec<usize> = (0..snap.models.len()).collect();
    order.sort_by(|&a, &b| host_key(&hosts[a]).cmp(host_key(&hosts[b])));
    let mut keys: Vec<&str> = hosts.iter().map(|h| host_key(h)).collect();
    keys.sort_unstable();
    keys.dedup();
    let multi_host = keys.len() > 1;
    let mut last_host: Option<&str> = None;

    for &i in &order {
        let m = &snap.models[i];
        let host = &hosts[i];
        if multi_host && last_host != Some(host_key(host)) {
            lines.push(Line::from(Span::styled(
                format!(" {} ", host_key(host)),
                Style::new().fg(Color::Blue).bold().dim(),
            )));
            last_host = Some(host_key(host));
        }
        let key = format!("{}|{}", m.endpoint, m.model);

        // Tok/s sparkline tracks the blended rate: prompt + generation tok/s.
        let total_tps = match (m.prompt_tps, m.gen_tps) {
            (Some(a), Some(b)) => Some(a + b),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let tps_spark = match total_tps {
            Some(tps) => {
                let hist = state.tps_history.entry(key.clone()).or_default();
                hist.push_back(tps);
                while hist.len() > state.history_len {
                    hist.pop_front();
                }
                sparkline(hist.iter().copied(), 100.0)
            }
            None => String::new(),
        };

        // KV-cache usage % sparkline on the fixed 0..100 scale.
        let kv_pct = m.kv_cache_perc * 100.0;
        let kv_spark = {
            let hist = state.kv_history.entry(key.clone()).or_default();
            hist.push_back(kv_pct);
            while hist.len() > state.history_len {
                hist.pop_front();
            }
            sparkline(hist.iter().copied(), 100.0)
        };

        // Queue time sparkline in seconds; the scale is relative so the
        // window max always maps to the top ramp step.
        let q_spark = match m.queue_p50 {
            Some(q) => {
                let hist = state.queue_history.entry(key.clone()).or_default();
                hist.push_back(q);
                while hist.len() > state.history_len {
                    hist.pop_front();
                }
                let hi = hist.iter().cloned().fold(0.0f64, f64::max);
                sparkline(hist.iter().copied(), hi)
            }
            None => String::new(),
        };

        lines.push(Line::from(vec![
            Span::styled(
                format!("{:<28}", truncate(&m.model, 28)),
                Style::new().fg(Color::Cyan).bold(),
            ),
            Span::styled(
                format!("{:<host_w$} ", truncate(host, host_w), host_w = host_w),
                Style::new().dim(),
            ),
            Span::styled(
                format!("{:>5} ", m.running as u64),
                Style::new().fg(if m.running > 0.0 {
                    Color::Green
                } else {
                    Color::DarkGray
                }),
            ),
            Span::styled(
                format!("{:>5} ", m.waiting as u64),
                Style::new().fg(if m.waiting > 0.0 {
                    Color::Yellow
                } else {
                    Color::DarkGray
                }),
            ),
            Span::styled(format!("{:>6.0}% ", kv_pct), heat(kv_pct)),
            // Cumulative preemption count: red when non-zero, which means
            // the KV cache is thrashing.
            Span::styled(
                format!(
                    "{:>6} ",
                    m.preemptions
                        .map(|n| format!("{n:.0}"))
                        .unwrap_or("-".into())
                ),
                Style::new().fg(if m.preemptions.unwrap_or(0.0) > 0.0 {
                    Color::Red
                } else {
                    Color::DarkGray
                }),
            ),
            Span::styled(
                format!(
                    "{:>7} ",
                    m.prompt_tps
                        .map(|v| format!("{v:.1}"))
                        .unwrap_or("-".into())
                ),
                Style::new().fg(if m.prompt_tps.is_some() {
                    Color::Cyan
                } else {
                    Color::DarkGray
                }),
            ),
            Span::styled(
                format!(
                    "{:>7}  ",
                    m.gen_tps.map(|v| format!("{v:.1}")).unwrap_or("-".into())
                ),
                Style::new().fg(if m.gen_tps.is_some() {
                    Color::Magenta
                } else {
                    Color::DarkGray
                }),
            ),
            Span::styled(
                format!("{:>11}  ", pair(m.queue_p50, m.queue_p99)),
                Style::new().fg(Color::Blue),
            ),
            Span::styled(
                format!("{:>11}  ", pair(m.lat_p50, m.lat_p99)),
                Style::new().fg(Color::Blue),
            ),
            Span::styled(
                format!(
                    "{:>5} ",
                    m.prefix_hit_rate
                        .map(|r| format!("{:.0}%", r * 100.0))
                        .unwrap_or("-".into())
                ),
                Style::new().fg(if m.prefix_hit_rate.unwrap_or(0.0) > 0.0 {
                    Color::Green
                } else {
                    Color::DarkGray
                }),
            ),
            Span::styled(
                format!("tps {tps_spark}"),
                Style::new().fg(Color::Magenta).dim(),
            ),
            Span::styled(format!("  kv {kv_spark}"), Style::new().fg(heat(kv_pct))),
            Span::styled(format!("  q {q_spark}"), Style::new().fg(Color::Blue).dim()),
        ]));
    }
    f.render_widget(Paragraph::new(lines), inner);
}

/// Per-model detail page: inter-token latency, time-per-output-token, and
/// speculative decoding acceptance rate. Toggled with `d`.
fn draw_detail(f: &mut Frame, area: Rect, snap: &Snapshot) {
    let block = Block::new()
        .title(" Detail ")
        .borders(Borders::ALL)
        .border_style(Style::new().dim());
    let inner = block.inner(area);
    f.render_widget(block, area);

    if snap.models.is_empty() {
        f.render_widget(Paragraph::new("no vLLM endpoints reachable").dim(), inner);
        return;
    }

    let mut lines = Vec::new();
    let host_w = host_width(&snap.models);
    lines.push(Line::from(vec![Span::styled(
        format!(
            "{:<28} {:<host_w$} {:>15} {:>15} {:>9}",
            "MODEL",
            "HOST",
            "ITL",
            "TPOT",
            "SPEC",
            host_w = host_w
        ),
        Style::new().bold().dim(),
    )]));

    for m in &snap.models {
        let spec = m
            .spec_accept_rate
            .map(|r| format!("{:.0}%", r * 100.0))
            .unwrap_or("-".into());
        lines.push(Line::from(vec![
            Span::styled(
                format!("{:<28}", truncate(&m.model, 28)),
                Style::new().fg(Color::Cyan).bold(),
            ),
            Span::styled(
                format!(
                    "{:<host_w$} ",
                    truncate(&host_of(&m.endpoint), host_w),
                    host_w = host_w
                ),
                Style::new().dim(),
            ),
            Span::styled(
                format!("{:>15}  ", pair_ms(m.itl_p50, m.itl_p99)),
                Style::new().fg(Color::Blue),
            ),
            Span::styled(
                format!("{:>15}  ", pair_ms(m.tpot_p50, m.tpot_p99)),
                Style::new().fg(Color::Blue),
            ),
            Span::styled(
                format!("{:>8}", spec),
                Style::new().fg(if m.spec_accept_rate.is_some() {
                    Color::Green
                } else {
                    Color::DarkGray
                }),
            ),
        ]));
    }
    f.render_widget(Paragraph::new(lines), inner);
}

/// Per-client activity inferred from the nginx access log: the "process
/// list" for LLM traffic. Toggled with `c`.
fn draw_clients(f: &mut Frame, area: Rect, snap: &Snapshot) {
    let block = Block::new()
        .title(" Clients ")
        .borders(Borders::ALL)
        .border_style(Style::new().dim());
    let inner = block.inner(area);
    f.render_widget(block, area);

    if snap.clients.is_empty() {
        f.render_widget(
            Paragraph::new("no client requests in the last 60s (start with --nginx PATH)").dim(),
            inner,
        );
        return;
    }

    let mut lines = Vec::new();
    lines.push(Line::from(vec![Span::styled(
        format!(
            "{:<24} {:>6} {:>6} {:>9} {:>7}",
            "CLIENT", "REQ", "SHARE", "EST TOK/S", "LAST"
        ),
        Style::new().bold().dim(),
    )]));

    for c in snap
        .clients
        .iter()
        .take(inner.height.saturating_sub(1) as usize)
    {
        lines.push(Line::from(vec![
            Span::styled(
                format!("{:<24}", truncate(&c.client, 24)),
                Style::new().fg(Color::Cyan).bold(),
            ),
            Span::styled(format!("{:>6} ", c.requests), Style::new().fg(Color::Green)),
            Span::styled(format!("{:>5.0}% ", c.share * 100.0), Style::new().dim()),
            Span::styled(
                format!(
                    "{:>9}  ",
                    c.est_tps.map(|v| format!("{v:.1}")).unwrap_or("-".into())
                ),
                Style::new().fg(if c.est_tps.is_some() {
                    Color::Magenta
                } else {
                    Color::DarkGray
                }),
            ),
            Span::styled(format!("{}s ago", c.last_seen_ago), Style::new().dim()),
        ]));
    }
    f.render_widget(Paragraph::new(lines), inner);
}

fn draw_status(f: &mut Frame, area: Rect, snap: &Snapshot) {
    // Connection-refused is normal for endpoints whose model isn't running;
    // show those compactly as "port N idle" instead of the full error text.
    let is_soft = |e: &String| e.contains("error sending request");
    let soft: Vec<String> = snap
        .errors
        .iter()
        .filter(|e| is_soft(e))
        .map(|e| match url_hostport(e) {
            Some(hp) => {
                let port = hp.rsplit(':').next().unwrap_or(&hp);
                format!("port {port} idle")
            }
            None => e.clone(),
        })
        .collect();
    let hard: Vec<String> = snap
        .errors
        .iter()
        .filter(|e| !is_soft(e))
        .cloned()
        .collect();

    let mut spans = vec![
        Span::styled(" q quit ", Style::new().fg(Color::Black).bg(Color::Gray)),
        Span::styled(" d detail ", Style::new().fg(Color::Black).bg(Color::Gray)),
        Span::styled(" c clients ", Style::new().fg(Color::Black).bg(Color::Gray)),
        Span::styled(" ", Style::new()),
    ];
    if !hard.is_empty() {
        spans.push(Span::styled(
            format!("errors: {}", hard.join(" | ")),
            Style::new().fg(Color::Red),
        ));
    }
    if !soft.is_empty() {
        spans.push(Span::styled(soft.join(", "), Style::new().dim()));
    }
    f.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let cut: String = s.chars().take(max.saturating_sub(1)).collect();
        format!("{cut}…")
    }
}

/// Host key of an endpoint's "host[:port]" label: the hostname without the
/// port, so all endpoints on one machine share a group. Falls back to the
/// whole label when there is no numeric port.
fn host_key(host: &str) -> &str {
    match host.rsplit_once(':') {
        Some((head, port)) if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) => head,
        _ => host,
    }
}

/// Width of the HOST column: the widest host label, clamped to 4..=16 so
/// long hostnames truncate instead of pushing the table off screen.
fn host_width(models: &[crate::metrics::ModelStats]) -> usize {
    models
        .iter()
        .map(|m| host_of(&m.endpoint).chars().count())
        .max()
        .unwrap_or(4)
        .clamp(4, 16)
}

/// Extract "host:port" from an error string like "vLLM http://127.0.0.1:8107/metrics: ...".
fn url_hostport(err: &str) -> Option<String> {
    let start = err.find("://")? + 3;
    let rest = &err[start..];
    let end = rest.find(|c: char| c == '/' || c.is_whitespace())?;
    Some(rest[..end].to_string())
}

/// "p50/p99" in seconds, or "-" when either value is missing.
fn pair(p50: Option<f64>, p99: Option<f64>) -> String {
    match (p50, p99) {
        (Some(a), Some(b)) => format!("{a:.1}/{b:.1}"),
        _ => "-".to_string(),
    }
}

/// "p50/p99" in milliseconds, or "-" when either value is missing. Used for
/// inter-token latency and time-per-output-token, whose values are far below
/// one second.
fn pair_ms(p50: Option<f64>, p99: Option<f64>) -> String {
    match (p50, p99) {
        (Some(a), Some(b)) => format!("{:.1}/{:.1} ms", a * 1000.0, b * 1000.0),
        _ => "-".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::ModelStats;
    use ratatui::{backend::TestBackend, Terminal};

    fn buffer_text(snap: &Snapshot) -> String {
        let mut terminal = Terminal::new(TestBackend::new(220, 24)).unwrap();
        let mut state = UiState::default();
        terminal.draw(|f| draw(f, snap, &mut state)).unwrap();
        terminal
            .backend()
            .buffer()
            .content
            .iter()
            .map(|c| c.symbol())
            .collect()
    }

    #[test]
    fn draw_renders_queue_and_e2e_percentile_columns() {
        let snap = Snapshot {
            models: vec![ModelStats {
                model: "m1".to_string(),
                endpoint: "http://127.0.0.1:8104/metrics".to_string(),
                queue_p50: Some(0.5),
                queue_p99: Some(2.5),
                lat_p50: Some(1.2),
                lat_p99: Some(4.8),
                ..Default::default()
            }],
            ..Default::default()
        };
        let text = buffer_text(&snap);
        assert!(text.contains("QUEUE"), "header missing: {text}");
        assert!(text.contains("E2E"), "header missing: {text}");
        assert!(text.contains("0.5/2.5"));
        assert!(text.contains("1.2/4.8"));
    }

    #[test]
    fn draw_shows_dash_when_percentiles_absent() {
        let snap = Snapshot {
            models: vec![ModelStats {
                model: "m1".to_string(),
                endpoint: "http://127.0.0.1:8104/metrics".to_string(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let text = buffer_text(&snap);
        // "TOK/S" in the header contains a slash; look for a rendered pair
        // like "0.5/2.5" instead (slash followed by a number).
        let has_pair = text
            .chars()
            .zip(text.chars().skip(1))
            .any(|(a, b)| a == '/' && (b.is_ascii_digit() || b == '.'));
        assert!(!has_pair, "unexpected p50/p99 pair: {text}");
    }
}

#[cfg(test)]
mod issue5_ui_tests {
    use super::*;
    use crate::metrics::ModelStats;
    use ratatui::{backend::TestBackend, Terminal};

    #[test]
    fn spark_char_maps_and_clamps() {
        assert_eq!(spark_char(0.0, 100.0), '▁');
        assert_eq!(spark_char(100.0, 100.0), '█');
        // 50% of the ramp truncates to step 3.
        assert_eq!(spark_char(50.0, 100.0), '▄');
        assert_eq!(spark_char(-5.0, 100.0), '▁');
        assert_eq!(spark_char(150.0, 100.0), '█');
        // Zero scale: flat bottom step, no panic.
        assert_eq!(spark_char(5.0, 0.0), '▁');
    }

    #[test]
    fn sparkline_renders_one_char_per_sample() {
        let s = sparkline([0.0, 50.0, 100.0].into_iter(), 100.0);
        assert_eq!(s.chars().count(), 3);
        assert_eq!(s, "▁▄█");
        assert_eq!(sparkline(std::iter::empty(), 100.0), "");
    }

    fn buffer_text(snaps: &[Snapshot]) -> String {
        let mut terminal = Terminal::new(TestBackend::new(400, 24)).unwrap();
        let mut state = UiState::default();
        for snap in snaps {
            terminal.draw(|f| draw(f, snap, &mut state)).unwrap();
        }
        terminal
            .backend()
            .buffer()
            .content
            .iter()
            .map(|c| c.symbol())
            .collect()
    }

    fn model_snap(kv: f64, queue_p50: Option<f64>) -> Snapshot {
        Snapshot {
            models: vec![ModelStats {
                model: "m1".to_string(),
                endpoint: "http://127.0.0.1:8104/metrics".to_string(),
                kv_cache_perc: kv,
                queue_p50,
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    #[test]
    fn draw_renders_kv_and_queue_sparklines() {
        // KV 50% maps to step 3 of the ramp; queue sits at the window max.
        let snap = model_snap(0.5, Some(0.2));
        let text = buffer_text(&[snap.clone(), snap]);
        assert!(text.contains('▄'), "KV sparkline missing: {text}");
        assert!(text.contains('█'), "queue sparkline missing: {text}");
        assert!(text.contains("tps "), "tps label missing: {text}");
        assert!(text.contains("kv "), "kv label missing: {text}");
    }

    #[test]
    fn kv_sparkline_tracks_rising_usage() {
        let lo = model_snap(0.1, None);
        let hi = model_snap(0.9, None);
        let text = buffer_text(&[lo, hi]);
        // 10% -> step 0, 90% -> step 6 of the ramp.
        assert!(text.contains('▁'), "low KV step missing: {text}");
        assert!(text.contains('▇'), "high KV step missing: {text}");
    }

    #[test]
    fn queue_sparkline_absent_without_queue_samples() {
        // No queue percentiles yet: only the KV sparkline may render.
        let snap = model_snap(0.5, None);
        let text = buffer_text(&[snap.clone(), snap]);
        assert!(text.contains('▄'), "KV sparkline missing: {text}");
        assert!(!text.contains('█'), "unexpected queue sparkline: {text}");
    }
}

#[cfg(test)]
mod issue4_ui_tests {
    use super::*;
    use crate::metrics::ModelStats;
    use ratatui::{backend::TestBackend, Terminal};

    fn buffer_text(snap: &Snapshot) -> String {
        let mut terminal = Terminal::new(TestBackend::new(220, 24)).unwrap();
        let mut state = UiState::default();
        terminal.draw(|f| draw(f, snap, &mut state)).unwrap();
        terminal
            .backend()
            .buffer()
            .content
            .iter()
            .map(|c| c.symbol())
            .collect()
    }

    #[test]
    fn draw_renders_prompt_and_generation_rate_columns() {
        let snap = Snapshot {
            models: vec![ModelStats {
                model: "m1".to_string(),
                endpoint: "http://127.0.0.1:8104/metrics".to_string(),
                prompt_tps: Some(12.3),
                gen_tps: Some(45.6),
                ..Default::default()
            }],
            ..Default::default()
        };
        let text = buffer_text(&snap);
        assert!(text.contains("PROMPT"), "header missing: {text}");
        assert!(text.contains("GEN"), "header missing: {text}");
        assert!(text.contains("12.3"));
        assert!(text.contains("45.6"));
    }

    #[test]
    fn draw_shows_dash_when_rates_absent() {
        let snap = Snapshot {
            models: vec![ModelStats {
                model: "m1".to_string(),
                endpoint: "http://127.0.0.1:8104/metrics".to_string(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let text = buffer_text(&snap);
        assert!(text.contains("PROMPT"), "header missing: {text}");
        // Rates absent: the TOK/S-style numeric column must not appear.
        assert!(!text.contains("12.3") && !text.contains("45.6"));
    }
}

#[cfg(test)]
mod issue6_ui_tests {
    use super::*;
    use crate::metrics::Snapshot;
    use ratatui::{backend::TestBackend, Terminal};

    fn buffer_text(snaps: &[Snapshot]) -> String {
        let mut terminal = Terminal::new(TestBackend::new(400, 24)).unwrap();
        let mut state = UiState::default();
        for snap in snaps {
            terminal.draw(|f| draw(f, snap, &mut state)).unwrap();
        }
        terminal
            .backend()
            .buffer()
            .content
            .iter()
            .map(|c| c.symbol())
            .collect()
    }

    fn snap_with_served(model: Option<&str>) -> Snapshot {
        Snapshot {
            served_model: model.map(str::to_string),
            ..Default::default()
        }
    }

    #[test]
    fn swap_detected_only_when_a_known_model_changes() {
        let none: Option<String> = None;
        let qwen = Some("qwen".to_string());
        let inkling = Some("inkling".to_string());
        // First observation (None -> Some) seeds state without flashing.
        assert!(!swap_detected(&none, &qwen));
        // An unchanged model is not a swap.
        assert!(!swap_detected(&qwen, &qwen));
        // A different model is a swap.
        assert!(swap_detected(&qwen, &inkling));
        // The state file becoming unknown (Some -> None) is not a model
        // change, so it does not flash.
        assert!(!swap_detected(&qwen, &none));
        // Still unknown is not a swap.
        assert!(!swap_detected(&none, &none));
    }

    #[test]
    fn draw_annotates_title_with_served_model() {
        let text = buffer_text(&[snap_with_served(Some("qwen"))]);
        assert!(text.contains("Models"), "panel missing: {text}");
        assert!(text.contains("qwen"), "served model missing: {text}");
        // The first observation must not flash.
        assert!(!text.contains('⇄'), "unexpected flash: {text}");
    }

    #[test]
    fn draw_omits_flash_without_served_model() {
        let text = buffer_text(&[snap_with_served(None)]);
        assert!(text.contains("Models"), "panel missing: {text}");
        assert!(!text.contains('⇄'), "unexpected flash: {text}");
    }

    #[test]
    fn draw_flashes_when_the_served_model_changes() {
        let text = buffer_text(&[
            snap_with_served(Some("qwen")),
            snap_with_served(Some("inkling")),
        ]);
        assert!(text.contains('⇄'), "swap flash missing: {text}");
        assert!(text.contains("inkling"), "new model missing: {text}");
    }

    #[test]
    fn unknown_sample_keeps_last_known_model() {
        let mut state = UiState::default();
        let mut terminal = Terminal::new(TestBackend::new(400, 24)).unwrap();
        // Seed the known model.
        terminal
            .draw(|f| draw(f, &snap_with_served(Some("qwen")), &mut state))
            .unwrap();
        assert_eq!(state.last_seen_model.as_deref(), Some("qwen"));
        // An unknown sample (missing or unreadable state file) must not
        // forget the last known model, or a model that returns after a gap
        // would be treated as a first observation and never flash.
        terminal
            .draw(|f| draw(f, &snap_with_served(None), &mut state))
            .unwrap();
        assert_eq!(state.last_seen_model.as_deref(), Some("qwen"));
    }
}

#[cfg(test)]
mod issue7_ui_tests {
    use super::*;
    use crate::metrics::GpuStats;
    use ratatui::{backend::TestBackend, Terminal};

    fn buffer_text(snap: &Snapshot) -> String {
        let mut terminal = Terminal::new(TestBackend::new(220, 24)).unwrap();
        let mut state = UiState::default();
        terminal.draw(|f| draw(f, snap, &mut state)).unwrap();
        terminal
            .backend()
            .buffer()
            .content
            .iter()
            .map(|c| c.symbol())
            .collect()
    }

    #[test]
    fn draw_labels_gpu_rows_with_their_model() {
        let snap = Snapshot {
            gpus: vec![
                GpuStats {
                    index: 0,
                    ..Default::default()
                },
                GpuStats {
                    index: 1,
                    model: Some("qwen4-35b-a3b".to_string()),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let text = buffer_text(&snap);
        assert!(text.contains("GPU0"), "GPU row missing: {text}");
        assert!(
            text.contains("GPU1 -> qwen4-35b-a3b"),
            "model label missing: {text}"
        );
    }

    #[test]
    fn draw_truncates_long_model_names() {
        let long = "a-very-long-model-name-xyz";
        let snap = Snapshot {
            gpus: vec![GpuStats {
                index: 0,
                model: Some(long.to_string()),
                ..Default::default()
            }],
            ..Default::default()
        };
        let text = buffer_text(&snap);
        // Truncated to 16 chars with an ellipsis.
        assert!(
            text.contains("GPU0 -> a-very-long-mod…"),
            "truncated label missing: {text}"
        );
        assert!(!text.contains(long), "full name must not render: {text}");
    }
}

#[cfg(test)]
mod issue9_ui_tests {
    use super::*;
    use crate::metrics::ModelStats;
    use ratatui::{backend::TestBackend, Terminal};

    #[test]
    fn draw_renders_triton_rows_alongside_vllm_rows() {
        let snap = Snapshot {
            models: vec![
                ModelStats {
                    model: "qwen-llm".to_string(),
                    endpoint: "http://127.0.0.1:8104/metrics".to_string(),
                    gen_tps: Some(10.0),
                    ..Default::default()
                },
                ModelStats {
                    model: "embed-v1".to_string(),
                    endpoint: "http://127.0.0.1:8105/metrics".to_string(),
                    running: 2.0,
                    gen_tps: Some(25.0),
                    lat_p50: Some(0.12),
                    lat_p99: Some(0.34),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let mut terminal = Terminal::new(TestBackend::new(220, 24)).unwrap();
        let mut state = UiState::default();
        terminal.draw(|f| draw(f, &snap, &mut state)).unwrap();
        let text: String = terminal
            .backend()
            .buffer()
            .content
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(text.contains("qwen-llm"), "vLLM row missing: {text}");
        assert!(text.contains("embed-v1"), "Triton row missing: {text}");
        assert!(text.contains("8105"), "Triton endpoint missing: {text}");
        assert!(text.contains("25.0"), "inference rate missing: {text}");
        assert!(text.contains("0.1/0.3"), "latency pair missing: {text}");
    }
}

#[cfg(test)]
mod issue8_ui_tests {
    use super::*;
    use crate::metrics::ModelStats;
    use ratatui::{backend::TestBackend, Terminal};

    fn draw_with(state: &mut UiState, snap: &Snapshot) -> String {
        let mut terminal = Terminal::new(TestBackend::new(220, 24)).unwrap();
        terminal.draw(|f| draw(f, snap, state)).unwrap();
        terminal
            .backend()
            .buffer()
            .content
            .iter()
            .map(|c| c.symbol())
            .collect()
    }

    fn detail_snap() -> Snapshot {
        Snapshot {
            models: vec![ModelStats {
                model: "m1".to_string(),
                endpoint: "http://127.0.0.1:8104/metrics".to_string(),
                itl_p50: Some(0.02),
                itl_p99: Some(0.10),
                tpot_p50: Some(0.05),
                tpot_p99: Some(0.20),
                spec_accept_rate: Some(0.85),
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    #[test]
    fn detail_page_renders_latency_and_spec_columns() {
        let mut state = UiState {
            detail: true,
            ..Default::default()
        };
        let text = draw_with(&mut state, &detail_snap());
        assert!(text.contains("ITL"), "ITL header missing: {text}");
        assert!(text.contains("TPOT"), "TPOT header missing: {text}");
        assert!(text.contains("SPEC"), "SPEC header missing: {text}");
        assert!(text.contains("20.0/100.0"), "itl pair missing: {text}");
        assert!(text.contains("50.0/200.0"), "tpot pair missing: {text}");
        assert!(text.contains("85%"), "spec rate missing: {text}");
    }

    #[test]
    fn detail_page_shows_dash_when_latency_absent() {
        let snap = Snapshot {
            models: vec![ModelStats {
                model: "m1".to_string(),
                endpoint: "http://127.0.0.1:8104/metrics".to_string(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let mut state = UiState {
            detail: true,
            ..Default::default()
        };
        let text = draw_with(&mut state, &snap);
        assert!(text.contains("ITL"), "header missing: {text}");
        // No latency pairs and no spec rate rendered as numbers.
        assert!(!text.contains("ms"), "unexpected ms value: {text}");
        assert!(!text.contains("85%"), "unexpected spec rate: {text}");
    }

    #[test]
    fn default_view_does_not_render_detail_headers() {
        let mut state = UiState::default();
        let text = draw_with(&mut state, &detail_snap());
        assert!(
            !text.contains("TPOT"),
            "detail headers leaked into the default view: {text}"
        );
        assert!(
            !text.contains("20.0/100.0"),
            "detail values leaked into the default view: {text}"
        );
    }

    #[test]
    fn pair_ms_formats_milliseconds() {
        assert_eq!(pair_ms(Some(0.02), Some(0.1)), "20.0/100.0 ms");
        assert_eq!(pair_ms(None, None), "-");
        assert_eq!(pair_ms(Some(0.5), None), "-");
    }
}

#[cfg(test)]
mod issue10_ui_tests {
    use super::*;
    use crate::nginx::ClientStats;
    use ratatui::{backend::TestBackend, Terminal};

    fn draw_with(state: &mut UiState, snap: &Snapshot) -> String {
        let mut terminal = Terminal::new(TestBackend::new(220, 24)).unwrap();
        terminal.draw(|f| draw(f, snap, state)).unwrap();
        terminal
            .backend()
            .buffer()
            .content
            .iter()
            .map(|c| c.symbol())
            .collect()
    }

    fn clients_snap() -> Snapshot {
        Snapshot {
            clients: vec![
                ClientStats {
                    client: "10.0.0.7".to_string(),
                    requests: 12,
                    share: 0.75,
                    est_tps: Some(30.0),
                    last_seen_ago: 3,
                },
                ClientStats {
                    client: "10.0.0.8".to_string(),
                    requests: 4,
                    share: 0.25,
                    est_tps: None,
                    last_seen_ago: 40,
                },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn clients_view_renders_client_rows() {
        let mut state = UiState {
            clients: true,
            ..Default::default()
        };
        let text = draw_with(&mut state, &clients_snap());
        assert!(text.contains("CLIENT"), "header missing: {text}");
        assert!(text.contains("10.0.0.7"), "client row missing: {text}");
        assert!(text.contains("30.0"), "estimated rate missing: {text}");
        assert!(text.contains("3s ago"), "last-seen missing: {text}");
        // No measured token rate: a dash, not a number.
        assert!(text.contains('-'), "dash missing: {text}");
    }

    #[test]
    fn clients_view_shows_placeholder_when_empty() {
        let mut state = UiState {
            clients: true,
            ..Default::default()
        };
        let text = draw_with(&mut state, &Snapshot::default());
        assert!(
            text.contains("no client requests"),
            "placeholder missing: {text}"
        );
        assert!(!text.contains("CLIENT"), "header leaked: {text}");
    }

    #[test]
    fn default_view_does_not_render_clients_panel() {
        let text = draw_with(&mut UiState::default(), &clients_snap());
        assert!(
            !text.contains("CLIENT"),
            "clients header leaked into the default view: {text}"
        );
        assert!(
            !text.contains("10.0.0.7"),
            "client row leaked into the default view: {text}"
        );
    }

    #[test]
    fn status_bar_lists_the_clients_key() {
        let text = draw_with(&mut UiState::default(), &Snapshot::default());
        assert!(text.contains("c clients"), "key hint missing: {text}");
    }
}

#[cfg(test)]
mod issue3_ui_tests {
    use super::*;
    use crate::metrics::ModelStats;
    use ratatui::{backend::TestBackend, Terminal};

    /// Draw a snapshot and return one (symbol, fg color) pair per buffer
    /// cell, in row-major order.
    fn draw_cells(snap: &Snapshot) -> Vec<(String, Color)> {
        let mut terminal = Terminal::new(TestBackend::new(220, 24)).unwrap();
        let mut state = UiState::default();
        terminal.draw(|f| draw(f, snap, &mut state)).unwrap();
        terminal
            .backend()
            .buffer()
            .content
            .iter()
            .map(|c| (c.symbol().to_string(), c.style().fg.unwrap_or(Color::Reset)))
            .collect()
    }

    fn snap_with(preemptions: Option<f64>) -> Snapshot {
        Snapshot {
            models: vec![ModelStats {
                model: "m1".to_string(),
                endpoint: "http://127.0.0.1:8104/metrics".to_string(),
                preemptions,
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    /// Find the index of the cell whose symbol is `needle` and whose
    /// preceding cells spell `prefix`. Returns None when absent.
    fn find_cell(cells: &[(String, Color)], prefix: &str, needle: &str) -> Option<usize> {
        for i in 0..cells.len() {
            if cells[i].0 != needle {
                continue;
            }
            let Some(start) = i.checked_sub(prefix.chars().count()) else {
                continue;
            };
            let matches = (0..prefix.chars().count())
                .all(|k| cells[start + k].0 == format!("{}", prefix.chars().nth(k).unwrap()));
            if matches {
                return Some(i);
            }
        }
        None
    }

    #[test]
    fn draw_renders_preemption_column_header() {
        let text: String = draw_cells(&snap_with(Some(0.0)))
            .iter()
            .map(|c| c.0.clone())
            .collect();
        assert!(text.contains("PREEM"), "header missing: {text}");
        // The HISTORY header must survive: a placeholder count mismatch in
        // the format string would silently consume the named host width.
        assert!(text.contains("HISTORY"), "header missing: {text}");
    }

    #[test]
    fn draw_flags_nonzero_preemptions_red() {
        let cells = draw_cells(&snap_with(Some(123.0)));
        let idx = find_cell(&cells, "12", "3").expect("preemption count 123 missing");
        for k in 0..3 {
            assert_eq!(
                cells[idx - 2 + k].1,
                Color::Red,
                "preemption count must render red"
            );
        }
    }

    #[test]
    fn draw_does_not_flag_zero_preemptions_red() {
        let cells = draw_cells(&snap_with(Some(0.0)));
        // A zero counter must not add a red numeric cell. heat() may still
        // color the KV bar, but the bar uses block glyphs, not digits.
        let red_digits = cells
            .iter()
            .filter(|(s, c)| {
                *c == Color::Red && s.chars().next().is_some_and(|ch| ch.is_ascii_digit())
            })
            .count();
        assert_eq!(
            red_digits, 0,
            "zero preemptions must not render red: {cells:?}"
        );
    }

    #[test]
    fn draw_shows_dash_when_preemption_metric_absent() {
        let cells = draw_cells(&snap_with(None));
        let text: String = cells.iter().map(|c| c.0.clone()).collect();
        // No numeric preemption value renders for a missing metric.
        assert!(!text.contains("123"), "unexpected preemption value: {text}");
    }
}

#[cfg(test)]
mod issue12_ui_tests {
    use super::*;
    use crate::metrics::ModelStats;
    use ratatui::{backend::TestBackend, Terminal};

    fn draw_text(snap: &Snapshot) -> String {
        let mut terminal = Terminal::new(TestBackend::new(220, 24)).unwrap();
        let mut state = UiState::default();
        terminal.draw(|f| draw(f, snap, &mut state)).unwrap();
        terminal
            .backend()
            .buffer()
            .content
            .iter()
            .map(|c| c.symbol())
            .collect()
    }

    fn model(model: &str, endpoint: &str) -> ModelStats {
        ModelStats {
            model: model.to_string(),
            endpoint: endpoint.to_string(),
            ..Default::default()
        }
    }

    #[test]
    fn draw_renders_a_host_column() {
        let snap = Snapshot {
            models: vec![model("m1", "http://gpu-b:8107/metrics")],
            ..Default::default()
        };
        let text = draw_text(&snap);
        assert!(text.contains("HOST"), "header missing: {text}");
        assert!(text.contains("gpu-b:8107"), "host missing: {text}");
        assert!(!text.contains("ENDPOINT"), "old header leaked: {text}");
    }

    #[test]
    fn draw_groups_rows_by_host_even_when_urls_interleave() {
        let snap = Snapshot {
            models: vec![
                model("m-b", "http://gpu-h2:8104/metrics"),
                model("m-a", "http://gpu-h1:8104/metrics"),
                model("m-c", "http://gpu-h1:8107/metrics"),
            ],
            ..Default::default()
        };
        let text = draw_text(&snap);
        let h1 = text.find(" gpu-h1 ").expect("gpu-h1 header missing");
        let h2 = text.find(" gpu-h2 ").expect("gpu-h2 header missing");
        assert!(h1 < h2, "rows must group by host: {text}");
        assert!(text.contains("m-a") && text.contains("m-b") && text.contains("m-c"));
    }

    #[test]
    fn draw_shows_no_host_headers_for_a_single_host() {
        let snap = Snapshot {
            models: vec![
                model("m1", "http://127.0.0.1:8104/metrics"),
                model("m2", "http://127.0.0.1:8107/metrics"),
            ],
            ..Default::default()
        };
        let text = draw_text(&snap);
        // Same host, two ports: no group headers, one HOST value per row.
        assert!(
            !text.contains(" 127.0.0.1 "),
            "unexpected host header: {text}"
        );
        assert!(text.contains("127.0.0.1:8104") && text.contains("127.0.0.1:8107"));
    }
}
