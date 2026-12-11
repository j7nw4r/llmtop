//! Alert evaluation engine: a pure evaluation of alert rules against a
//! snapshot.
//!
//! `evaluate` is the only entry point. It takes the rules, a snapshot, the
//! mutable alert state, and a timestamp, and returns the events for that
//! poll. The function is pure: the same inputs produce the same outputs,
//! and all time comes from the caller's `now` parameter. It does no I/O
//! and reads no clock.
//!
//! Consumers (epic #33): the TUI poller surfaces events as row markers
//! and an alert strip; `--watch` maps severity to the exit code and sends
//! per-rule desktop notifications. The shared [`History`] ring buffer is
//! used by the TUI sparklines.

use std::{
    collections::{HashMap, VecDeque},
    time::Duration,
};

use crate::metrics::{GpuStats, ModelStats, Snapshot};

/// Alert severity levels, ordered from least to most urgent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    Info,
    Warn,
    Crit,
}

/// The comparison a rule makes against its metric value.
///
/// - `Above` / `Below`: the value crosses the threshold.
/// - `Rising`: edge-triggered on a counter increase over the last sample.
/// - `Changed`: the value differs from the last sample in any direction.
/// - `Down`: the metric is absent for the series.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Condition {
    Above,
    Below,
    Rising,
    Changed,
    Down,
}

impl Condition {
    fn name(self) -> &'static str {
        match self {
            Condition::Above => "above",
            Condition::Below => "below",
            Condition::Rising => "rising",
            Condition::Changed => "changed",
            Condition::Down => "down",
        }
    }
}

/// One alert rule: a metric name, a condition, and the timing and message
/// policy around it.
#[derive(Debug, Clone, PartialEq)]
pub struct AlertRule {
    /// Stable identifier echoed on every event this rule produces.
    pub id: String,
    /// Metric name addressing a snapshot field, such as `kv_cache_perc`
    /// or `util_pct`.
    pub metric: String,
    pub condition: Condition,
    /// Threshold for `Above` and `Below`; ignored by the other conditions.
    pub threshold: f64,
    /// The condition must hold continuously for this long before the rule
    /// fires. Zero fires on the first holding sample.
    pub sustain: Duration,
    /// After a fire, re-fires are suppressed for this long, even after the
    /// condition recovers and holds again.
    pub cooldown: Duration,
    pub severity: Severity,
    /// Optional message template. When set, it replaces the default
    /// message on fired events; cleared events keep the default message.
    /// The template can interpolate `{model}` and `{value}` on model
    /// series, and `{endpoint}` on model and endpoint series.
    pub message: Option<String>,
    /// Send a desktop notification when this rule fires. Watch mode acts
    /// on this flag: it notifies per fired rule, never once per poll.
    pub notify: bool,
    /// Glob (`*` and `?` wildcards) that scopes the rule to models whose
    /// name matches, for per-model rules. `None` applies the rule to
    /// every model series. A rule with a glob never matches GPU series.
    pub model_glob: Option<String>,
}

/// Which snapshot rows a metric addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricScope {
    /// One series per model row, keyed "endpoint|model".
    Model,
    /// One series per GPU row, keyed "gpu<index>".
    Gpu,
    /// One series per inference endpoint, keyed by endpoint URL.
    Endpoint,
}

impl MetricScope {
    /// Lowercase scope name for the `--print-metrics` listing.
    pub fn name(self) -> &'static str {
        match self {
            MetricScope::Model => "model",
            MetricScope::Gpu => "gpu",
            MetricScope::Endpoint => "endpoint",
        }
    }
}

/// One addressable metric: its rule name, the rows it addresses, and a
/// short description.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetricInfo {
    pub name: &'static str,
    pub scope: MetricScope,
    pub description: &'static str,
}

/// The canonical list of metric names a rule can address. Config
/// validation and `llmtop --print-metrics` both read this list, so the
/// two never drift apart.
pub fn metric_catalog() -> &'static [MetricInfo] {
    use MetricScope::{Endpoint, Gpu, Model};
    &[
        MetricInfo {
            name: "running",
            scope: Model,
            description: "Running requests",
        },
        MetricInfo {
            name: "waiting",
            scope: Model,
            description: "Waiting requests",
        },
        MetricInfo {
            name: "kv_cache_perc",
            scope: Model,
            description: "KV cache usage, 0.0-1.0",
        },
        MetricInfo {
            name: "preemptions",
            scope: Model,
            description: "Cumulative preemption counter",
        },
        MetricInfo {
            name: "prompt_tps",
            scope: Model,
            description: "Prompt (prefill) tokens per second",
        },
        MetricInfo {
            name: "gen_tps",
            scope: Model,
            description: "Generation (decode) tokens per second",
        },
        MetricInfo {
            name: "prefix_hit_rate",
            scope: Model,
            description: "Prefix cache hit rate, 0.0-1.0",
        },
        MetricInfo {
            name: "queue_p50",
            scope: Model,
            description: "Request queue time p50, seconds",
        },
        MetricInfo {
            name: "queue_p99",
            scope: Model,
            description: "Request queue time p99, seconds",
        },
        MetricInfo {
            name: "lat_p50",
            scope: Model,
            description: "End-to-end request latency p50, seconds",
        },
        MetricInfo {
            name: "lat_p99",
            scope: Model,
            description: "End-to-end request latency p99, seconds",
        },
        MetricInfo {
            name: "itl_p50",
            scope: Model,
            description: "Inter-token latency p50, seconds",
        },
        MetricInfo {
            name: "itl_p99",
            scope: Model,
            description: "Inter-token latency p99, seconds",
        },
        MetricInfo {
            name: "tpot_p50",
            scope: Model,
            description: "Time per output token p50, seconds",
        },
        MetricInfo {
            name: "tpot_p99",
            scope: Model,
            description: "Time per output token p99, seconds",
        },
        MetricInfo {
            name: "spec_accept_rate",
            scope: Model,
            description: "Speculative decoding acceptance rate, 0.0-1.0",
        },
        MetricInfo {
            name: "endpoint_up",
            scope: Endpoint,
            description: "Endpoint reachability: 1.0 up, 0.0 down",
        },
        MetricInfo {
            name: "util_pct",
            scope: Gpu,
            description: "GPU utilization, percent",
        },
        MetricInfo {
            name: "mem_copy_pct",
            scope: Gpu,
            description: "GPU memory-copy utilization, percent",
        },
        MetricInfo {
            name: "fb_used_mib",
            scope: Gpu,
            description: "GPU framebuffer used, MiB",
        },
        MetricInfo {
            name: "fb_free_mib",
            scope: Gpu,
            description: "GPU framebuffer free, MiB",
        },
        MetricInfo {
            name: "fb_total_mib",
            scope: Gpu,
            description: "GPU framebuffer total, MiB",
        },
        MetricInfo {
            name: "temp_c",
            scope: Gpu,
            description: "GPU temperature, Celsius",
        },
        MetricInfo {
            name: "power_w",
            scope: Gpu,
            description: "GPU power draw, watts",
        },
    ]
}

/// True when `name` addresses a snapshot field; see [`metric_catalog`].
pub fn is_known_metric(name: &str) -> bool {
    metric_catalog().iter().any(|m| m.name == name)
}

/// The built-in default rules: the three hardcoded watch alerts (KV
/// cache above 90%, a non-zero preemption counter, and a vLLM or Triton
/// endpoint down) expressed as engine rules. `--no-default-alerts`
/// removes them from the active rule list.
pub fn default_rules() -> Vec<AlertRule> {
    vec![
        AlertRule {
            id: "default-kv-cache-high".to_string(),
            metric: "kv_cache_perc".to_string(),
            condition: Condition::Above,
            threshold: 0.9,
            sustain: Duration::ZERO,
            cooldown: Duration::ZERO,
            severity: Severity::Warn,
            message: Some("KV cache above 90% on {model} ({endpoint})".to_string()),
            notify: true,
            model_glob: None,
        },
        AlertRule {
            id: "default-preemptions".to_string(),
            metric: "preemptions".to_string(),
            condition: Condition::Above,
            threshold: 0.0,
            sustain: Duration::ZERO,
            cooldown: Duration::ZERO,
            severity: Severity::Warn,
            message: Some("Preemption counter at {value} on {model}".to_string()),
            notify: true,
            model_glob: None,
        },
        AlertRule {
            id: "default-endpoint-down".to_string(),
            metric: "endpoint_up".to_string(),
            condition: Condition::Below,
            threshold: 0.5,
            sustain: Duration::ZERO,
            cooldown: Duration::ZERO,
            severity: Severity::Crit,
            message: Some("Inference endpoint down: {endpoint}".to_string()),
            notify: true,
            model_glob: None,
        },
    ]
}

/// Apply watch-mode actions to one poll's engine events. Send a desktop
/// notification for each fired event whose rule sets the `notify` flag,
/// passing the rule's (already interpolated) message. Returns true when
/// the process should exit: a crit-severity event fired. Warn and info
/// events only log; the caller prints them.
pub fn watch_exit(
    rules: &[AlertRule],
    events: &[AlertEvent],
    notify: &mut dyn FnMut(&str),
) -> bool {
    let mut exit = false;
    for event in events {
        if event.transition != Transition::Fired {
            continue;
        }
        if event.severity == Severity::Crit {
            exit = true;
        }
        let rule_notifies = rules
            .iter()
            .find(|r| r.id == event.rule_id)
            .is_some_and(|r| r.notify);
        if rule_notifies {
            notify(&event.message);
        }
    }
    exit
}

/// The direction a rule moved on one series.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transition {
    Fired,
    Cleared,
}

/// One rule transition on one series.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlertEvent {
    pub rule_id: String,
    /// The series key the event is about: "endpoint|model" for model
    /// series, "gpu<index>" for GPU series, or the endpoint URL for the
    /// endpoint series. The TUI maps events to rows with this key.
    pub series: String,
    pub severity: Severity,
    pub message: String,
    pub transition: Transition,
    /// Unix seconds of the evaluation that produced the event (the
    /// caller's `now`).
    pub timestamp: i64,
}

/// Number of recent samples the engine keeps per rule series.
const STATE_HISTORY_CAP: usize = 60;

/// Bounded ring buffer of recent samples for one series. The alert engine
/// keeps one per rule series for the sustainability window; the TUI
/// sparklines use the same store, so both share one history mechanism.
#[derive(Debug, Clone)]
pub struct History {
    samples: VecDeque<f64>,
    cap: usize,
}

impl History {
    /// A ring buffer holding at most `cap` samples.
    pub fn new(cap: usize) -> Self {
        Self {
            samples: VecDeque::with_capacity(cap),
            cap: cap.max(1),
        }
    }

    /// Append a sample, dropping the oldest one when the buffer is full.
    pub fn push(&mut self, v: f64) {
        if self.samples.len() == self.cap {
            self.samples.pop_front();
        }
        self.samples.push_back(v);
    }

    /// The recent samples, oldest first.
    pub fn iter(&self) -> impl Iterator<Item = &f64> {
        self.samples.iter()
    }
}

impl Default for History {
    fn default() -> Self {
        Self::new(STATE_HISTORY_CAP)
    }
}

/// Evaluation state for all alert rules: per rule and series, a ring
/// buffer of recent samples (sustainability window), the last-seen metric
/// value (rising edges), the firing status, and the last-fire time
/// (cooldown).
#[derive(Debug, Clone, Default)]
pub struct AlertState {
    series: HashMap<String, SeriesState>,
}

#[derive(Debug, Clone, Default)]
struct SeriesState {
    history: History,
    /// When the condition started holding continuously, if it holds.
    hold_since: Option<i64>,
    /// The last-seen metric value, for rising and changed edges.
    last_value: Option<f64>,
    firing: bool,
    last_fire: Option<i64>,
}

/// Evaluate every rule against the snapshot and return the events for
/// this poll. Pure function: the same rules, snapshot, state, and `now`
/// always produce the same events. Time comes from `now` (unix seconds);
/// the function reads no clock and does no I/O.
pub fn evaluate(
    rules: &[AlertRule],
    snap: &Snapshot,
    state: &mut AlertState,
    now: i64,
) -> Vec<AlertEvent> {
    let mut events = Vec::new();
    for rule in rules {
        for (key, value) in series_for(snap, &rule.metric) {
            if !applies_to(rule, &key) {
                continue;
            }
            eval_series(rule, &key, value, state, now, &mut events);
        }
    }
    events
}

/// True when a rule applies to one series. A rule with a model glob
/// applies only to model series whose model name matches the glob; it
/// never matches GPU or endpoint series.
fn applies_to(rule: &AlertRule, key: &str) -> bool {
    match &rule.model_glob {
        None => true,
        Some(glob) => match key.split_once('|') {
            Some((_, model)) => glob_match(glob, model),
            None => false,
        },
    }
}

/// Match text against a shell-style glob: `*` matches any run of
/// characters, `?` matches one character, all other characters match
/// literally.
fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0, 0);
    // Backtracking: on a mismatch after a `*`, retry the `*` against the
    // next character of the text.
    let mut star: Option<usize> = None;
    let mut star_t = 0;
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some(pi);
            star_t = ti;
            pi += 1;
        } else if let Some(s) = star {
            star_t += 1;
            pi = s + 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// Advance one rule over one series and append any transition event.
fn eval_series(
    rule: &AlertRule,
    key: &str,
    value: Option<f64>,
    state: &mut AlertState,
    now: i64,
    events: &mut Vec<AlertEvent>,
) {
    let st = state
        .series
        .entry(format!("{}\u{1}{key}", rule.id))
        .or_default();
    if let Some(v) = value {
        st.history.push(v);
    }
    // Edge conditions compare against the last-seen value before this
    // poll's sample; update it only after the comparison.
    let holds = match rule.condition {
        Condition::Above => value.is_some_and(|v| v > rule.threshold),
        Condition::Below => value.is_some_and(|v| v < rule.threshold),
        Condition::Rising => match (value, st.last_value) {
            (Some(v), Some(prev)) => v > prev,
            _ => false,
        },
        Condition::Changed => match (value, st.last_value) {
            (Some(v), Some(prev)) => v != prev,
            _ => false,
        },
        Condition::Down => value.is_none(),
    };
    if let Some(v) = value {
        st.last_value = Some(v);
    }

    if !holds {
        // Recovery: reset the sustain window and clear a firing rule.
        st.hold_since = None;
        if st.firing {
            st.firing = false;
            events.push(AlertEvent {
                rule_id: rule.id.clone(),
                series: key.to_string(),
                severity: rule.severity,
                message: cleared_message(rule, key),
                transition: Transition::Cleared,
                timestamp: now,
            });
        }
        return;
    }

    // The condition holds: start or continue the sustain window.
    let since = *st.hold_since.get_or_insert(now);
    if Duration::from_secs((now - since).max(0) as u64) < rule.sustain {
        return;
    }
    if st.firing {
        return;
    }
    // Cooldown: suppress re-fires inside the window after the last fire.
    if let Some(fired_at) = st.last_fire {
        if Duration::from_secs((now - fired_at).max(0) as u64) < rule.cooldown {
            return;
        }
    }
    st.firing = true;
    st.last_fire = Some(now);
    events.push(AlertEvent {
        rule_id: rule.id.clone(),
        series: key.to_string(),
        severity: rule.severity,
        message: fired_message(rule, key, value),
        transition: Transition::Fired,
        timestamp: now,
    });
}

/// The message for a fired event: the rule's template when set, else the
/// metric, condition, series, and current value.
fn fired_message(rule: &AlertRule, key: &str, value: Option<f64>) -> String {
    if let Some(template) = &rule.message {
        return interpolate(template, key, value);
    }
    let val = value
        .map(|v| v.to_string())
        .unwrap_or_else(|| "-".to_string());
    match rule.condition {
        Condition::Above | Condition::Below => format!(
            "{} {} {} on {} (value {})",
            rule.metric,
            rule.condition.name(),
            rule.threshold,
            key,
            val
        ),
        _ => format!(
            "{} {} on {} (value {})",
            rule.metric,
            rule.condition.name(),
            key,
            val
        ),
    }
}

/// The message for a cleared event.
fn cleared_message(rule: &AlertRule, key: &str) -> String {
    format!("{} recovered on {}", rule.metric, key)
}

/// Replace the `{model}`, `{endpoint}`, and `{value}` placeholders in a
/// message template. `{model}` and `{endpoint}` fill from a model series
/// key ("endpoint|model"); `{endpoint}` also fills from an endpoint
/// series key, which is the endpoint URL itself. On other series the
/// placeholders stay as written. `{value}` fills with the current metric
/// value, or "-" when the metric is absent. Placeholders that are not in
/// this list stay as written.
fn interpolate(template: &str, key: &str, value: Option<f64>) -> String {
    let (endpoint, model) = match key.split_once('|') {
        Some((e, m)) => (Some(e), Some(m)),
        // An endpoint series key is the endpoint URL itself.
        None if key.contains("://") => (Some(key), None),
        None => (None, None),
    };
    let val = value
        .map(|v| v.to_string())
        .unwrap_or_else(|| "-".to_string());
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(start) = rest.find('{') {
        out.push_str(&rest[..start]);
        match rest[start + 1..].find('}') {
            Some(end) => {
                let ph = &rest[start + 1..start + 1 + end];
                let filled = match ph {
                    "model" => model.map(str::to_string),
                    "endpoint" => endpoint.map(str::to_string),
                    "value" => Some(val.clone()),
                    _ => None,
                };
                match filled {
                    Some(v) => out.push_str(&v),
                    // Unknown placeholders, and {model} or {endpoint} on
                    // series without a model, stay as written.
                    None => {
                        out.push('{');
                        out.push_str(ph);
                        out.push('}');
                    }
                }
                rest = &rest[start + end + 2..];
            }
            None => break,
        }
    }
    out.push_str(rest);
    out
}

/// The metric value one model row carries for a metric name, or None when
/// the metric name is unknown for model rows. The inner Option is the
/// metric value, which is None for metrics the server does not export.
fn model_metric(m: &ModelStats, metric: &str) -> Option<Option<f64>> {
    Some(match metric {
        "running" => Some(m.running),
        "waiting" => Some(m.waiting),
        "kv_cache_perc" => Some(m.kv_cache_perc),
        "preemptions" => m.preemptions,
        "prompt_tps" => m.prompt_tps,
        "gen_tps" => m.gen_tps,
        "prefix_hit_rate" => m.prefix_hit_rate,
        "queue_p50" => m.queue_p50,
        "queue_p99" => m.queue_p99,
        "lat_p50" => m.lat_p50,
        "lat_p99" => m.lat_p99,
        "itl_p50" => m.itl_p50,
        "itl_p99" => m.itl_p99,
        "tpot_p50" => m.tpot_p50,
        "tpot_p99" => m.tpot_p99,
        "spec_accept_rate" => m.spec_accept_rate,
        _ => return None,
    })
}

/// The metric value one GPU row carries for a metric name, or None when
/// the metric name is unknown for GPU rows.
fn gpu_metric(g: &GpuStats, metric: &str) -> Option<f64> {
    match metric {
        "util_pct" => Some(g.util_pct),
        "mem_copy_pct" => Some(g.mem_copy_pct),
        "fb_used_mib" => Some(g.fb_used_mib),
        "fb_free_mib" => Some(g.fb_free_mib),
        "fb_total_mib" => Some(g.fb_total_mib),
        "temp_c" => Some(g.temp_c),
        "power_w" => Some(g.power_w),
        _ => None,
    }
}

/// The endpoint URL in a scrape-failure error string of the form
/// "<Kind> <url>: <detail>" for an inference endpoint (vLLM or Triton),
/// or None for other errors (DCGM is not an inference endpoint).
fn endpoint_error_url(err: &str) -> Option<String> {
    let rest = err
        .strip_prefix("vLLM ")
        .or_else(|| err.strip_prefix("Triton "))?;
    let url = rest.split_whitespace().next()?;
    let url = url.trim_end_matches(':');
    (!url.is_empty()).then(|| url.to_string())
}

/// Resolve a metric name to the series it maps to in the snapshot. Model
/// metrics key series as "endpoint|model"; GPU metrics key them as
/// "gpu<index>"; `endpoint_up` keys them by endpoint URL. An unknown
/// metric name maps to no series.
fn series_for(snap: &Snapshot, metric: &str) -> Vec<(String, Option<f64>)> {
    let mut out = Vec::new();
    if metric == "endpoint_up" {
        // Endpoints whose scrape failed are down (0.0); endpoints that
        // produced model rows are up (1.0).
        let down: Vec<String> = snap
            .errors
            .iter()
            .filter_map(|e| endpoint_error_url(e))
            .collect();
        let mut seen: Vec<&str> = Vec::new();
        for m in &snap.models {
            if seen.contains(&m.endpoint.as_str()) || down.contains(&m.endpoint) {
                continue;
            }
            seen.push(&m.endpoint);
            out.push((m.endpoint.clone(), Some(1.0)));
        }
        for url in down {
            out.push((url, Some(0.0)));
        }
        return out;
    }
    for m in &snap.models {
        if let Some(v) = model_metric(m, metric) {
            out.push((format!("{}|{}", m.endpoint, m.model), v));
        }
    }
    for g in &snap.gpus {
        if let Some(v) = gpu_metric(g, metric) {
            out.push((format!("gpu{}", g.index), Some(v)));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::{GpuStats, ModelStats, Snapshot};
    use std::time::Duration;

    fn rule(condition: Condition) -> AlertRule {
        rule_with(condition, 0, 0)
    }

    /// One rule on the kv_cache_perc metric, "m1" at one endpoint, with the
    /// given sustain and cooldown in seconds.
    fn rule_with(condition: Condition, sustain: u64, cooldown: u64) -> AlertRule {
        AlertRule {
            id: "r1".to_string(),
            metric: "kv_cache_perc".to_string(),
            condition,
            threshold: 0.9,
            sustain: Duration::from_secs(sustain),
            cooldown: Duration::from_secs(cooldown),
            severity: Severity::Warn,
            message: None,
            notify: false,
            model_glob: None,
        }
    }

    fn kv_snap(kv: f64) -> Snapshot {
        Snapshot {
            models: vec![ModelStats {
                endpoint: "http://h:8104/metrics".to_string(),
                model: "m1".to_string(),
                kv_cache_perc: kv,
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    fn counter_snap(preemptions: Option<f64>) -> Snapshot {
        Snapshot {
            models: vec![ModelStats {
                endpoint: "http://h:8104/metrics".to_string(),
                model: "m1".to_string(),
                preemptions,
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    fn rule_on(metric: &str, condition: Condition) -> AlertRule {
        AlertRule {
            metric: metric.to_string(),
            ..rule(condition)
        }
    }

    #[test]
    fn above_fires_immediately_without_sustain() {
        let r = rule(Condition::Above);
        let mut state = AlertState::default();
        let events = evaluate(&[r], &kv_snap(0.95), &mut state, 100);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].transition, Transition::Fired);
        assert_eq!(events[0].rule_id, "r1");
        assert_eq!(events[0].severity, Severity::Warn);
        assert_eq!(events[0].timestamp, 100);
    }

    #[test]
    fn sustain_delays_the_fire_until_the_duration_passed() {
        let r = rule_with(Condition::Above, 30, 0);
        let mut state = AlertState::default();
        let snap = kv_snap(0.95);
        assert!(evaluate(std::slice::from_ref(&r), &snap, &mut state, 0).is_empty());
        assert!(evaluate(std::slice::from_ref(&r), &snap, &mut state, 10).is_empty());
        assert!(evaluate(std::slice::from_ref(&r), &snap, &mut state, 29).is_empty());
        let events = evaluate(&[r], &snap, &mut state, 30);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].transition, Transition::Fired);
        assert_eq!(events[0].timestamp, 30);
    }

    #[test]
    fn sustain_window_resets_when_the_condition_drops() {
        let r = rule_with(Condition::Above, 30, 0);
        let mut state = AlertState::default();
        // Holds at t=0, drops at t=10: the window restarts at t=20.
        assert!(evaluate(std::slice::from_ref(&r), &kv_snap(0.95), &mut state, 0).is_empty());
        assert!(evaluate(std::slice::from_ref(&r), &kv_snap(0.5), &mut state, 10).is_empty());
        assert!(evaluate(std::slice::from_ref(&r), &kv_snap(0.95), &mut state, 20).is_empty());
        // 29 s of holding at t=49: still short of the 30 s sustain.
        assert!(evaluate(std::slice::from_ref(&r), &kv_snap(0.95), &mut state, 49).is_empty());
        let events = evaluate(&[r], &kv_snap(0.95), &mut state, 50);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].transition, Transition::Fired);
    }

    #[test]
    fn rising_fires_once_per_counter_increase() {
        let r = rule_on("preemptions", Condition::Rising);
        let mut state = AlertState::default();
        // First sample seeds the counter: no edge.
        assert!(evaluate(
            std::slice::from_ref(&r),
            &counter_snap(Some(10.0)),
            &mut state,
            0
        )
        .is_empty());
        // A flat counter is not an edge.
        assert!(evaluate(
            std::slice::from_ref(&r),
            &counter_snap(Some(10.0)),
            &mut state,
            1
        )
        .is_empty());
        // An increase is an edge.
        let events = evaluate(
            std::slice::from_ref(&r),
            &counter_snap(Some(15.0)),
            &mut state,
            2,
        );
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].transition, Transition::Fired);
    }

    #[test]
    fn rising_emits_cleared_on_a_flat_sample_and_rearms() {
        let r = rule_on("preemptions", Condition::Rising);
        let mut state = AlertState::default();
        evaluate(
            std::slice::from_ref(&r),
            &counter_snap(Some(10.0)),
            &mut state,
            0,
        );
        evaluate(
            std::slice::from_ref(&r),
            &counter_snap(Some(15.0)),
            &mut state,
            1,
        );
        // The edge passed: the rule recovers on the next flat sample.
        let events = evaluate(
            std::slice::from_ref(&r),
            &counter_snap(Some(15.0)),
            &mut state,
            2,
        );
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].transition, Transition::Cleared);
        // The next increase fires again (zero cooldown).
        let events = evaluate(&[r], &counter_snap(Some(20.0)), &mut state, 3);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].transition, Transition::Fired);
    }

    #[test]
    fn changed_fires_on_any_change_including_decreases() {
        let mut state = AlertState::default();
        let r = rule(Condition::Changed);
        // First sample seeds the last value: no event.
        assert!(evaluate(std::slice::from_ref(&r), &kv_snap(0.5), &mut state, 0).is_empty());
        // A rise is a change: fire.
        let events = evaluate(std::slice::from_ref(&r), &kv_snap(0.6), &mut state, 1);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].transition, Transition::Fired);
        // A flat sample is not a change: the rule recovers and re-arms.
        let events = evaluate(std::slice::from_ref(&r), &kv_snap(0.6), &mut state, 2);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].transition, Transition::Cleared);
        // A drop is a change too: fire again.
        let events = evaluate(&[r], &kv_snap(0.4), &mut state, 3);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].transition, Transition::Fired);
    }

    #[test]
    fn cooldown_suppresses_refires_inside_the_window() {
        let r = rule_with(Condition::Above, 0, 60);
        let mut state = AlertState::default();
        let events = evaluate(std::slice::from_ref(&r), &kv_snap(0.95), &mut state, 0);
        assert_eq!(events.len(), 1);
        // Recovery clears the rule at t=10.
        let events = evaluate(std::slice::from_ref(&r), &kv_snap(0.5), &mut state, 10);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].transition, Transition::Cleared);
        // The condition returns at t=20, inside the 60 s cooldown: muted.
        assert!(evaluate(std::slice::from_ref(&r), &kv_snap(0.95), &mut state, 20).is_empty());
        assert!(evaluate(std::slice::from_ref(&r), &kv_snap(0.95), &mut state, 59).is_empty());
        // At t=60 the cooldown has expired: fire again.
        let events = evaluate(&[r], &kv_snap(0.95), &mut state, 60);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].transition, Transition::Fired);
        assert_eq!(events[0].timestamp, 60);
    }

    #[test]
    fn recovery_rearms_a_fired_rule() {
        let r = rule(Condition::Above);
        let mut state = AlertState::default();
        assert_eq!(
            evaluate(std::slice::from_ref(&r), &kv_snap(0.95), &mut state, 0).len(),
            1
        );
        // The value drops below the threshold: the rule recovers.
        let events = evaluate(std::slice::from_ref(&r), &kv_snap(0.5), &mut state, 10);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].transition, Transition::Cleared);
        // A later rise fires again.
        let events = evaluate(&[r], &kv_snap(0.95), &mut state, 20);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].transition, Transition::Fired);
    }

    #[test]
    fn no_cleared_event_without_a_prior_fire() {
        let r = rule(Condition::Above);
        let mut state = AlertState::default();
        // Healthy the whole time: no events at all.
        assert!(evaluate(&[r], &kv_snap(0.5), &mut state, 0).is_empty());
    }

    #[test]
    fn below_fires_under_the_threshold() {
        let mut state = AlertState::default();
        let r = rule(Condition::Below);
        assert!(evaluate(std::slice::from_ref(&r), &kv_snap(0.95), &mut state, 0).is_empty());
        let events = evaluate(&[r], &kv_snap(0.5), &mut state, 1);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].transition, Transition::Fired);
    }

    #[test]
    fn down_fires_when_the_metric_is_absent_and_clears_on_return() {
        let r = rule_on("preemptions", Condition::Down);
        let mut state = AlertState::default();
        let events = evaluate(std::slice::from_ref(&r), &counter_snap(None), &mut state, 0);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].transition, Transition::Fired);
        // The metric returns: the rule recovers.
        let events = evaluate(&[r], &counter_snap(Some(1.0)), &mut state, 1);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].transition, Transition::Cleared);
    }

    #[test]
    fn unknown_metric_produces_no_events() {
        let r = rule_on("no_such_metric", Condition::Above);
        let mut state = AlertState::default();
        assert!(evaluate(&[r], &kv_snap(0.95), &mut state, 0).is_empty());
        let mut empty = AlertState::default();
        assert!(evaluate(
            &[rule_on("no_such_metric", Condition::Down)],
            &kv_snap(0.95),
            &mut empty,
            0
        )
        .is_empty());
    }

    #[test]
    fn gpu_metrics_are_addressable() {
        let r = rule_on("util_pct", Condition::Above);
        let mut state = AlertState::default();
        let snap = Snapshot {
            gpus: vec![GpuStats {
                index: 0,
                util_pct: 95.0,
                ..Default::default()
            }],
            ..Default::default()
        };
        let events = evaluate(&[r], &snap, &mut state, 0);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].transition, Transition::Fired);
        assert!(
            events[0].message.contains("gpu0"),
            "series key missing: {}",
            events[0].message
        );
    }

    #[test]
    fn rules_are_isolated_per_series() {
        let snap = Snapshot {
            models: vec![
                ModelStats {
                    endpoint: "http://h1:8104/metrics".to_string(),
                    model: "cold".to_string(),
                    kv_cache_perc: 0.1,
                    ..Default::default()
                },
                ModelStats {
                    endpoint: "http://h2:8104/metrics".to_string(),
                    model: "hot".to_string(),
                    kv_cache_perc: 0.95,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let mut state = AlertState::default();
        let events = evaluate(&[rule(Condition::Above)], &snap, &mut state, 0);
        assert_eq!(events.len(), 1);
        assert!(
            events[0].message.contains("hot"),
            "only the hot series may fire: {}",
            events[0].message
        );
    }

    #[test]
    fn message_template_overrides_the_default_message() {
        let mut r = rule(Condition::Above);
        r.message = Some("KV cache is hot".to_string());
        let mut state = AlertState::default();
        let events = evaluate(&[r], &kv_snap(0.95), &mut state, 0);
        assert_eq!(events[0].message, "KV cache is hot");
    }

    #[test]
    fn template_interpolates_model_endpoint_and_value() {
        let mut r = rule(Condition::Above);
        r.message =
            Some("KV cache nearly full on {model} at {endpoint} (value {value})".to_string());
        let mut state = AlertState::default();
        let events = evaluate(&[r], &kv_snap(0.95), &mut state, 0);
        assert_eq!(
            events[0].message,
            "KV cache nearly full on m1 at http://h:8104/metrics (value 0.95)"
        );
    }

    #[test]
    fn template_leaves_unknown_and_absent_placeholders_as_written() {
        let mut r = rule_on("preemptions", Condition::Down);
        r.message = Some("{model} {nope}".to_string());
        let mut state = AlertState::default();
        // The metric is absent: {value} is not in the template, but the
        // model fills and the unknown placeholder stays literal.
        let events = evaluate(&[r], &counter_snap(None), &mut state, 0);
        assert_eq!(events[0].message, "m1 {nope}");
        // A GPU series has no model or endpoint: both stay literal.
        let mut g = rule_on("util_pct", Condition::Above);
        g.message = Some("{model} at {value}".to_string());
        let snap = Snapshot {
            gpus: vec![GpuStats {
                index: 0,
                util_pct: 95.0,
                ..Default::default()
            }],
            ..Default::default()
        };
        let mut state = AlertState::default();
        let events = evaluate(&[g], &snap, &mut state, 0);
        assert_eq!(events[0].message, "{model} at 95");
    }

    #[test]
    fn template_value_is_a_dash_when_the_metric_is_absent() {
        let mut r = rule_on("preemptions", Condition::Down);
        r.message = Some("preemptions at {value}".to_string());
        let mut state = AlertState::default();
        let events = evaluate(&[r], &counter_snap(None), &mut state, 0);
        assert_eq!(events[0].message, "preemptions at -");
    }

    #[test]
    fn glob_match_covers_star_question_and_literal() {
        assert!(glob_match("llama*", "llama3-70b"));
        assert!(!glob_match("llama*", "qlama3"));
        assert!(glob_match("*4*", "qwen34b"));
        assert!(glob_match("qwen?4", "qwen34"));
        assert!(!glob_match("qwen?4", "qwen34b"));
        assert!(glob_match("exact", "exact"));
        assert!(!glob_match("exact", "exacts"));
        assert!(glob_match("*", ""));
        assert!(glob_match("a*c", "abbbc"));
        assert!(!glob_match("a*c", "abcb"));
    }

    #[test]
    fn model_glob_scopes_the_rule_to_matching_models() {
        let mut r = rule(Condition::Above);
        r.model_glob = Some("hot-*".to_string());
        let snap = Snapshot {
            models: vec![
                ModelStats {
                    endpoint: "http://h1:8104/metrics".to_string(),
                    model: "cold-1".to_string(),
                    kv_cache_perc: 0.95,
                    ..Default::default()
                },
                ModelStats {
                    endpoint: "http://h2:8104/metrics".to_string(),
                    model: "hot-1".to_string(),
                    kv_cache_perc: 0.95,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let mut state = AlertState::default();
        let events = evaluate(&[r], &snap, &mut state, 0);
        assert_eq!(events.len(), 1);
        assert!(
            events[0].message.contains("hot-1"),
            "only the glob match may fire: {}",
            events[0].message
        );
    }

    #[test]
    fn model_glob_never_matches_gpu_series() {
        let mut r = rule_on("util_pct", Condition::Above);
        r.model_glob = Some("*".to_string());
        let snap = Snapshot {
            gpus: vec![GpuStats {
                index: 0,
                util_pct: 95.0,
                ..Default::default()
            }],
            ..Default::default()
        };
        let mut state = AlertState::default();
        assert!(evaluate(&[r], &snap, &mut state, 0).is_empty());
    }

    #[test]
    fn endpoint_up_series_marks_answered_endpoints_up_and_failed_ones_down() {
        let snap = Snapshot {
            models: vec![ModelStats {
                endpoint: "http://up:8104/metrics".to_string(),
                model: "m1".to_string(),
                ..Default::default()
            }],
            errors: vec!["vLLM http://down:8104/metrics: connection refused".to_string()],
            ..Default::default()
        };
        let mut series = series_for(&snap, "endpoint_up");
        series.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(
            series,
            vec![
                ("http://down:8104/metrics".to_string(), Some(0.0)),
                ("http://up:8104/metrics".to_string(), Some(1.0)),
            ]
        );
    }

    #[test]
    fn endpoint_down_fires_when_an_endpoint_errors_and_clears_on_return() {
        let mut r = rule_on("endpoint_up", Condition::Below);
        r.threshold = 0.5;
        let mut state = AlertState::default();
        let down = Snapshot {
            errors: vec!["Triton http://down:8105/metrics: connection refused".to_string()],
            ..Default::default()
        };
        let events = evaluate(std::slice::from_ref(&r), &down, &mut state, 0);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].transition, Transition::Fired);
        assert_eq!(events[0].severity, Severity::Warn);
        // The endpoint answers again: the rule recovers.
        let up = Snapshot {
            models: vec![ModelStats {
                endpoint: "http://down:8105/metrics".to_string(),
                model: "m1".to_string(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let events = evaluate(std::slice::from_ref(&r), &up, &mut state, 1);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].transition, Transition::Cleared);
    }

    #[test]
    fn dcgm_errors_are_not_inference_endpoints() {
        assert_eq!(
            endpoint_error_url("DCGM http://h:9400/metrics: refused"),
            None
        );
        assert_eq!(
            endpoint_error_url("vLLM http://h:8104/metrics: refused"),
            Some("http://h:8104/metrics".to_string())
        );
    }

    #[test]
    fn default_rules_cover_the_three_builtin_watch_alerts() {
        let rules = default_rules();
        assert_eq!(rules.len(), 3);
        assert_eq!(rules[0].metric, "kv_cache_perc");
        assert_eq!(rules[0].condition, Condition::Above);
        assert_eq!(rules[0].threshold, 0.9);
        assert_eq!(rules[0].severity, Severity::Warn);
        assert_eq!(rules[1].metric, "preemptions");
        assert_eq!(rules[1].condition, Condition::Above);
        assert_eq!(rules[1].threshold, 0.0);
        assert_eq!(rules[2].metric, "endpoint_up");
        assert_eq!(rules[2].condition, Condition::Below);
        let ids: Vec<&str> = rules.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(ids.len(), 3);
        assert!(ids.windows(2).all(|w| w[0] != w[1]), "ids must differ");
    }

    #[test]
    fn default_rules_fire_on_the_builtin_conditions() {
        let snap = Snapshot {
            models: vec![ModelStats {
                endpoint: "http://h:8104/metrics".to_string(),
                model: "m1".to_string(),
                kv_cache_perc: 0.95,
                preemptions: Some(5.0),
                ..Default::default()
            }],
            errors: vec!["vLLM http://down:8107/metrics: refused".to_string()],
            ..Default::default()
        };
        let mut state = AlertState::default();
        let events = evaluate(&default_rules(), &snap, &mut state, 0);
        assert_eq!(events.len(), 3, "one event per built-in: {events:?}");
        assert!(events.iter().all(|e| e.transition == Transition::Fired));
        let kv = events
            .iter()
            .find(|e| e.rule_id == "default-kv-cache-high")
            .unwrap();
        assert!(
            kv.message.contains("m1"),
            "template must fill: {}",
            kv.message
        );
    }

    #[test]
    fn catalog_names_match_the_metric_lookups() {
        let m = ModelStats::default();
        let g = GpuStats::default();
        let mut model_names = Vec::new();
        let mut gpu_names = Vec::new();
        let mut endpoint_names = Vec::new();
        for info in metric_catalog() {
            match info.scope {
                MetricScope::Model => {
                    assert!(
                        model_metric(&m, info.name).is_some(),
                        "catalog model metric '{}' has no lookup",
                        info.name
                    );
                    model_names.push(info.name);
                }
                MetricScope::Gpu => {
                    assert!(
                        gpu_metric(&g, info.name).is_some(),
                        "catalog gpu metric '{}' has no lookup",
                        info.name
                    );
                    gpu_names.push(info.name);
                }
                MetricScope::Endpoint => endpoint_names.push(info.name),
            }
        }
        // Pin the catalog against drift in either direction.
        assert_eq!(
            model_names,
            vec![
                "running",
                "waiting",
                "kv_cache_perc",
                "preemptions",
                "prompt_tps",
                "gen_tps",
                "prefix_hit_rate",
                "queue_p50",
                "queue_p99",
                "lat_p50",
                "lat_p99",
                "itl_p50",
                "itl_p99",
                "tpot_p50",
                "tpot_p99",
                "spec_accept_rate",
            ]
        );
        assert_eq!(
            gpu_names,
            vec![
                "util_pct",
                "mem_copy_pct",
                "fb_used_mib",
                "fb_free_mib",
                "fb_total_mib",
                "temp_c",
                "power_w",
            ]
        );
        assert_eq!(endpoint_names, vec!["endpoint_up"]);
        assert!(is_known_metric("kv_cache_perc"));
        assert!(is_known_metric("endpoint_up"));
        assert!(!is_known_metric("kv_cache_percent"));
    }

    #[test]
    fn events_carry_the_series_key() {
        let mut state = AlertState::default();
        let events = evaluate(&[rule(Condition::Above)], &kv_snap(0.95), &mut state, 0);
        assert_eq!(events.len(), 1);
        // The TUI maps events to rows with this key.
        assert_eq!(events[0].series, "http://h:8104/metrics|m1");
    }

    #[test]
    fn default_message_names_the_metric_condition_and_series() {
        let mut state = AlertState::default();
        let events = evaluate(&[rule(Condition::Above)], &kv_snap(0.95), &mut state, 0);
        let msg = &events[0].message;
        assert!(msg.contains("kv_cache_perc"), "metric missing: {msg}");
        assert!(msg.contains("above"), "condition missing: {msg}");
        assert!(
            msg.contains("http://h:8104/metrics|m1"),
            "series missing: {msg}"
        );
        assert!(msg.contains("0.95"), "value missing: {msg}");
    }

    #[test]
    fn evaluate_is_deterministic_for_identical_inputs() {
        let rules = vec![
            rule_with(Condition::Above, 10, 20),
            rule_on("preemptions", Condition::Rising),
        ];
        let snaps = vec![kv_snap(0.95), kv_snap(0.5), kv_snap(0.99), kv_snap(0.99)];
        // Two fresh states fed the same inputs must produce the same
        // events: evaluate reads no hidden clock and does no I/O.
        let run = |state: &mut AlertState| -> Vec<AlertEvent> {
            let mut out = Vec::new();
            for (i, snap) in snaps.iter().enumerate() {
                out.extend(evaluate(&rules, snap, state, i as i64 * 10));
            }
            out
        };
        let mut a = AlertState::default();
        let mut b = AlertState::default();
        assert_eq!(run(&mut a), run(&mut b));
        // Running one evaluation twice on identical states repeats it.
        let mut x = a.clone();
        let mut y = a.clone();
        assert_eq!(
            evaluate(&rules, &snaps[3], &mut x, 100),
            evaluate(&rules, &snaps[3], &mut y, 100)
        );
    }

    #[test]
    fn history_keeps_only_the_newest_samples() {
        let mut h = History::new(3);
        let vals: Vec<f64> = h.iter().copied().collect();
        assert!(vals.is_empty());
        for v in [1.0, 2.0, 3.0, 4.0, 5.0] {
            h.push(v);
        }
        let vals: Vec<f64> = h.iter().copied().collect();
        assert_eq!(vals, vec![3.0, 4.0, 5.0]);
    }

    #[test]
    fn evaluate_records_samples_in_the_series_history() {
        let mut state = AlertState::default();
        let r = rule(Condition::Above);
        let snap = kv_snap(0.95);
        evaluate(std::slice::from_ref(&r), &snap, &mut state, 0);
        evaluate(std::slice::from_ref(&r), &snap, &mut state, 1);
        // The sustainability window holds the recent samples per series.
        let st = state
            .series
            .get("r1\u{1}http://h:8104/metrics|m1")
            .expect("series state missing");
        let vals: Vec<f64> = st.history.iter().copied().collect();
        assert_eq!(vals, vec![0.95, 0.95]);
        assert!(st.firing);
        assert_eq!(st.last_fire, Some(0));
    }

    // Watch-mode migration tests: severity to exit codes, per-rule
    // notifications, and cooldown-guarded notifications across polls.

    #[test]
    fn watch_exit_triggers_only_on_crit_events() {
        let rules = default_rules();
        let mut state = AlertState::default();
        let drop_notify = &mut |_msg: &str| {};
        // A warn event (KV cache high) must not trigger an exit.
        let events = evaluate(&rules, &kv_snap(0.95), &mut state, 0);
        assert!(!events.is_empty());
        assert!(events.iter().all(|e| e.severity == Severity::Warn));
        assert!(!watch_exit(&rules, &events, drop_notify));
        // A crit event (endpoint down) must trigger an exit.
        let down = Snapshot {
            errors: vec!["vLLM http://down:8107/metrics: refused".to_string()],
            ..Default::default()
        };
        let events = evaluate(&rules, &down, &mut state, 1);
        assert!(
            events.iter().any(|e| e.severity == Severity::Crit),
            "endpoint-down must be crit: {events:?}"
        );
        assert!(watch_exit(&rules, &events, drop_notify));
        // A cleared event alone never triggers an exit.
        let up = Snapshot {
            models: vec![ModelStats {
                endpoint: "http://down:8107/metrics".to_string(),
                model: "m1".to_string(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let events = evaluate(&rules, &up, &mut state, 2);
        assert!(
            events.iter().any(|e| e.transition == Transition::Cleared),
            "recovery must clear: {events:?}"
        );
        assert!(!watch_exit(&rules, &events, drop_notify));
    }

    #[test]
    fn notify_sends_once_per_fired_rule_with_the_notify_flag() {
        let mut loud = rule(Condition::Above);
        loud.notify = true;
        loud.message = Some("KV hot on {model}".to_string());
        let mut quiet = rule(Condition::Above);
        quiet.id = "r2".to_string();
        quiet.notify = false;
        let rules = vec![loud.clone(), quiet.clone()];
        let mut state = AlertState::default();
        let events = evaluate(&rules, &kv_snap(0.95), &mut state, 0);
        assert_eq!(events.len(), 2);
        let mut sent: Vec<String> = Vec::new();
        watch_exit(&rules, &events, &mut |m| sent.push(m.to_string()));
        // Only the notify rule notifies, and it sends the rule message.
        assert_eq!(sent, vec!["KV hot on m1".to_string()]);
    }

    #[test]
    fn cooldown_prevents_repeated_notifications_across_polls() {
        let mut r = rule_with(Condition::Above, 0, 60);
        r.notify = true;
        let rules = vec![r];
        let mut state = AlertState::default();
        let mut notified = 0;
        // The condition holds on every poll. Without the engine, watch
        // mode would notify at poll rate; it must notify once.
        for now in 0..200 {
            let events = evaluate(&rules, &kv_snap(0.95), &mut state, now);
            watch_exit(&rules, &events, &mut |_m| {
                notified += 1;
            });
        }
        assert_eq!(notified, 1, "one fire, one notification");
    }

    #[test]
    fn default_rules_replace_the_hardcoded_watch_alerts_on_the_same_snapshot() {
        // The snapshot the old watch_alerts() inspected: KV cache above
        // 90%, a non-zero preemption counter, and a vLLM endpoint error.
        // The engine must produce one fired event per condition, with
        // the rule message templates filled.
        let snap = Snapshot {
            models: vec![ModelStats {
                endpoint: "http://h:8104/metrics".to_string(),
                model: "m1".to_string(),
                kv_cache_perc: 0.95,
                preemptions: Some(3.0),
                ..Default::default()
            }],
            errors: vec!["vLLM http://down:8107/metrics: refused".to_string()],
            ..Default::default()
        };
        let mut state = AlertState::default();
        let events = evaluate(&default_rules(), &snap, &mut state, 0);
        let fired: Vec<&AlertEvent> = events
            .iter()
            .filter(|e| e.transition == Transition::Fired)
            .collect();
        assert_eq!(fired.len(), 3, "one event per built-in: {events:?}");
        let kv = fired
            .iter()
            .find(|e| e.rule_id == "default-kv-cache-high")
            .expect("kv rule must fire");
        assert!(
            kv.message.contains("m1") && kv.message.contains("http://h:8104/metrics"),
            "kv message must fill: {}",
            kv.message
        );
        let pre = fired
            .iter()
            .find(|e| e.rule_id == "default-preemptions")
            .expect("preemption rule must fire");
        assert!(
            pre.message.contains('3'),
            "preemption message must carry the counter: {}",
            pre.message
        );
        let down = fired
            .iter()
            .find(|e| e.rule_id == "default-endpoint-down")
            .expect("endpoint rule must fire");
        assert!(
            down.message.contains("http://down:8107/metrics"),
            "endpoint message must carry the url: {}",
            down.message
        );
        // The same snapshot healthy: no events at all.
        let healthy = Snapshot {
            models: vec![ModelStats {
                endpoint: "http://h:8104/metrics".to_string(),
                model: "m1".to_string(),
                kv_cache_perc: 0.5,
                preemptions: Some(0.0),
                ..Default::default()
            }],
            ..Default::default()
        };
        let mut state = AlertState::default();
        assert!(
            evaluate(&default_rules(), &healthy, &mut state, 0).is_empty(),
            "healthy snapshot must be quiet"
        );
    }
}
