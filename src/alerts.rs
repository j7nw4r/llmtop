//! Alert evaluation engine: a pure evaluation of alert rules against a
//! snapshot.
//!
//! `evaluate` is the only entry point. It takes the rules, a snapshot, the
//! mutable alert state, and a timestamp, and returns the events for that
//! poll. The function is pure: the same inputs produce the same outputs,
//! and all time comes from the caller's `now` parameter. It does no I/O
//! and reads no clock.
//!
//! Staged rollout (epic #33): rule config parsing, TUI surfacing, and the
//! watch-mode migration land in follow-up issues, so the rule types are
//! not wired into the binary yet. The shared [`History`] ring buffer is
//! already used by the TUI sparklines.

// The rule, state, and event types gain their production callers in the
// follow-up epic issues; allow them to sit unused for now.
#![allow(dead_code)]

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
#[derive(Debug, Clone)]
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
    pub message: Option<String>,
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

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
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
            eval_series(rule, &key, value, state, now, &mut events);
        }
    }
    events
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
        return template.clone();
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

/// Resolve a metric name to the series it maps to in the snapshot. Model
/// metrics key series as "endpoint|model"; GPU metrics key them as
/// "gpu<index>". An unknown metric name maps to no series.
fn series_for(snap: &Snapshot, metric: &str) -> Vec<(String, Option<f64>)> {
    let mut out = Vec::new();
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
        assert!(h.is_empty());
        for v in [1.0, 2.0, 3.0, 4.0, 5.0] {
            h.push(v);
        }
        assert_eq!(h.len(), 3);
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
}
