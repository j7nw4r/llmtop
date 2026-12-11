//! Optional TOML config file (issue #27).
//!
//! `llmtop` reads `~/.config/llmtop/config.toml` at startup if it exists.
//! `XDG_CONFIG_HOME` is respected. Precedence: CLI flags override config
//! file values, the config file overrides the built-in defaults.

use std::{
    path::{Path, PathBuf},
    time::Duration,
};

use serde::Deserialize;

use crate::alerts::{self, AlertRule, Condition, Severity};

pub const DEFAULT_DCGM: &str = "http://127.0.0.1:9400/metrics";
pub const DEFAULT_VLLM: &str = "http://127.0.0.1:8104/metrics,http://127.0.0.1:8107/metrics";
pub const DEFAULT_TRITON: &str = "http://127.0.0.1:8105/metrics,http://127.0.0.1:8106/metrics";
pub const DEFAULT_INTERVAL_MS: u64 = 500;

/// Keys the config file may set. Anything else produces a warning.
const KNOWN_KEYS: [&str; 6] = ["dcgm", "vllm", "triton", "nginx", "interval_ms", "alert"];

/// Settings after precedence resolution. Ready to use.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    pub dcgm: String,
    /// Comma-separated vLLM metrics URLs.
    pub vllm: String,
    /// Comma-separated Triton metrics URLs.
    pub triton: String,
    pub nginx: Option<String>,
    pub interval_ms: u64,
}

/// CLI flag values. `None` means the flag was not passed.
#[derive(Debug, Clone, Default)]
pub struct CliArgs {
    pub dcgm: Option<String>,
    pub vllm: Option<String>,
    pub triton: Option<String>,
    pub nginx: Option<String>,
    pub interval_ms: Option<u64>,
}

/// Parsed config file. Every key is optional.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct FileConfig {
    pub dcgm: Option<String>,
    pub vllm: Option<Vec<String>>,
    pub triton: Option<Vec<String>>,
    pub nginx: Option<String>,
    pub interval_ms: Option<u64>,
    #[serde(default)]
    pub alert: Vec<AlertToml>,
}

/// One `[[alert]]` table from the config file, before validation.
///
/// The condition can be set with the explicit `condition` key plus
/// `threshold`, or with the shorthand keys `above` and `below` (value
/// is the threshold) and `rising`, `changed`, `down` (must be `true`).
/// At most one condition source may be set per rule.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AlertToml {
    /// Metric name addressing a snapshot field; see
    /// `llmtop --print-metrics` for the list.
    pub metric: String,
    pub condition: Option<String>,
    pub threshold: Option<f64>,
    /// Shorthand for condition "above" with this threshold.
    pub above: Option<f64>,
    /// Shorthand for condition "below" with this threshold.
    pub below: Option<f64>,
    /// Shorthand for condition "rising"; must be true.
    pub rising: Option<bool>,
    /// Shorthand for condition "changed"; must be true.
    pub changed: Option<bool>,
    /// Shorthand for condition "down"; must be true.
    pub down: Option<bool>,
    /// Seconds the condition must hold before the rule fires.
    pub for_secs: Option<u64>,
    /// Seconds re-fires are suppressed after a fire.
    pub cooldown_secs: Option<u64>,
    pub severity: Option<String>,
    pub notify: Option<bool>,
    pub message: Option<String>,
    /// Glob (`*` and `?` wildcards) that scopes the rule to models whose
    /// name matches.
    pub models: Option<String>,
}

/// A loaded config file plus warnings (for example, unknown keys).
#[derive(Debug)]
pub struct LoadedConfig {
    pub file: FileConfig,
    pub warnings: Vec<String>,
}

/// Read and parse the config file at `path`. Unknown keys become warnings,
/// not errors. Parse and read failures return an error naming the file.
pub fn load(path: &Path) -> Result<LoadedConfig, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read config {}: {e}", path.display()))?;
    let table: toml::Table = text
        .parse()
        .map_err(|e| format!("cannot parse config {}: {e}", path.display()))?;
    let mut warnings = Vec::new();
    for key in table.keys() {
        if !KNOWN_KEYS.contains(&key.as_str()) {
            warnings.push(format!(
                "unknown key '{key}' in {} (ignored)",
                path.display()
            ));
        }
    }
    let file = FileConfig::deserialize(table)
        .map_err(|e| format!("cannot parse config {}: {e}", path.display()))?;
    Ok(LoadedConfig { file, warnings })
}

/// Path of the config file: `$XDG_CONFIG_HOME/llmtop/config.toml` or
/// `$HOME/.config/llmtop/config.toml`. `None` when no home directory is
/// known or the file does not exist.
pub fn config_path() -> Option<PathBuf> {
    let base = match std::env::var_os("XDG_CONFIG_HOME") {
        Some(v) if !v.is_empty() => PathBuf::from(v),
        _ => {
            let home = std::env::var_os("HOME")?;
            PathBuf::from(home).join(".config")
        }
    };
    let path = base.join("llmtop").join("config.toml");
    path.is_file().then_some(path)
}

/// Build the active alert rule list: the built-in default rules first
/// (unless `include_defaults` is false), then the `[[alert]]` rules from
/// the config file in order. An invalid rule fails with an error naming
/// the rule index and the bad key.
pub fn alert_rules(
    file: Option<&FileConfig>,
    include_defaults: bool,
) -> Result<Vec<AlertRule>, String> {
    let mut rules = if include_defaults {
        alerts::default_rules()
    } else {
        Vec::new()
    };
    if let Some(file) = file {
        for (i, a) in file.alert.iter().enumerate() {
            rules.push(parse_alert_rule(i, a)?);
        }
    }
    Ok(rules)
}

/// Validate one `[[alert]]` table and convert it into an engine rule.
/// Rule indices in errors are 0-based, matching the order of the
/// `[[alert]]` tables in the file.
fn parse_alert_rule(index: usize, a: &AlertToml) -> Result<AlertRule, String> {
    let err = |msg: String| format!("alert rule {index}: {msg}");

    if !alerts::is_known_metric(&a.metric) {
        return Err(err(format!(
            "unknown metric '{}' for key 'metric' (run 'llmtop --print-metrics' for the list)",
            a.metric
        )));
    }

    // Collect the condition sources: the explicit `condition` key or one
    // of the shorthand keys. At most one may be set.
    let mut sources: Vec<(&str, Condition, Option<f64>)> = Vec::new();
    if let Some(c) = &a.condition {
        let cond = match c.as_str() {
            "above" => Condition::Above,
            "below" => Condition::Below,
            "rising" => Condition::Rising,
            "changed" => Condition::Changed,
            "down" => Condition::Down,
            other => {
                return Err(err(format!(
                    "unknown condition '{other}' for key 'condition' (expected above, below, rising, changed, down)"
                )))
            }
        };
        sources.push(("condition", cond, a.threshold));
    }
    if let Some(v) = a.above {
        sources.push(("above", Condition::Above, Some(v)));
    }
    if let Some(v) = a.below {
        sources.push(("below", Condition::Below, Some(v)));
    }
    for (key, flag, cond) in [
        ("rising", a.rising, Condition::Rising),
        ("changed", a.changed, Condition::Changed),
        ("down", a.down, Condition::Down),
    ] {
        match flag {
            Some(true) => sources.push((key, cond, None)),
            Some(false) => return Err(err(format!("key '{key}' must be true"))),
            None => {}
        }
    }
    if sources.is_empty() {
        return Err(err(
            "missing condition (set 'condition' or one of above, below, rising, changed, down)"
                .to_string(),
        ));
    }
    if sources.len() > 1 {
        let keys: Vec<&str> = sources.iter().map(|(k, ..)| *k).collect();
        return Err(err(format!(
            "keys '{}' and '{}' set conflicting conditions; set only one",
            keys[0], keys[1]
        )));
    }
    let (cond_key, condition, threshold) = sources.remove(0);

    if matches!(condition, Condition::Above | Condition::Below) && threshold.is_none() {
        return Err(err(format!(
            "condition '{cond_key}' needs a threshold; set key 'threshold'"
        )));
    }

    let severity = match a.severity.as_deref() {
        None => Severity::Warn,
        Some("info") => Severity::Info,
        Some("warn") => Severity::Warn,
        Some("crit") => Severity::Crit,
        Some(other) => {
            return Err(err(format!(
                "unknown severity '{other}' for key 'severity' (expected info, warn, crit)"
            )))
        }
    };

    Ok(AlertRule {
        id: format!("config-{index}"),
        metric: a.metric.clone(),
        condition,
        threshold: threshold.unwrap_or(0.0),
        sustain: Duration::from_secs(a.for_secs.unwrap_or(0)),
        cooldown: Duration::from_secs(a.cooldown_secs.unwrap_or(0)),
        severity,
        message: a.message.clone(),
        notify: a.notify.unwrap_or(false),
        model_glob: a.models.clone(),
    })
}

/// Apply precedence: CLI flags override the config file, the config file
/// overrides the built-in defaults.
pub fn resolve(cli: &CliArgs, file: Option<&FileConfig>) -> Settings {
    // Join a config-file URL list into the comma-separated CLI form.
    let joined = |file_val: Option<&Vec<String>>| file_val.map(|v| v.join(","));
    Settings {
        dcgm: cli
            .dcgm
            .clone()
            .or_else(|| file.and_then(|f| f.dcgm.clone()))
            .unwrap_or_else(|| DEFAULT_DCGM.to_string()),
        vllm: cli
            .vllm
            .clone()
            .or_else(|| joined(file.and_then(|f| f.vllm.as_ref())))
            .unwrap_or_else(|| DEFAULT_VLLM.to_string()),
        triton: cli
            .triton
            .clone()
            .or_else(|| joined(file.and_then(|f| f.triton.as_ref())))
            .unwrap_or_else(|| DEFAULT_TRITON.to_string()),
        nginx: cli
            .nginx
            .clone()
            .or_else(|| file.and_then(|f| f.nginx.clone())),
        interval_ms: cli
            .interval_ms
            .or_else(|| file.and_then(|f| f.interval_ms))
            .unwrap_or(DEFAULT_INTERVAL_MS),
    }
}

#[cfg(test)]
mod issue30_tests {
    use super::super::alerts::{self, Condition, Severity};
    use super::super::config::{self, FileConfig};
    use serde::Deserialize;

    /// Parse a config file body and build the active rule list. Parse
    /// and validation failures both come back as Err.
    fn rules(toml: &str, include_defaults: bool) -> Result<Vec<alerts::AlertRule>, String> {
        let table: toml::Table = toml.parse().map_err(|e: toml::de::Error| e.to_string())?;
        let file: FileConfig = FileConfig::deserialize(table).map_err(|e| e.to_string())?;
        config::alert_rules(Some(&file), include_defaults)
    }

    #[test]
    fn full_rule_parses_into_an_engine_rule() {
        let toml_str = r#"
[[alert]]
metric = "kv_cache_perc"
condition = "above"
threshold = 0.9
for_secs = 30
cooldown_secs = 120
severity = "crit"
notify = true
message = "KV cache nearly full on {model}"
models = "llama*"
"#;
        let list = rules(toml_str, false).expect("valid rule must parse");
        assert_eq!(list.len(), 1);
        let r = &list[0];
        assert_eq!(r.id, "config-0");
        assert_eq!(r.metric, "kv_cache_perc");
        assert_eq!(r.condition, Condition::Above);
        assert_eq!(r.threshold, 0.9);
        assert_eq!(r.sustain, std::time::Duration::from_secs(30));
        assert_eq!(r.cooldown, std::time::Duration::from_secs(120));
        assert_eq!(r.severity, Severity::Crit);
        assert!(r.notify);
        assert_eq!(
            r.message.as_deref(),
            Some("KV cache nearly full on {model}")
        );
        assert_eq!(r.model_glob.as_deref(), Some("llama*"));
    }

    #[test]
    fn shorthand_forms_parse_to_the_same_conditions() {
        let cases = [
            ("above = 0.25", Condition::Above),
            ("below = 0.25", Condition::Below),
            ("rising = true", Condition::Rising),
            ("changed = true", Condition::Changed),
            ("down = true", Condition::Down),
        ];
        for (shorthand, expected) in cases {
            let toml_str = format!("[[alert]]\nmetric = \"gen_tps\"\n{shorthand}\n");
            let table: toml::Table = toml_str.parse().unwrap();
            let file: FileConfig = FileConfig::deserialize(table).unwrap();
            let list = config::alert_rules(Some(&file), false).expect("shorthand must parse");
            assert_eq!(list[0].condition, expected, "for {shorthand}");
        }
        // The issue example parses with the shorthand threshold.
        let list = rules(
            r#"
[[alert]]
metric = "kv_cache_perc"
above = 0.9
for_secs = 30
severity = "warn"
notify = true
message = "KV cache nearly full on {model}"
"#,
            false,
        )
        .expect("issue example must parse");
        assert_eq!(list[0].condition, Condition::Above);
        assert_eq!(list[0].threshold, 0.9);
        assert_eq!(list[0].sustain, std::time::Duration::from_secs(30));
    }

    #[test]
    fn defaults_are_preserved_when_the_file_has_no_rules() {
        // No config file at all: the built-in defaults remain.
        let list = config::alert_rules(None, true).expect("defaults must build");
        assert_eq!(list, alerts::default_rules());
        // A file without [[alert]] tables: same.
        let list = rules("interval_ms = 200\n", true).expect("defaults must build");
        assert_eq!(list, alerts::default_rules());
        assert_eq!(list.len(), 3);
    }

    #[test]
    fn no_default_alerts_drops_the_builtins_and_keeps_file_rules() {
        let list = rules(
            r#"
[[alert]]
metric = "queue_p99"
condition = "above"
threshold = 5.0
"#,
            false,
        )
        .expect("valid rule must parse");
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].id, "config-0");
    }

    #[test]
    fn file_rules_append_after_the_defaults() {
        let list = rules(
            r#"
[[alert]]
metric = "queue_p99"
condition = "above"
threshold = 5.0

[[alert]]
metric = "temp_c"
above = 85.0
"#,
            true,
        )
        .expect("valid rules must parse");
        assert_eq!(list.len(), 5);
        assert_eq!(list[..3], alerts::default_rules()[..]);
        assert_eq!(list[3].id, "config-0");
        assert_eq!(list[4].id, "config-1");
        assert_eq!(list[4].condition, Condition::Above);
        assert_eq!(list[4].threshold, 85.0);
    }

    #[test]
    fn unknown_metric_error_names_the_rule_index_and_key() {
        let toml_str = r#"
[[alert]]
metric = "kv_cache_perc"
above = 0.9

[[alert]]
metric = "kv_cache_percent"
above = 0.9
"#;
        let err = rules(toml_str, false).expect_err("unknown metric must fail");
        assert!(
            err.contains("alert rule 1"),
            "error must name the index: {err}"
        );
        assert!(err.contains("metric"), "error must name the key: {err}");
        assert!(
            err.contains("kv_cache_percent"),
            "error must name the value: {err}"
        );
    }

    #[test]
    fn unknown_condition_error_names_the_rule_index_and_key() {
        let toml_str = r#"
[[alert]]
metric = "kv_cache_perc"
condition = "faster"
threshold = 0.9
"#;
        let err = rules(toml_str, false).expect_err("unknown condition must fail");
        assert!(
            err.contains("alert rule 0"),
            "error must name the index: {err}"
        );
        assert!(err.contains("condition"), "error must name the key: {err}");
        assert!(err.contains("faster"), "error must name the value: {err}");
    }

    #[test]
    fn missing_threshold_for_a_threshold_condition_is_an_error() {
        let toml_str = r#"
[[alert]]
metric = "kv_cache_perc"
condition = "above"
"#;
        let err = rules(toml_str, false).expect_err("missing threshold must fail");
        assert!(
            err.contains("alert rule 0"),
            "error must name the index: {err}"
        );
        assert!(
            err.contains("threshold"),
            "error must name the missing key: {err}"
        );
        // Same for below, and the shorthand forms never miss a threshold.
        let err = rules(
            "[[alert]]\nmetric = \"kv_cache_perc\"\ncondition = \"below\"\n",
            false,
        )
        .expect_err("missing threshold must fail");
        assert!(err.contains("threshold"));
    }

    #[test]
    fn unknown_severity_is_an_error() {
        let err = rules(
            "[[alert]]\nmetric = \"kv_cache_perc\"\nabove = 0.9\nseverity = \"loud\"\n",
            false,
        )
        .expect_err("unknown severity must fail");
        assert!(err.contains("alert rule 0"));
        assert!(err.contains("severity"));
    }

    #[test]
    fn missing_or_conflicting_conditions_are_errors() {
        let err = rules("[[alert]]\nmetric = \"kv_cache_perc\"\n", false)
            .expect_err("no condition must fail");
        assert!(err.contains("condition"));
        let err = rules(
            "[[alert]]\nmetric = \"kv_cache_perc\"\ncondition = \"above\"\nthreshold = 0.5\nbelow = 0.2\n",
            false,
        )
        .expect_err("conflicting conditions must fail");
        assert!(err.contains("conflicting"));
        let err = rules(
            "[[alert]]\nmetric = \"kv_cache_perc\"\nrising = false\n",
            false,
        )
        .expect_err("rising = false must fail");
        assert!(err.contains("rising"));
    }

    #[test]
    fn unknown_key_inside_an_alert_table_is_an_error() {
        let err = rules(
            "[[alert]]\nmetric = \"kv_cache_perc\"\nabove = 0.9\nthreshhold = 0.5\n",
            false,
        )
        .expect_err("unknown key in an alert table must fail");
        assert!(err.contains("threshhold"), "error must name the key: {err}");
    }

    #[test]
    fn alert_key_is_known_at_the_top_level() {
        let dir = std::env::temp_dir().join("llmtop-issue30-alert-key");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        std::fs::write(
            &path,
            r#"
[[alert]]
metric = "kv_cache_perc"
above = 0.9
"#,
        )
        .unwrap();
        let loaded = config::load(&path).expect("alert key must not fail");
        assert!(loaded.warnings.is_empty(), "alert must be a known key");
        assert_eq!(loaded.file.alert.len(), 1);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }
}

#[cfg(test)]
mod issue27_tests {
    use super::super::config::{self, CliArgs, FileConfig};

    fn empty_cli() -> CliArgs {
        CliArgs {
            dcgm: None,
            vllm: None,
            triton: None,
            nginx: None,
            interval_ms: None,
        }
    }

    #[test]
    fn defaults_apply_when_no_file_exists() {
        let s = config::resolve(&empty_cli(), None);
        assert_eq!(s.dcgm, config::DEFAULT_DCGM);
        assert_eq!(s.vllm, config::DEFAULT_VLLM);
        assert_eq!(s.triton, config::DEFAULT_TRITON);
        assert_eq!(s.interval_ms, config::DEFAULT_INTERVAL_MS);
        assert_eq!(s.nginx, None);
    }

    #[test]
    fn file_overrides_defaults() {
        let dir = std::env::temp_dir().join("llmtop-issue27-file-overrides");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        std::fs::write(
            &path,
            r#"
dcgm = "http://gpu1:9400/metrics"
vllm = ["http://gpu1:8104/metrics", "http://gpu2:8107/metrics"]
triton = ["http://gpu1:8105/metrics"]
nginx = "/var/log/nginx/access.log"
interval_ms = 200
"#,
        )
        .unwrap();
        let loaded = config::load(&path).expect("valid config must load");
        assert!(loaded.warnings.is_empty());
        let s = config::resolve(&empty_cli(), Some(&loaded.file));
        assert_eq!(s.dcgm, "http://gpu1:9400/metrics");
        assert_eq!(s.vllm, "http://gpu1:8104/metrics,http://gpu2:8107/metrics");
        assert_eq!(s.triton, "http://gpu1:8105/metrics");
        assert_eq!(s.nginx.as_deref(), Some("/var/log/nginx/access.log"));
        assert_eq!(s.interval_ms, 200);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn cli_overrides_file() {
        let file = FileConfig {
            dcgm: Some("http://file:9400/metrics".into()),
            vllm: Some(vec!["http://file:8104/metrics".into()]),
            triton: None,
            nginx: Some("/file/access.log".into()),
            interval_ms: Some(200),
            alert: Vec::new(),
        };
        let cli = CliArgs {
            dcgm: Some("http://cli:9400/metrics".into()),
            vllm: Some("http://cli:8104/metrics".into()),
            triton: None,
            nginx: None,
            interval_ms: Some(50),
        };
        let s = config::resolve(&cli, Some(&file));
        assert_eq!(s.dcgm, "http://cli:9400/metrics");
        assert_eq!(s.vllm, "http://cli:8104/metrics");
        assert_eq!(s.triton, config::DEFAULT_TRITON);
        assert_eq!(s.nginx.as_deref(), Some("/file/access.log"));
        assert_eq!(s.interval_ms, 50);
    }

    #[test]
    fn malformed_file_errors_with_path_and_parse_failure() {
        let dir = std::env::temp_dir().join("llmtop-issue27-malformed");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        std::fs::write(&path, "dcgm = \n[[[ not valid toml").unwrap();
        let err = config::load(&path).expect_err("malformed toml must fail");
        assert!(
            err.contains(&path.display().to_string()),
            "error must name the file: {err}"
        );
        assert!(
            err.to_lowercase().contains("parse"),
            "error must say parse: {err}"
        );
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn wrong_type_in_file_errors() {
        let dir = std::env::temp_dir().join("llmtop-issue27-wrongtype");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        std::fs::write(&path, "interval_ms = \"fast\"\n").unwrap();
        let err = config::load(&path).expect_err("wrong type must fail");
        assert!(err.contains(&path.display().to_string()));
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn unknown_keys_warn_but_known_keys_still_load() {
        let dir = std::env::temp_dir().join("llmtop-issue27-unknown");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.toml");
        std::fs::write(
            &path,
            "dcgm = \"http://gpu1:9400/metrics\"\nnosuchkey = 42\n",
        )
        .unwrap();
        let loaded = config::load(&path).expect("unknown keys must warn, not fail");
        assert_eq!(loaded.warnings.len(), 1);
        assert!(loaded.warnings[0].contains("nosuchkey"));
        assert_eq!(
            loaded.file.dcgm.as_deref(),
            Some("http://gpu1:9400/metrics")
        );
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }
}
