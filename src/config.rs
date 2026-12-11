//! Optional TOML config file (issue #27).
//!
//! `llmtop` reads `~/.config/llmtop/config.toml` at startup if it exists.
//! `XDG_CONFIG_HOME` is respected. Precedence: CLI flags override config
//! file values, the config file overrides the built-in defaults.

use std::path::{Path, PathBuf};

use serde::Deserialize;

pub const DEFAULT_DCGM: &str = "http://127.0.0.1:9400/metrics";
pub const DEFAULT_VLLM: &str = "http://127.0.0.1:8104/metrics,http://127.0.0.1:8107/metrics";
pub const DEFAULT_TRITON: &str = "http://127.0.0.1:8105/metrics,http://127.0.0.1:8106/metrics";
pub const DEFAULT_INTERVAL_MS: u64 = 500;

/// Keys the config file may set. Anything else produces a warning.
const KNOWN_KEYS: [&str; 5] = ["dcgm", "vllm", "triton", "nginx", "interval_ms"];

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
