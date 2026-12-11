//! Metric sources: DCGM exporter (GPUs) and vLLM Prometheus endpoints (models).

use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

#[derive(Debug, Clone, Default)]
pub struct GpuStats {
    pub index: usize,
    pub model_name: String,
    pub util_pct: f64,
    pub mem_copy_pct: f64,
    pub fb_used_mib: f64,
    pub fb_free_mib: f64,
    pub fb_total_mib: f64,
    pub temp_c: f64,
    pub power_w: f64,
}

#[derive(Debug, Clone, Default)]
pub struct ModelStats {
    pub endpoint: String,
    pub model: String,
    pub running: f64,
    pub waiting: f64,
    pub kv_cache_perc: f64, // 0.0..=1.0
    pub tokens_per_sec: Option<f64>,
    /// Prefix-cache hit rate 0.0..=1.0; None when the metrics are absent.
    pub prefix_hit_rate: Option<f64>,
}

#[derive(Debug, Clone, Default)]
pub struct Snapshot {
    pub gpus: Vec<GpuStats>,
    pub models: Vec<ModelStats>,
    pub errors: Vec<String>,
}

/// Minimal Prometheus text-format parser: returns (name, labels, value).
pub fn parse_prom(text: &str) -> Vec<(String, HashMap<String, String>, f64)> {
    let mut out = Vec::new();
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (head, value) = match line.rsplit_once(' ') {
            Some(pair) => pair,
            None => continue,
        };
        let value: f64 = match value.parse() {
            Ok(v) => v,
            Err(_) => continue,
        };
        let (name, labels) = match head.find('{') {
            Some(i) => {
                let name = &head[..i];
                let label_str = head[i + 1..head.len() - 1].trim();
                let mut map = HashMap::new();
                for part in split_labels(label_str) {
                    if let Some((k, v)) = part.split_once('=') {
                        map.insert(k.trim().to_string(), v.trim().trim_matches('"').to_string());
                    }
                }
                (name, map)
            }
            None => (head.trim(), HashMap::new()),
        };
        out.push((name.to_string(), labels, value));
    }
    out
}

/// Split "a=\"1\",b=\"2\"" respecting quotes (values may contain commas).
fn split_labels(s: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    for c in s.chars() {
        match c {
            '"' => {
                in_quotes = !in_quotes;
                cur.push(c);
            }
            ',' if !in_quotes => {
                parts.push(std::mem::take(&mut cur));
            }
            _ => cur.push(c),
        }
    }
    if !cur.trim().is_empty() {
        parts.push(cur);
    }
    parts
}

pub fn fetch_dcgm(url: &str, client: &reqwest::blocking::Client) -> Result<Vec<GpuStats>, String> {
    let text: String = client
        .get(url)
        .timeout(Duration::from_secs(3))
        .send()
        .map_err(|e| format!("DCGM {url}: {e}"))?
        .text()
        .map_err(|e| format!("DCGM {url}: {e}"))?;
    let rows = parse_prom(&text);

    // Group indices by the gpu label.
    let mut gpus: HashMap<usize, GpuStats> = HashMap::new();
    for (name, labels, v) in &rows {
        let short = name.strip_prefix("DCGM_FI_DEV_").unwrap_or(name);
        let idx: usize = match labels.get("gpu").and_then(|s| s.parse().ok()) {
            Some(i) => i,
            None => continue,
        };
        let entry = gpus.entry(idx).or_insert_with(|| GpuStats {
            index: idx,
            ..Default::default()
        });
        match short {
            "GPU_UTIL" => entry.util_pct = *v,
            "MEM_COPY_UTIL" => entry.mem_copy_pct = *v,
            "FB_USED" => entry.fb_used_mib = *v,
            "FB_FREE" => entry.fb_free_mib = *v,
            "GPU_TEMP" => entry.temp_c = *v,
            "POWER_USAGE" => entry.power_w = *v,
            _ => {}
        }
    }
    // Shorten the GPU model name for display.
    for g in gpus.values_mut() {
        g.fb_total_mib = g.fb_used_mib + g.fb_free_mib;
        if let Some(m) = rows.iter().find_map(|(n, l, _)| {
            (n == "DCGM_FI_DEV_GPU_UTIL"
                && l.get("gpu").and_then(|s| s.parse::<usize>().ok()) == Some(g.index))
            .then_some(l.get("modelName").cloned().unwrap_or_default())
        }) {
            g.model_name = m.replace("NVIDIA ", "");
        }
    }
    let mut out: Vec<_> = gpus.into_values().collect();
    out.sort_by_key(|g| g.index);
    Ok(out)
}

pub fn fetch_vllm(
    url: &str,
    client: &reqwest::blocking::Client,
) -> Result<(Vec<ModelStats>, HashMap<String, f64>), String> {
    let text: String = client
        .get(url)
        .timeout(Duration::from_secs(3))
        .send()
        .map_err(|e| format!("vLLM {url}: {e}"))?
        .text()
        .map_err(|e| format!("vLLM {url}: {e}"))?;
    let rows = parse_prom(&text);

    // Model names from the num_requests_running metric.
    let mut models: Vec<ModelStats> = rows
        .iter()
        .filter(|(n, _, _)| n == "vllm:num_requests_running")
        .map(|(_, l, _)| ModelStats {
            endpoint: url.to_string(),
            model: l.get("model_name").cloned().unwrap_or_else(|| "?".into()),
            ..Default::default()
        })
        .collect();

    for m in &mut models {
        let q = |name: &str| -> Option<f64> {
            rows.iter()
                .find(|(n, l, _)| {
                    n == name && l.get("model_name").map(|s| s.as_str()) == Some(m.model.as_str())
                })
                .map(|(_, _, v)| *v)
        };
        m.running = q("vllm:num_requests_running").unwrap_or(0.0);
        m.waiting = q("vllm:num_requests_waiting").unwrap_or(0.0);
        m.kv_cache_perc = q("vllm:gpu_cache_usage_perc").unwrap_or(0.0);
        m.prefix_hit_rate = prefix_cache_hit_rate(&m.model, &rows);
    }

    let gen_totals: HashMap<String, f64> = rows
        .iter()
        .filter(|(n, _, _)| n == "vllm:generation_tokens_total")
        .filter_map(|(_, l, v)| Some((l.get("model_name")?.clone(), *v)))
        .collect();

    Ok((models, gen_totals))
}

/// Prefix-cache hit rate from cumulative counters: hits / queries.
/// Prefers `vllm:prefix_cache_hits` / `vllm:prefix_cache_queries`, falls back
/// to `vllm:prompt_tokens_cached` / `vllm:prompt_tokens`. Rows match when the
/// `model_name` label equals the model or when the label is absent (the
/// counters are sometimes exported server-wide). Returns None when the
/// counter pair is missing or queries is zero.
pub fn prefix_cache_hit_rate(
    model: &str,
    rows: &[(String, HashMap<String, String>, f64)],
) -> Option<f64> {
    let sum = |name: &str| -> Option<f64> {
        rows.iter()
            .filter(|(n, l, _)| {
                n == name
                    && match l.get("model_name") {
                        Some(m) => m == model,
                        None => true,
                    }
            })
            .map(|(_, _, v)| *v)
            .reduce(|a, b| a + b)
    };
    let (hits, queries) = match (
        sum("vllm:prefix_cache_hits"),
        sum("vllm:prefix_cache_queries"),
    ) {
        (Some(h), Some(q)) => (h, q),
        _ => (
            sum("vllm:prompt_tokens_cached")?,
            sum("vllm:prompt_tokens")?,
        ),
    };
    if queries > 0.0 {
        Some(hits / queries)
    } else {
        None
    }
}

/// Polls all endpoints and diffs generation-token counters into tok/s.
pub fn poll_once(
    client: &reqwest::blocking::Client,
    dcgm_url: &str,
    vllm_urls: &[String],
    tok_state: &mut HashMap<String, (f64, Instant)>,
) -> Snapshot {
    let mut snap = Snapshot::default();

    match fetch_dcgm(dcgm_url, client) {
        Ok(g) => snap.gpus = g,
        Err(e) => snap.errors.push(e),
    }

    for url in vllm_urls {
        match fetch_vllm(url, client) {
            Ok((mut models, gen_totals)) => {
                let now = Instant::now();
                for m in &mut models {
                    let key = format!("{}|{}", url, m.model);
                    if let Some(total) = gen_totals.get(&m.model) {
                        let tps = match tok_state.get(&key) {
                            Some((prev, t)) => {
                                let dt = now.duration_since(*t).as_secs_f64();
                                if dt > 0.0 {
                                    Some((*total - prev).max(0.0) / dt)
                                } else {
                                    None
                                }
                            }
                            None => None,
                        };
                        tok_state.insert(key.clone(), (*total, now));
                        m.tokens_per_sec = tps;
                    }
                }
                snap.models.append(&mut models);
            }
            Err(e) => snap.errors.push(e),
        }
    }
    snap
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prom_rows(text: &str) -> Vec<(String, HashMap<String, String>, f64)> {
        parse_prom(text)
    }

    #[test]
    fn prefix_cache_hit_rate_from_prefix_cache_counters() {
        let rows = prom_rows(
            "\
vllm:prefix_cache_queries{model_name=\"m1\"} 120
vllm:prefix_cache_hits{model_name=\"m1\"} 30
",
        );
        let rate = prefix_cache_hit_rate("m1", &rows);
        assert!((rate.unwrap() - 0.25).abs() < 1e-9);
    }

    #[test]
    fn prefix_cache_hit_rate_falls_back_to_prompt_tokens() {
        let rows = prom_rows(
            "\
vllm:prompt_tokens{model_name=\"m1\"} 200
vllm:prompt_tokens_cached{model_name=\"m1\"} 50
",
        );
        let rate = prefix_cache_hit_rate("m1", &rows);
        assert!((rate.unwrap() - 0.25).abs() < 1e-9);
    }

    #[test]
    fn prefix_cache_hit_rate_prefers_prefix_cache_counters() {
        let rows = prom_rows(
            "\
vllm:prompt_tokens{model_name=\"m1\"} 200
vllm:prompt_tokens_cached{model_name=\"m1\"} 100
vllm:prefix_cache_queries{model_name=\"m1\"} 10
vllm:prefix_cache_hits{model_name=\"m1\"} 5
",
        );
        let rate = prefix_cache_hit_rate("m1", &rows).unwrap();
        assert!((rate - 0.5).abs() < 1e-9);
    }

    #[test]
    fn prefix_cache_hit_rate_none_when_no_queries() {
        let rows = prom_rows("vllm:prefix_cache_hits{model_name=\"m1\"} 3\n");
        assert!(prefix_cache_hit_rate("m1", &rows).is_none());
    }

    #[test]
    fn prefix_cache_hit_rate_none_when_metrics_missing() {
        let rows = prom_rows("vllm:num_requests_running{model_name=\"m1\"} 1\n");
        assert!(prefix_cache_hit_rate("m1", &rows).is_none());
    }

    #[test]
    fn prefix_cache_hit_rate_accepts_server_level_counters_without_model_label() {
        let rows = prom_rows(
            "\
vllm:prefix_cache_queries 80
vllm:prefix_cache_hits 20
",
        );
        let rate = prefix_cache_hit_rate("m1", &rows).unwrap();
        assert!((rate - 0.25).abs() < 1e-9);
    }
}
