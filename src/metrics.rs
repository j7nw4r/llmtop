//! Metric sources: DCGM exporter (GPUs), vLLM Prometheus endpoints (LLM
//! models), and Triton Inference Server metrics endpoints (embeddings).

use std::{
    collections::{HashMap, VecDeque},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use crate::nginx;

#[derive(Debug, Clone, Default)]
pub struct GpuStats {
    pub index: usize,
    /// GPU hardware name from the DCGM `modelName` label (e.g. "RTX PRO ...").
    pub model_name: String,
    /// The LLM model this GPU serves, joined from the llm-switch GPU
    /// placement config and the vLLM engine rows; None when no running model
    /// claims this GPU.
    pub model: Option<String>,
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
    /// Cumulative preemption counter (`vllm:num_preemptions_total`, falling
    /// back to `vllm:num_preemptions`); None when the server exports no
    /// preemption metric.
    pub preemptions: Option<f64>,
    /// Prompt (prefill) token rate, tokens/s; None until two counter
    /// samples differ or the counter is absent.
    pub prompt_tps: Option<f64>,
    /// Generation (decode) token rate, tokens/s; None until two counter
    /// samples differ or the counter is absent.
    pub gen_tps: Option<f64>,
    /// Prefix-cache hit rate 0.0..=1.0; None when the metrics are absent.
    pub prefix_hit_rate: Option<f64>,
    /// Rolling-window p50/p99 request queue time in seconds; None until two
    /// histogram snapshots differ.
    pub queue_p50: Option<f64>,
    pub queue_p99: Option<f64>,
    /// Rolling-window p50/p99 end-to-end request latency in seconds.
    pub lat_p50: Option<f64>,
    pub lat_p99: Option<f64>,
    /// Rolling-window p50/p99 inter-token latency in seconds (decode-step
    /// latency); None until two histogram snapshots differ or the histogram
    /// is absent.
    pub itl_p50: Option<f64>,
    pub itl_p99: Option<f64>,
    /// Rolling-window p50/p99 time per output token in seconds; None until
    /// two histogram snapshots differ or the histogram is absent.
    pub tpot_p50: Option<f64>,
    pub tpot_p99: Option<f64>,
    /// Speculative decoding acceptance rate 0.0..=1.0; None when the
    /// spec-decode counters are absent (speculative decoding disabled) or
    /// no drafts were made.
    pub spec_accept_rate: Option<f64>,
}

#[derive(Debug, Clone, Default)]
pub struct Snapshot {
    pub gpus: Vec<GpuStats>,
    pub models: Vec<ModelStats>,
    pub errors: Vec<String>,
    /// The model llm-switch last served, read from
    /// `~/.config/llm-switch/last`; None when the file is missing or empty.
    pub served_model: Option<String>,
    /// Per-client activity inferred from the nginx access log (the `c`
    /// view); empty when no log source is configured.
    pub clients: Vec<nginx::ClientStats>,
}

/// Path of llm-switch's "last served model" state file, or None when the
/// HOME environment variable is unset.
pub fn last_model_path() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|home| last_model_path_under(Path::new(&home)))
}

/// Join the llm-switch state file name onto a home directory.
fn last_model_path_under(home: &Path) -> PathBuf {
    home.join(".config").join("llm-switch").join("last")
}

/// Directory that holds llm-switch's per-profile GPU placement files
/// (`<profile>-gpu`), or None when the HOME environment variable is unset.
pub fn gpu_placement_dir() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|home| Path::new(&home).join(".config").join("llm-switch"))
}

/// Parse an llm-switch GPU placement spec: a single GPU index ("0", "1"),
/// "both" (one replica per GPU on 0 and 1), or "tp2" (one tensor-parallel
/// replica across GPUs 0 and 1). Returns None for anything else.
pub fn parse_gpu_placement(spec: &str) -> Option<Vec<usize>> {
    match spec.trim() {
        "both" | "tp2" => Some(vec![0, 1]),
        s => s.parse::<usize>().ok().map(|i| vec![i]),
    }
}

/// Read every `<profile>-gpu` placement file in `dir`. Keys are the profile
/// names (file stem without the `-gpu` suffix); files that are missing,
/// unreadable, or hold an unknown spec are skipped. An empty map when `dir`
/// is absent.
pub fn read_gpu_placements(dir: &Path) -> HashMap<String, Vec<usize>> {
    let mut out = HashMap::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let Some(name) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        let Some(profile) = name.strip_suffix("-gpu") else {
            continue;
        };
        if let Ok(spec) = std::fs::read_to_string(entry.path()) {
            if let Some(gpus) = parse_gpu_placement(&spec) {
                out.insert(profile.to_string(), gpus);
            }
        }
    }
    out
}

/// Annotate each GPU with the LLM model it serves. A model claims a profile
/// when the profile name appears in the model name (case-insensitive); the
/// longest matching profile name wins. Every GPU in the winning placement is
/// annotated. GPUs outside the DCGM rows are ignored, and the first model
/// claiming a GPU wins.
pub fn attach_served_models(
    gpus: &mut [GpuStats],
    models: &[ModelStats],
    placements: &HashMap<String, Vec<usize>>,
) {
    for m in models {
        let lower = m.model.to_lowercase();
        let Some(profile) = placements
            .keys()
            .filter(|p| !p.is_empty() && lower.contains(&p.to_lowercase()))
            .max_by_key(|p| p.len())
        else {
            continue;
        };
        for &idx in &placements[profile] {
            if let Some(gpu) = gpus.get_mut(idx) {
                if gpu.model.is_none() {
                    gpu.model = Some(m.model.clone());
                }
            }
        }
    }
}

/// Read llm-switch's GPU placement config and annotate the snapshot's GPUs
/// with the models they serve. No-op when the config directory is absent.
pub fn attach_served_models_from_config(snap: &mut Snapshot) {
    let Some(dir) = gpu_placement_dir() else {
        return;
    };
    let placements = read_gpu_placements(&dir);
    attach_served_models(&mut snap.gpus, &snap.models, &placements);
}

/// Read llm-switch's last-served-model state file. Returns the trimmed
/// profile name (e.g. `qwen`), or None when the file is missing, unreadable,
/// or empty.
pub fn read_last_model(path: &Path) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Sum of the measured prompt and generation token rates across all
/// models, in tokens/s.
pub fn total_token_rate(models: &[ModelStats]) -> f64 {
    models
        .iter()
        .map(|m| m.prompt_tps.unwrap_or(0.0) + m.gen_tps.unwrap_or(0.0))
        .sum()
}

/// Current wall time in unix seconds.
fn epoch_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Read the nginx access log (when a path is configured), aggregate
/// per-client activity over the recent window, and correlate each client's
/// request share with the measured total token rate. Fills the snapshot's
/// client rows for the `c` view.
pub fn attach_clients(
    snap: &mut Snapshot,
    nginx_path: Option<&Path>,
    state: &mut nginx::NginxState,
) {
    attach_clients_at(snap, nginx_path, state, epoch_now());
}

/// `attach_clients` with an explicit clock, for tests.
fn attach_clients_at(
    snap: &mut Snapshot,
    nginx_path: Option<&Path>,
    state: &mut nginx::NginxState,
    now: i64,
) {
    let mut clients = nginx::poll_clients(nginx_path, state, now, nginx::CLIENT_WINDOW);
    nginx::attach_token_estimates(&mut clients, total_token_rate(&snap.models));
    snap.clients = clients;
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

/// The kind of endpoint a URL belongs to. Each kind carries its own error
/// label so error strings keep their existing "DCGM <url>: ..." shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Dcgm,
    Vllm,
    Triton,
}

impl Kind {
    fn label(self) -> &'static str {
        match self {
            Kind::Dcgm => "DCGM",
            Kind::Vllm => "vLLM",
            Kind::Triton => "Triton",
        }
    }
}

/// "host[:port]" of an endpoint URL: the part between the scheme and the
/// first path slash. URLs without a scheme keep their authority as-is.
pub fn host_of(url: &str) -> String {
    let rest = match url.split_once("://") {
        Some((_, rest)) => rest,
        None => url,
    };
    rest.split('/').next().unwrap_or("").to_string()
}

/// Fetch one endpoint's body. Errors carry the endpoint kind and URL.
fn fetch_text(kind: Kind, url: &str, client: &reqwest::blocking::Client) -> Result<String, String> {
    let label = kind.label();
    client
        .get(url)
        .timeout(Duration::from_secs(3))
        .send()
        .map_err(|e| format!("{label} {url}: {e}"))?
        .text()
        .map_err(|e| format!("{label} {url}: {e}"))
}

/// Fetch every endpoint concurrently, one thread per URL, and return the
/// bodies in endpoint order (DCGM first, then vLLM, then Triton) so the
/// merged snapshot keeps a deterministic row and error order.
fn fetch_all(
    client: &reqwest::blocking::Client,
    dcgm_url: &str,
    vllm_urls: &[String],
    triton_urls: &[String],
) -> Vec<(Kind, String, Result<String, String>)> {
    let mut urls: Vec<(Kind, String)> = Vec::with_capacity(1 + vllm_urls.len() + triton_urls.len());
    urls.push((Kind::Dcgm, dcgm_url.to_string()));
    urls.extend(vllm_urls.iter().map(|u| (Kind::Vllm, u.clone())));
    urls.extend(triton_urls.iter().map(|u| (Kind::Triton, u.clone())));
    std::thread::scope(|s| {
        let handles: Vec<_> = urls
            .into_iter()
            .map(|(kind, url)| {
                // Cloning a blocking client is a cheap Arc bump; each thread
                // gets its own handle.
                let client = client.clone();
                s.spawn(move || (kind, url.clone(), fetch_text(kind, &url, &client)))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("fetch thread panicked"))
            .collect()
    })
}

/// Parse a DCGM exporter exposition into one row per GPU.
pub fn dcgm_stats(text: &str) -> Vec<GpuStats> {
    let rows = parse_prom(text);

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
    out
}

/// Parse a vLLM Prometheus exposition and diff the rolling histogram
/// windows into per-model percentiles.
pub fn vllm_stats(
    url: &str,
    text: &str,
    hist_state: &mut HistWindow,
) -> (Vec<ModelStats>, TokenTotals) {
    let rows = parse_prom(text);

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
        m.preemptions = preemption_count(&rows, &m.model);
        m.prefix_hit_rate = prefix_cache_hit_rate(&m.model, &rows);
        let key = format!("{}|{}", url, m.model);
        (m.queue_p50, m.queue_p99) = rolling_percentiles(
            hist_state,
            &key,
            "vllm:request_queue_time_seconds",
            &m.model,
            &rows,
        );
        (m.lat_p50, m.lat_p99) = rolling_percentiles(
            hist_state,
            &key,
            "vllm:e2e_request_latency_seconds",
            &m.model,
            &rows,
        );
        (m.itl_p50, m.itl_p99) = rolling_percentiles(
            hist_state,
            &format!("{key}|itl"),
            "vllm:inter_token_latency_seconds",
            &m.model,
            &rows,
        );
        (m.tpot_p50, m.tpot_p99) = rolling_percentiles(
            hist_state,
            &format!("{key}|tpot"),
            "vllm:request_time_per_output_token_seconds",
            &m.model,
            &rows,
        );
        m.spec_accept_rate = spec_decode_acceptance_rate(&m.model, &rows);
    }

    let gen_totals = counter_totals(&rows, "vllm:generation_tokens");
    let prompt_totals = counter_totals(&rows, "vllm:prompt_tokens");

    (
        models,
        TokenTotals {
            generation: gen_totals,
            prompt: prompt_totals,
        },
    )
}

/// Cumulative prompt and generation token counters, keyed by `model_name`.
#[derive(Debug, Default)]
pub struct TokenTotals {
    pub prompt: HashMap<String, f64>,
    pub generation: HashMap<String, f64>,
}

/// Rolling counter state for Triton models: key "endpoint|model" maps to
/// the previous sample (time, exec, success, queue_us, request_us).
pub type TritonState = HashMap<String, (Instant, f64, f64, f64, f64)>;

/// Parse a Triton metrics exposition and diff cumulative counters against
/// the previous sample. Per model:
///
/// - the `nv_inference_pending_request_count` gauge feeds `running`;
/// - the `nv_inference_exec_count` rate feeds `gen_tps` (the inference
///   rate, req/s);
/// - the mean queue time and the mean request time feed
///   `queue_p50/p99` and `lat_p50/p99`, in seconds. Triton exports the
///   duration metrics as cumulative counters, not histograms, so the mean
///   (duration delta over the request success delta) fills both percentile
///   slots. Both stay None until two samples exist and the success counter
///   has moved.
fn triton_stats(url: &str, text: &str, state: &mut TritonState, now: Instant) -> Vec<ModelStats> {
    let rows = parse_prom(text);
    // One row per model, in first-seen scrape order.
    let mut names: Vec<String> = Vec::new();
    for (n, l, _) in &rows {
        if n != "nv_inference_exec_count" && n != "nv_inference_pending_request_count" {
            continue;
        }
        if let Some(m) = l.get("model") {
            if !names.iter().any(|x| x == m) {
                names.push(m.clone());
            }
        }
    }
    // Sum a counter over every row of one model (versions are separate).
    let sum = |name: &str, model: &str| -> f64 {
        rows.iter()
            .filter(|(n, l, _)| n == name && l.get("model").map(String::as_str) == Some(model))
            .map(|(_, _, v)| *v)
            .sum()
    };

    let mut models = Vec::new();
    for model in names {
        let exec = sum("nv_inference_exec_count", &model);
        let success = sum("nv_inference_request_success", &model);
        let queue_us = sum("nv_inference_queue_duration_us", &model);
        let request_us = sum("nv_inference_request_duration_us", &model);
        let key = format!("{url}|{model}");
        // Counter deltas clamp resets to zero, like the vLLM paths.
        let (gen_tps, queue_s, lat_s) = match state.get(&key) {
            Some(&(t0, p_exec, p_success, p_queue, p_request)) => {
                let dt = now.duration_since(t0).as_secs_f64();
                let d_exec = (exec - p_exec).max(0.0);
                let gen = if dt > 0.0 { Some(d_exec / dt) } else { None };
                let d_success = (success - p_success).max(0.0);
                let mean = |d_dur: f64| {
                    if d_success > 0.0 {
                        Some(d_dur / d_success / 1e6)
                    } else {
                        None
                    }
                };
                (
                    gen,
                    mean((queue_us - p_queue).max(0.0)),
                    mean((request_us - p_request).max(0.0)),
                )
            }
            None => (None, None, None),
        };
        state.insert(key, (now, exec, success, queue_us, request_us));
        models.push(ModelStats {
            endpoint: url.to_string(),
            running: sum("nv_inference_pending_request_count", &model),
            gen_tps,
            queue_p50: queue_s,
            queue_p99: queue_s,
            lat_p50: lat_s,
            lat_p99: lat_s,
            model,
            ..Default::default()
        });
    }
    models
}

/// Rolling per-model counter state: "endpoint|model" maps to
/// (previous generation total, previous prompt total, sample time).
pub type RateState = HashMap<String, (Option<f64>, Option<f64>, Instant)>;

/// Cumulative token counters for one model, keyed by `model_name` and summed
/// across rows (duplicate label sets are possible). Prefers the Prometheus
/// `_total` counter name and falls back to the bare name when no `_total`
/// rows exist.
fn counter_totals(
    rows: &[(String, HashMap<String, String>, f64)],
    base: &str,
) -> HashMap<String, f64> {
    let total_name = format!("{base}_total");
    let has_total = rows.iter().any(|(n, _, _)| n == &total_name);
    let wanted = if has_total { &total_name } else { base };
    rows.iter()
        .filter(|(n, l, _)| n == wanted && l.get("model_name").is_some())
        .fold(HashMap::new(), |mut acc, (_, l, v)| {
            *acc.entry(l["model_name"].clone()).or_insert(0.0) += *v;
            acc
        })
}

/// Diff counter totals into per-second rates. Returns (gen_tps, prompt_tps)
/// for the interval since the previous sample; None until two samples exist
/// or when a counter is missing. Clamps counter resets to zero.
fn counter_rates(
    state: &mut RateState,
    key: &str,
    gen: Option<f64>,
    prompt: Option<f64>,
    now: Instant,
) -> (Option<f64>, Option<f64>) {
    let rates = match state.get(key) {
        Some((prev_gen, prev_prompt, t)) => {
            let dt = now.duration_since(*t).as_secs_f64();
            if dt > 0.0 {
                (
                    gen.zip(*prev_gen).map(|(v, p)| (v - p).max(0.0) / dt),
                    prompt.zip(*prev_prompt).map(|(v, p)| (v - p).max(0.0) / dt),
                )
            } else {
                (None, None)
            }
        }
        None => (None, None),
    };
    state.insert(key.to_string(), (gen, prompt, now));
    rates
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

/// KV-cache usage percent above which watch mode raises an alert.
pub const KV_ALERT_PCT: f64 = 90.0;

/// Cumulative preemption counter for one model. Prefers the `_total`
/// counter name and falls back to the bare name; None when neither is
/// exported for the model.
fn preemption_count(rows: &[(String, HashMap<String, String>, f64)], model: &str) -> Option<f64> {
    let q = |name: &str| -> Option<f64> {
        rows.iter()
            .find(|(n, l, _)| n == name && l.get("model_name").map(String::as_str) == Some(model))
            .map(|(_, _, v)| *v)
    };
    q("vllm:num_preemptions_total").or_else(|| q("vllm:num_preemptions"))
}

/// Evaluate a snapshot for watch-mode alerts: KV-cache usage above the
/// threshold, a preemption counter above zero, and vLLM endpoint errors
/// (the endpoint went away). DCGM and Triton failures are ignored. Returns
/// one message per triggered condition; empty when everything is healthy.
pub fn watch_alerts(models: &[ModelStats], errors: &[String], kv_alert_pct: f64) -> Vec<String> {
    let mut alerts = Vec::new();
    for m in models {
        let pct = m.kv_cache_perc * 100.0;
        if pct > kv_alert_pct {
            alerts.push(format!(
                "KV cache {:.1}% > {:.0}% on {} ({})",
                pct, kv_alert_pct, m.model, m.endpoint
            ));
        }
        if let Some(n) = m.preemptions {
            if n > 0.0 {
                alerts.push(format!(
                    "preemptions on {} ({}): {:.0} total",
                    m.model, m.endpoint, n
                ));
            }
        }
    }
    alerts.extend(
        errors
            .iter()
            .filter(|e| e.starts_with("vLLM "))
            .map(|e| format!("vLLM endpoint down: {e}")),
    );
    alerts
}

/// Speculative decoding acceptance rate: accepted tokens / drafted tokens.
/// Rows match when the `model_name` label equals the model or when the
/// label is absent (the counters are sometimes exported server-wide).
/// Returns None when a counter is missing or no drafts were made, so the
/// detail view omits the row when speculative decoding is disabled.
pub fn spec_decode_acceptance_rate(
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
    let (accepted, drafts) = (
        sum("vllm:spec_decode_num_accepted_tokens")?,
        sum("vllm:spec_decode_num_drafts")?,
    );
    if drafts > 0.0 {
        Some((accepted / drafts).clamp(0.0, 1.0))
    } else {
        None
    }
}

/// Rolling window state: key "endpoint|model|metric" maps to cumulative
/// histogram bucket snapshots (oldest first).
pub type HistWindow = HashMap<String, VecDeque<Hist>>;

/// One histogram snapshot: (le, cumulative count) pairs sorted by ascending
/// le, `+Inf` last.
type Hist = Vec<(f64, f64)>;

/// Number of histogram snapshots kept per model and metric.
const PCT_WINDOW: usize = 60;

/// Cumulative bucket counts for one model's histogram, `+Inf` last. Rows
/// match when the `model_name` label equals the model or when the label is
/// absent. Empty when the histogram is missing.
fn bucket_hist(metric: &str, model: &str, rows: &[(String, HashMap<String, String>, f64)]) -> Hist {
    let bucket_name = format!("{metric}_bucket");
    let mut out: Hist = Vec::new();
    for (n, l, v) in rows {
        if n != &bucket_name {
            continue;
        }
        if let Some(m) = l.get("model_name") {
            if m != model {
                continue;
            }
        }
        let le = l
            .get("le")
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(f64::INFINITY);
        out.push((le, *v));
    }
    out.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    // Merge duplicate le entries (should not occur, but be safe).
    let mut merged: Hist = Vec::with_capacity(out.len());
    for (le, v) in out {
        match merged.last_mut() {
            Some(last) if last.0 == le => last.1 += v,
            _ => merged.push((le, v)),
        }
    }
    merged
}

/// Approximate percentile from a cumulative bucket histogram, linear
/// interpolation between bucket boundaries. Falls back to the last finite
/// boundary when the rank lands in the `+Inf` bucket. None when the total is
/// zero.
fn hist_percentile(hist: &[(f64, f64)], p: f64) -> Option<f64> {
    let total = hist.last()?.1;
    if total.is_nan() || total <= 0.0 {
        return None;
    }
    let target = p * total;
    let mut prev_le = 0.0;
    let mut prev_cum = 0.0;
    for &(le, cum) in hist {
        if cum >= target {
            if le.is_infinite() {
                return Some(prev_le);
            }
            if cum > prev_cum {
                return Some(prev_le + (target - prev_cum) / (cum - prev_cum) * (le - prev_le));
            }
            return Some(le);
        }
        prev_le = le;
        prev_cum = cum;
    }
    None
}

/// Rolling-window p50/p99 for one histogram. Pushes the current cumulative
/// snapshot, differences the newest snapshot against the oldest kept one
/// (requests completed during the window), and takes percentiles of that
/// delta. Returns (None, None) until two snapshots differ or when the
/// histogram is absent.
fn rolling_percentiles(
    state: &mut HistWindow,
    key: &str,
    metric: &str,
    model: &str,
    rows: &[(String, HashMap<String, String>, f64)],
) -> (Option<f64>, Option<f64>) {
    let hist = bucket_hist(metric, model, rows);
    if hist.is_empty() {
        return (None, None);
    }
    let snapshots = state.entry(key.to_string()).or_default();
    snapshots.push_back(hist);
    while snapshots.len() > PCT_WINDOW {
        snapshots.pop_front();
    }
    let (Some(old), Some(new)) = (snapshots.front(), snapshots.back()) else {
        return (None, None);
    };
    let mut delta: Hist = Vec::with_capacity(new.len());
    for &(le, cum) in new {
        let base = old
            .iter()
            .find(|&&(l, _)| l == le)
            .map(|&(_, c)| c)
            .unwrap_or(0.0);
        delta.push((le, (cum - base).max(0.0)));
    }
    (hist_percentile(&delta, 0.50), hist_percentile(&delta, 0.99))
}

/// Polls all endpoints concurrently and diffs token counters into
/// per-side tok/s. Rows and errors follow endpoint order (DCGM, vLLM, then
/// Triton), so the merged snapshot is deterministic regardless of which
/// fetch finishes first.
pub fn poll_once(
    client: &reqwest::blocking::Client,
    dcgm_url: &str,
    vllm_urls: &[String],
    triton_urls: &[String],
    tok_state: &mut RateState,
    hist_state: &mut HistWindow,
    triton_state: &mut TritonState,
) -> Snapshot {
    let mut snap = Snapshot::default();

    for (kind, url, text) in fetch_all(client, dcgm_url, vllm_urls, triton_urls) {
        let text = match text {
            Ok(text) => text,
            Err(e) => {
                snap.errors.push(e);
                continue;
            }
        };
        match kind {
            Kind::Dcgm => snap.gpus = dcgm_stats(&text),
            Kind::Vllm => {
                let (mut models, totals) = vllm_stats(&url, &text, hist_state);
                let now = Instant::now();
                for m in &mut models {
                    let key = format!("{}|{}", url, m.model);
                    let (gen_tps, prompt_tps) = counter_rates(
                        tok_state,
                        &key,
                        totals.generation.get(&m.model).copied(),
                        totals.prompt.get(&m.model).copied(),
                        now,
                    );
                    m.gen_tps = gen_tps;
                    m.prompt_tps = prompt_tps;
                }
                snap.models.append(&mut models);
            }
            Kind::Triton => {
                let mut models = triton_stats(&url, &text, triton_state, Instant::now());
                snap.models.append(&mut models);
            }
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

    /// Rows for one model's e2e latency histogram with the given (le, count)
    /// cumulative bucket counts.
    fn lat_rows(counts: &[(f64, f64)]) -> Vec<(String, HashMap<String, String>, f64)> {
        counts
            .iter()
            .map(|(le, v)| {
                let mut labels = HashMap::new();
                labels.insert("model_name".to_string(), "m1".to_string());
                labels.insert(
                    "le".to_string(),
                    if le.is_infinite() {
                        "+Inf".to_string()
                    } else {
                        le.to_string()
                    },
                );
                (
                    "vllm:e2e_request_latency_seconds_bucket".to_string(),
                    labels,
                    *v,
                )
            })
            .collect()
    }

    #[test]
    fn bucket_hist_extracts_cumulative_counts_for_model() {
        let mut rows = lat_rows(&[(0.5, 1.0), (2.0, 4.0), (f64::INFINITY, 5.0)]);
        // Noise that must be ignored: other model, other metric.
        rows.push((
            "vllm:e2e_request_latency_seconds_bucket".to_string(),
            [("model_name", "m2"), ("le", "0.5")]
                .into_iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
            99.0,
        ));
        rows.push((
            "vllm:num_requests_running".to_string(),
            [("model_name", "m1")]
                .into_iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
            2.0,
        ));
        let h = bucket_hist("vllm:e2e_request_latency_seconds", "m1", &rows);
        assert_eq!(h.len(), 3);
        assert!((val(&h, 0.5) - 1.0).abs() < 1e-9);
        assert!((val(&h, 2.0) - 4.0).abs() < 1e-9);
        assert!((val(&h, f64::INFINITY) - 5.0).abs() < 1e-9);
    }

    fn val(h: &Hist, le: f64) -> f64 {
        h.iter()
            .find(|&&(l, _)| l == le)
            .map(|&(_, v)| v)
            .unwrap_or(f64::NAN)
    }

    #[test]
    fn hist_percentile_interpolates_within_bucket() {
        let h: Hist = vec![(1.0, 50.0), (2.0, 90.0), (f64::INFINITY, 100.0)];
        // p50 target = 50: exactly on the first boundary.
        assert!((hist_percentile(&h, 0.50).unwrap() - 1.0).abs() < 1e-9);
        // p70 target = 70: halfway inside bucket (1.0, 2.0].
        assert!((hist_percentile(&h, 0.70).unwrap() - 1.5).abs() < 1e-9);
        // p99 target = 99 falls in the +Inf bucket: last finite boundary.
        assert!((hist_percentile(&h, 0.99).unwrap() - 2.0).abs() < 1e-9);
    }

    #[test]
    fn hist_percentile_none_when_empty() {
        assert!(hist_percentile(&[], 0.5).is_none());
        assert!(hist_percentile(&[(f64::INFINITY, 0.0)], 0.5).is_none());
    }

    #[test]
    fn rolling_percentiles_need_two_different_snapshots() {
        let mut state = HistWindow::new();
        let first = lat_rows(&[(0.5, 1.0), (f64::INFINITY, 2.0)]);
        // First poll: nothing to difference against.
        let a = rolling_percentiles(
            &mut state,
            "k",
            "vllm:e2e_request_latency_seconds",
            "m1",
            &first,
        );
        assert!(a.0.is_none() && a.1.is_none());
        // Second poll with the same cumulative counts: no new requests.
        let b = rolling_percentiles(
            &mut state,
            "k",
            "vllm:e2e_request_latency_seconds",
            "m1",
            &first,
        );
        assert!(b.0.is_none() && b.1.is_none());
        // Third poll: delta is 2 requests, both under le=0.5.
        let rows = lat_rows(&[(0.5, 3.0), (f64::INFINITY, 4.0)]);
        let c = rolling_percentiles(
            &mut state,
            "k",
            "vllm:e2e_request_latency_seconds",
            "m1",
            &rows,
        );
        // p50 target = 1.0 of 2: (1/2) * 0.5 = 0.25. p99 target = 1.98.
        assert!((c.0.unwrap() - 0.25).abs() < 1e-9);
        assert!((c.1.unwrap() - 0.495).abs() < 1e-9);
    }

    #[test]
    fn rolling_percentiles_clamp_counter_resets() {
        let mut state = HistWindow::new();
        let hi = lat_rows(&[(0.5, 10.0), (f64::INFINITY, 10.0)]);
        rolling_percentiles(
            &mut state,
            "k",
            "vllm:e2e_request_latency_seconds",
            "m1",
            &hi,
        );
        // Server restart drops the cumulative counts: no negative deltas.
        let lo = lat_rows(&[(0.5, 1.0), (f64::INFINITY, 1.0)]);
        let (p50, p99) = rolling_percentiles(
            &mut state,
            "k",
            "vllm:e2e_request_latency_seconds",
            "m1",
            &lo,
        );
        assert!(p50.is_none() && p99.is_none());
    }

    #[test]
    fn rolling_percentiles_none_when_histogram_absent() {
        let mut state = HistWindow::new();
        let rows = prom_rows("vllm:num_requests_running{model_name=\"m1\"} 1\n");
        let (p50, p99) = rolling_percentiles(
            &mut state,
            "k",
            "vllm:e2e_request_latency_seconds",
            "m1",
            &rows,
        );
        assert!(p50.is_none() && p99.is_none());
        assert!(state.is_empty());
    }

    #[test]
    fn rolling_window_is_bounded() {
        let mut state = HistWindow::new();
        for i in 0..(PCT_WINDOW + 5) {
            let v = i as f64;
            let rows = lat_rows(&[(0.5, v), (f64::INFINITY, v)]);
            rolling_percentiles(
                &mut state,
                "k",
                "vllm:e2e_request_latency_seconds",
                "m1",
                &rows,
            );
        }
        assert_eq!(state["k"].len(), PCT_WINDOW);
    }
}

#[cfg(test)]
mod issue4_tests {
    use super::*;

    fn rows(text: &str) -> Vec<(String, HashMap<String, String>, f64)> {
        parse_prom(text)
    }

    #[test]
    fn counter_totals_prefer_total_suffix() {
        let r = rows(
            "\
vllm:prompt_tokens_total{model_name=\"m1\"} 300
vllm:prompt_tokens{model_name=\"m1\"} 999
vllm:generation_tokens_total{model_name=\"m1\"} 120
",
        );
        let prompt = counter_totals(&r, "vllm:prompt_tokens");
        let gen = counter_totals(&r, "vllm:generation_tokens");
        assert_eq!(prompt["m1"], 300.0);
        assert_eq!(gen["m1"], 120.0);
    }

    #[test]
    fn counter_totals_fall_back_to_bare_name() {
        let r = rows("vllm:prompt_tokens{model_name=\"m1\"} 70\n");
        let prompt = counter_totals(&r, "vllm:prompt_tokens");
        assert_eq!(prompt["m1"], 70.0);
        assert!(counter_totals(&r, "vllm:generation_tokens").is_empty());
    }

    #[test]
    fn counter_totals_sum_duplicate_rows_per_model() {
        let r = rows(
            "\
vllm:generation_tokens_total{model_name=\"m1\"} 10
vllm:generation_tokens_total{model_name=\"m1\",queued_token=\"true\"} 5
",
        );
        let gen = counter_totals(&r, "vllm:generation_tokens");
        assert_eq!(gen["m1"], 15.0);
    }

    #[test]
    fn counter_rates_diff_counters_into_per_second_rates() {
        let mut state = RateState::new();
        let t0 = Instant::now();
        let first = counter_rates(&mut state, "k", Some(100.0), Some(50.0), t0);
        assert!(first.0.is_none() && first.1.is_none());
        let t1 = t0 + Duration::from_millis(500);
        let second = counter_rates(&mut state, "k", Some(300.0), Some(150.0), t1);
        assert!((second.0.unwrap() - 400.0).abs() < 1e-9);
        assert!((second.1.unwrap() - 200.0).abs() < 1e-9);
    }

    #[test]
    fn counter_rates_clamp_counter_resets_to_zero() {
        let mut state = RateState::new();
        let t0 = Instant::now();
        counter_rates(&mut state, "k", Some(100.0), Some(50.0), t0);
        let t1 = t0 + Duration::from_secs(1);
        let rates = counter_rates(&mut state, "k", Some(10.0), Some(5.0), t1);
        assert_eq!(rates.0.unwrap(), 0.0);
        assert_eq!(rates.1.unwrap(), 0.0);
    }

    #[test]
    fn counter_rates_none_when_counter_missing() {
        let mut state = RateState::new();
        let t0 = Instant::now();
        counter_rates(&mut state, "k", None, None, t0);
        let t1 = t0 + Duration::from_secs(1);
        // Generation counter appears late: no rate until a second sample.
        let rates = counter_rates(&mut state, "k", Some(50.0), None, t1);
        assert!(rates.0.is_none());
        let t2 = t0 + Duration::from_secs(2);
        let rates = counter_rates(&mut state, "k", Some(150.0), None, t2);
        assert!((rates.0.unwrap() - 100.0).abs() < 1e-9);
    }
}

#[cfg(test)]
mod issue6_tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

    /// Write `content` to a fresh temp file and return its path.
    fn temp_file(content: &str) -> PathBuf {
        let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("llmtop-issue6-{}-{n}.txt", std::process::id()));
        std::fs::write(&path, content).unwrap();
        path
    }

    #[test]
    fn read_last_model_returns_trimmed_profile_name() {
        assert_eq!(
            read_last_model(&temp_file("qwen\n")).as_deref(),
            Some("qwen")
        );
        assert_eq!(
            read_last_model(&temp_file("inkling")).as_deref(),
            Some("inkling")
        );
        assert_eq!(
            read_last_model(&temp_file("  heretic  \n")).as_deref(),
            Some("heretic")
        );
    }

    #[test]
    fn read_last_model_reads_off_state() {
        assert_eq!(read_last_model(&temp_file("off\n")).as_deref(), Some("off"));
    }

    #[test]
    fn read_last_model_none_when_file_missing() {
        let missing = std::env::temp_dir().join("llmtop-issue6-definitely-absent.txt");
        assert!(read_last_model(&missing).is_none());
    }

    #[test]
    fn read_last_model_none_when_empty_or_whitespace() {
        assert!(read_last_model(&temp_file("")).is_none());
        assert!(read_last_model(&temp_file("   \n  ")).is_none());
    }

    #[test]
    fn last_model_path_points_at_llm_switch_last() {
        let p = last_model_path_under(Path::new("/home/tester"));
        assert_eq!(p, PathBuf::from("/home/tester/.config/llm-switch/last"));
    }
}

#[cfg(test)]
mod issue7_tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

    /// Create a fresh temp directory and return its path.
    fn temp_dir() -> PathBuf {
        let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("llmtop-issue7-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn parse_gpu_placement_reads_single_index() {
        assert_eq!(parse_gpu_placement("0"), Some(vec![0]));
        assert_eq!(parse_gpu_placement("1"), Some(vec![1]));
        assert_eq!(parse_gpu_placement(" 1\n"), Some(vec![1]));
    }

    #[test]
    fn parse_gpu_placement_reads_both_and_tp2() {
        assert_eq!(parse_gpu_placement("both"), Some(vec![0, 1]));
        assert_eq!(parse_gpu_placement("tp2"), Some(vec![0, 1]));
    }

    #[test]
    fn parse_gpu_placement_rejects_garbage() {
        assert_eq!(parse_gpu_placement(""), None);
        assert_eq!(parse_gpu_placement("off"), None);
        assert_eq!(parse_gpu_placement("-1"), None);
    }

    #[test]
    fn read_gpu_placements_reads_profile_files() {
        let dir = temp_dir();
        std::fs::write(dir.join("qwen-gpu"), "1\n").unwrap();
        std::fs::write(dir.join("inkling-gpu"), "both").unwrap();
        std::fs::write(dir.join("bad-gpu"), "???").unwrap();
        std::fs::write(dir.join("last"), "qwen").unwrap();
        let placements = read_gpu_placements(&dir);
        assert_eq!(placements.get("qwen"), Some(&vec![1]));
        assert_eq!(placements.get("inkling"), Some(&vec![0, 1]));
        assert!(!placements.contains_key("bad"));
        assert!(!placements.contains_key("last"));
    }

    #[test]
    fn read_gpu_placements_empty_when_dir_missing() {
        let dir = std::env::temp_dir().join("llmtop-issue7-definitely-absent");
        assert!(read_gpu_placements(&dir).is_empty());
    }

    fn gpu(index: usize) -> GpuStats {
        GpuStats {
            index,
            ..Default::default()
        }
    }

    fn model(name: &str) -> ModelStats {
        ModelStats {
            model: name.to_string(),
            ..Default::default()
        }
    }

    #[test]
    fn attach_annotates_only_the_placed_gpu() {
        let mut gpus = vec![gpu(0), gpu(1)];
        let models = vec![model("qwen4-35b-a3b")];
        let placements = HashMap::from([("qwen".to_string(), vec![1])]);
        attach_served_models(&mut gpus, &models, &placements);
        assert_eq!(gpus[0].model, None);
        assert_eq!(gpus[1].model.as_deref(), Some("qwen4-35b-a3b"));
    }

    #[test]
    fn attach_matches_case_insensitively_with_longest_profile_winning() {
        let mut gpus = vec![gpu(0), gpu(1)];
        let models = vec![model("QWEN-heretic-9b")];
        let placements = HashMap::from([
            ("qwen".to_string(), vec![0]),
            ("qwen-heretic".to_string(), vec![1]),
        ]);
        attach_served_models(&mut gpus, &models, &placements);
        assert_eq!(gpus[0].model, None);
        assert_eq!(gpus[1].model.as_deref(), Some("QWEN-heretic-9b"));
    }

    #[test]
    fn attach_ignores_unmatched_models_and_out_of_range_gpus() {
        let mut gpus = vec![gpu(0)];
        let models = vec![model("llama3-8b")];
        let placements = HashMap::from([
            ("llama".to_string(), vec![7]),
            ("qwen".to_string(), vec![0]),
        ]);
        attach_served_models(&mut gpus, &models, &placements);
        assert_eq!(gpus[0].model, None);
    }

    #[test]
    fn attach_first_model_wins_when_two_claim_one_gpu() {
        let mut gpus = vec![gpu(0)];
        let models = vec![model("qwen-a"), model("qwen-b")];
        let placements = HashMap::from([("qwen".to_string(), vec![0])]);
        attach_served_models(&mut gpus, &models, &placements);
        assert_eq!(gpus[0].model.as_deref(), Some("qwen-a"));
    }

    #[test]
    fn attach_handles_both_placement_across_two_gpus() {
        let mut gpus = vec![gpu(0), gpu(1)];
        let models = vec![model("inkling-2-mini")];
        let placements = HashMap::from([("inkling".to_string(), vec![0, 1])]);
        attach_served_models(&mut gpus, &models, &placements);
        assert_eq!(gpus[0].model.as_deref(), Some("inkling-2-mini"));
        assert_eq!(gpus[1].model.as_deref(), Some("inkling-2-mini"));
    }
}

#[cfg(test)]
mod issue9_tests {
    use super::*;

    /// One Triton poll for a single model. The exec counter splits across
    /// two versions to exercise per-version summing.
    fn text(exec: u64, success: u64, queue_us: u64, request_us: u64) -> String {
        let e1 = exec / 2;
        let e2 = exec - e1;
        format!(
            "\
nv_inference_pending_request_count{{model=\"embed-v1\",version=\"1\"}} 3
nv_inference_exec_count{{model=\"embed-v1\",version=\"1\"}} {e1}
nv_inference_exec_count{{model=\"embed-v1\",version=\"2\"}} {e2}
nv_inference_request_success{{model=\"embed-v1\",version=\"1\"}} {success}
nv_inference_queue_duration_us{{model=\"embed-v1\",version=\"1\"}} {queue_us}
nv_inference_request_duration_us{{model=\"embed-v1\",version=\"1\"}} {request_us}
nv_inference_exec_count{{model=\"other\",version=\"1\"}} 7
"
        )
    }

    #[test]
    fn triton_stats_lists_models_with_pending_counts() {
        let t0 = Instant::now();
        let models = triton_stats(
            "http://h:8105/metrics",
            &text(120, 100, 0, 0),
            &mut TritonState::new(),
            t0,
        );
        assert_eq!(models.len(), 2);
        let embed = models.iter().find(|m| m.model == "embed-v1").unwrap();
        assert_eq!(embed.endpoint, "http://h:8105/metrics");
        assert_eq!(embed.running, 3.0);
        // First poll: no rates or latencies yet.
        assert!(embed.gen_tps.is_none());
        assert!(embed.queue_p50.is_none() && embed.lat_p50.is_none());
    }

    #[test]
    fn triton_stats_empty_text_yields_no_rows() {
        let t0 = Instant::now();
        let models = triton_stats("http://h:8105/metrics", "", &mut TritonState::new(), t0);
        assert!(models.is_empty());
    }

    #[test]
    fn triton_stats_diffs_counters_into_rate_and_mean_latencies() {
        let url = "http://h:8105/metrics";
        let t0 = Instant::now();
        let t1 = t0 + Duration::from_secs(2);
        let mut state = TritonState::new();
        triton_stats(url, &text(120, 100, 2000, 50000), &mut state, t0);
        // Second poll: exec +100 over 2 s, success +100, durations +2000
        // and +40000 us. Mean queue time 20 us, mean request time 400 us.
        let models = triton_stats(url, &text(220, 200, 4000, 90000), &mut state, t1);
        let m = models.iter().find(|m| m.model == "embed-v1").unwrap();
        assert!((m.gen_tps.unwrap() - 50.0).abs() < 1e-9);
        assert!((m.queue_p50.unwrap() - 20.0 / 1e6).abs() < 1e-12);
        assert!((m.lat_p50.unwrap() - 400.0 / 1e6).abs() < 1e-12);
        // The mean fills both percentile slots.
        assert_eq!(m.queue_p50, m.queue_p99);
        assert_eq!(m.lat_p50, m.lat_p99);
    }

    #[test]
    fn triton_stats_no_latencies_without_new_requests() {
        let url = "http://h:8105/metrics";
        let t0 = Instant::now();
        let t1 = t0 + Duration::from_secs(2);
        let mut state = TritonState::new();
        triton_stats(url, &text(120, 100, 2000, 50000), &mut state, t0);
        // Only cached requests: durations move but success does not.
        let models = triton_stats(url, &text(120, 100, 3000, 60000), &mut state, t1);
        let m = models.iter().find(|m| m.model == "embed-v1").unwrap();
        assert!(m.queue_p50.is_none() && m.lat_p50.is_none());
    }

    #[test]
    fn triton_stats_clamp_counter_resets() {
        let url = "http://h:8105/metrics";
        let t0 = Instant::now();
        let t1 = t0 + Duration::from_secs(2);
        let mut state = TritonState::new();
        triton_stats(url, &text(220, 200, 4000, 90000), &mut state, t0);
        // Server restart drops every counter: no negative rates.
        let models = triton_stats(url, &text(10, 5, 100, 2000), &mut state, t1);
        let m = models.iter().find(|m| m.model == "embed-v1").unwrap();
        assert_eq!(m.gen_tps.unwrap(), 0.0);
        assert!(m.queue_p50.is_none() && m.lat_p50.is_none());
    }
}

#[cfg(test)]
mod issue8_tests {
    use super::*;

    fn rows(text: &str) -> Vec<(String, HashMap<String, String>, f64)> {
        parse_prom(text)
    }

    #[test]
    fn spec_decode_acceptance_rate_is_accepted_over_drafts() {
        let r = rows(
            "\
vllm:spec_decode_num_accepted_tokens{model_name=\"m1\"} 75
vllm:spec_decode_num_drafts{model_name=\"m1\"} 100
",
        );
        let rate = spec_decode_acceptance_rate("m1", &r).unwrap();
        assert!((rate - 0.75).abs() < 1e-9);
    }

    #[test]
    fn spec_decode_acceptance_rate_clamps_to_one() {
        let r = rows(
            "\
vllm:spec_decode_num_accepted_tokens{model_name=\"m1\"} 150
vllm:spec_decode_num_drafts{model_name=\"m1\"} 100
",
        );
        let rate = spec_decode_acceptance_rate("m1", &r).unwrap();
        assert!((rate - 1.0).abs() < 1e-9);
    }

    #[test]
    fn spec_decode_acceptance_rate_none_when_no_drafts() {
        let r = rows(
            "\
vllm:spec_decode_num_accepted_tokens{model_name=\"m1\"} 0
vllm:spec_decode_num_drafts{model_name=\"m1\"} 0
",
        );
        assert!(spec_decode_acceptance_rate("m1", &r).is_none());
    }

    #[test]
    fn spec_decode_acceptance_rate_none_when_spec_decode_absent() {
        // Speculative decoding disabled: neither counter is exported.
        let r = rows("vllm:num_requests_running{model_name=\"m1\"} 1\n");
        assert!(spec_decode_acceptance_rate("m1", &r).is_none());
    }

    #[test]
    fn spec_decode_acceptance_rate_matches_only_the_model() {
        let r = rows(
            "\
vllm:spec_decode_num_accepted_tokens{model_name=\"m1\"} 50
vllm:spec_decode_num_drafts{model_name=\"m1\"} 100
vllm:spec_decode_num_accepted_tokens{model_name=\"m2\"} 90
vllm:spec_decode_num_drafts{model_name=\"m2\"} 100
",
        );
        let rate = spec_decode_acceptance_rate("m1", &r).unwrap();
        assert!((rate - 0.5).abs() < 1e-9);
    }

    #[test]
    fn spec_decode_acceptance_rate_accepts_server_level_counters() {
        let r = rows(
            "\
vllm:spec_decode_num_accepted_tokens 40
vllm:spec_decode_num_drafts 80
",
        );
        let rate = spec_decode_acceptance_rate("m1", &r).unwrap();
        assert!((rate - 0.5).abs() < 1e-9);
    }
}

#[cfg(test)]
mod issue10_tests {
    use super::*;

    #[test]
    fn total_token_rate_sums_prompt_and_generation_rates() {
        let models = vec![
            ModelStats {
                prompt_tps: Some(10.0),
                gen_tps: Some(20.0),
                ..Default::default()
            },
            ModelStats {
                prompt_tps: Some(5.0),
                gen_tps: None,
                ..Default::default()
            },
            ModelStats::default(),
        ];
        assert!((total_token_rate(&models) - 35.0).abs() < 1e-9);
        assert_eq!(total_token_rate(&[]), 0.0);
    }

    #[test]
    fn attach_clients_fills_snapshot_rows_from_the_log() {
        // Fixed clock: now = 100 s, one request at 95 s, inside the
        // 60 s window.
        let dir = std::env::temp_dir();
        let path = dir.join(format!("llmtop-issue10-attach-{}.log", std::process::id()));
        std::fs::write(
            &path,
            "10.0.0.9 - - [01/Jan/1970:00:01:35 +0000] \"POST /v1/chat/completions HTTP/1.1\" 200 5 \"-\" \"-\"\n",
        )
        .unwrap();
        let mut snap = Snapshot {
            models: vec![ModelStats {
                prompt_tps: Some(20.0),
                gen_tps: Some(20.0),
                ..Default::default()
            }],
            ..Default::default()
        };
        attach_clients_at(&mut snap, Some(&path), &mut nginx::NginxState::new(), 100);
        std::fs::remove_file(&path).ok();
        assert_eq!(snap.clients.len(), 1);
        assert_eq!(snap.clients[0].client, "10.0.0.9");
        assert_eq!(snap.clients[0].last_seen_ago, 5);
        assert!((snap.clients[0].est_tps.unwrap() - 40.0).abs() < 1e-9);
    }

    #[test]
    fn attach_clients_empty_without_a_log_path() {
        let mut snap = Snapshot::default();
        attach_clients(&mut snap, None, &mut nginx::NginxState::new());
        assert!(snap.clients.is_empty());
    }
}

#[cfg(test)]
mod issue11_tests {
    use super::*;

    fn model(kv: f64, preemptions: Option<f64>) -> ModelStats {
        ModelStats {
            endpoint: "http://h:8104/metrics".to_string(),
            model: "m1".to_string(),
            kv_cache_perc: kv,
            preemptions,
            ..Default::default()
        }
    }

    #[test]
    fn watch_alerts_empty_when_healthy() {
        let models = vec![model(0.5, Some(0.0)), model(0.9, None)];
        assert!(watch_alerts(&models, &[], KV_ALERT_PCT).is_empty());
    }

    #[test]
    fn watch_alerts_fires_above_kv_threshold() {
        let models = vec![model(0.905, None)];
        let alerts = watch_alerts(&models, &[], KV_ALERT_PCT);
        assert_eq!(alerts.len(), 1);
        assert!(alerts[0].contains("m1"));
    }

    #[test]
    fn watch_alerts_kv_threshold_is_strictly_greater() {
        // Exactly at the threshold is healthy; only above it alerts.
        let models = vec![model(0.9, None)];
        assert!(watch_alerts(&models, &[], KV_ALERT_PCT).is_empty());
    }

    #[test]
    fn watch_alerts_fires_on_preemption() {
        let models = vec![model(0.1, Some(1.0))];
        let alerts = watch_alerts(&models, &[], KV_ALERT_PCT);
        assert_eq!(alerts.len(), 1);
        assert!(alerts[0].contains("preempt"));
    }

    #[test]
    fn watch_alerts_no_preemption_alert_at_zero() {
        let models = vec![model(0.1, Some(0.0))];
        assert!(watch_alerts(&models, &[], KV_ALERT_PCT).is_empty());
    }

    #[test]
    fn watch_alerts_fires_on_missing_vllm_endpoint() {
        let errors = vec!["vLLM http://h:8104/metrics: connection refused".to_string()];
        let alerts = watch_alerts(&[], &errors, KV_ALERT_PCT);
        assert_eq!(alerts.len(), 1);
        assert!(alerts[0].contains("8104"));
    }

    #[test]
    fn watch_alerts_ignores_non_vllm_errors() {
        let errors = vec!["DCGM http://h:9400/metrics: connection refused".to_string()];
        assert!(watch_alerts(&[], &errors, KV_ALERT_PCT).is_empty());
    }

    #[test]
    fn preemption_count_prefers_total_suffix() {
        let rows = parse_prom(
            "\
vllm:num_preemptions_total{model_name=\"m1\"} 7
vllm:num_preemptions{model_name=\"m1\"} 999
",
        );
        assert_eq!(preemption_count(&rows, "m1"), Some(7.0));
    }

    #[test]
    fn preemption_count_falls_back_to_bare_name() {
        let rows = parse_prom("vllm:num_preemptions{model_name=\"m1\"} 3\n");
        assert_eq!(preemption_count(&rows, "m1"), Some(3.0));
    }

    #[test]
    fn preemption_count_none_when_absent_or_other_model() {
        let rows = parse_prom("vllm:num_preemptions_total{model_name=\"m2\"} 5\n");
        assert_eq!(preemption_count(&rows, "m1"), None);
    }
}

#[cfg(test)]
mod issue12_tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::time::Duration;

    #[test]
    fn host_of_extracts_host_and_port() {
        assert_eq!(host_of("http://127.0.0.1:8104/metrics"), "127.0.0.1:8104");
        assert_eq!(host_of("http://gpu-box-1:8107/metrics"), "gpu-box-1:8107");
        assert_eq!(host_of("https://h.example/v1"), "h.example");
        assert_eq!(host_of("http://h:9400"), "h:9400");
        assert_eq!(host_of("h:9400/metrics"), "h:9400");
        assert_eq!(host_of(""), "");
    }

    /// A local server that accepts one connection at a time, sleeps for
    /// `delay`, then answers with a fixed Prometheus body. Returns the URL.
    fn delay_server(delay: Duration, body: &str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let body = body.to_string();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let body = body.clone();
                std::thread::spawn(move || {
                    let mut buf = [0u8; 1024];
                    let _ = stream.read(&mut buf);
                    std::thread::sleep(delay);
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.flush();
                });
            }
        });
        format!("http://{addr}/metrics")
    }

    const BODY: &str = "vllm:num_requests_running{model_name=\"m1\"} 1\n";

    #[test]
    fn poll_once_fetches_endpoints_concurrently() {
        // Each server takes 400 ms to answer. Sequential fetching needs at
        // least 800 ms for the two vLLM URLs; concurrent fetching finishes
        // near 400 ms. The threshold separates the two strategies.
        let delay = Duration::from_millis(400);
        let u1 = delay_server(delay, BODY);
        let u2 = delay_server(delay, BODY);
        let client = reqwest::blocking::Client::new();
        let start = Instant::now();
        let snap = poll_once(
            &client,
            "http://127.0.0.1:1/metrics",
            &[u1, u2],
            &[],
            &mut RateState::new(),
            &mut HistWindow::new(),
            &mut TritonState::new(),
        );
        let elapsed = start.elapsed();
        assert_eq!(snap.models.len(), 2, "rows from both hosts: {snap:?}");
        assert!(
            snap.errors.iter().all(|e| e.starts_with("DCGM")),
            "only the DCGM probe may fail: {:?}",
            snap.errors
        );
        assert!(
            elapsed < Duration::from_millis(700),
            "fetches ran sequentially: {} ms",
            elapsed.as_millis()
        );
    }

    #[test]
    fn poll_once_keeps_errors_per_endpoint() {
        let u = delay_server(Duration::from_millis(1), BODY);
        let client = reqwest::blocking::Client::new();
        let snap = poll_once(
            &client,
            "http://127.0.0.1:1/metrics",
            &[u.clone(), "http://127.0.0.1:1/metrics".to_string()],
            &[],
            &mut RateState::new(),
            &mut HistWindow::new(),
            &mut TritonState::new(),
        );
        assert_eq!(snap.models.len(), 1);
        let errs: Vec<&String> = snap.errors.iter().collect();
        assert!(errs.iter().any(|e| e.starts_with("DCGM")), "{errs:?}");
        assert!(
            errs.iter()
                .any(|e| e.starts_with("vLLM http://127.0.0.1:1")),
            "{errs:?}"
        );
    }

    #[test]
    fn dcgm_stats_parses_gpu_rows_and_model_name() {
        let gpus = dcgm_stats(
            "\
DCGM_FI_DEV_GPU_UTIL{gpu=\"0\",modelName=\"NVIDIA RTX 5000\"} 42
DCGM_FI_DEV_FB_USED{gpu=\"0\"} 4096
DCGM_FI_DEV_FB_FREE{gpu=\"0\"} 8192
DCGM_FI_DEV_GPU_TEMP{gpu=\"0\"} 55
",
        );
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].index, 0);
        assert_eq!(gpus[0].util_pct, 42.0);
        assert_eq!(gpus[0].fb_total_mib, 12288.0);
        assert_eq!(gpus[0].model_name, "RTX 5000");
    }
}
