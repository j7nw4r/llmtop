# llmtop

> A personal tool I built for my own workstation — a tiny `htop`-style monitor for local LLM inference, in Rust.

![llmtop in action](docs/screenshot.gif)

- **GPUs**: utilization, memory-copy utilization, VRAM used/total, temp, power — scraped from the DCGM exporter (`:9400`).
- **Models**: running/waiting requests, KV-cache usage, prompt and generation tokens/sec (diffed from `vllm:prompt_tokens` and `vllm:generation_tokens` counters), rolling-window p50/p99 for request queue time and end-to-end latency (from the `vllm:request_queue_time_seconds` and `vllm:e2e_request_latency_seconds` histograms), prefix-cache hit rate (from `vllm:prefix_cache_*`, falling back to `vllm:prompt_tokens_cached` / `vllm:prompt_tokens`), and the cumulative preemption count (from `vllm:num_preemptions_total`, falling back to `vllm:num_preemptions`), shown in red when non-zero because the KV cache is thrashing, with rolling sparkline history for tok/s, KV-cache usage %, and queue time — scraped from each vLLM's Prometheus endpoint.
- **Embeddings**: Triton Inference Server rows render in the same Models table: the pending request count in RUN, the inference rate in GEN (diffed from the `nv_inference_exec_count` counter), and the mean queue time and mean request time in QUEUE and E2E (from the cumulative `nv_inference_queue_duration_us` and `nv_inference_request_duration_us` counters, divided by the `nv_inference_request_success` delta). Triton exports cumulative counters, not histograms, so both percentile slots show the mean — scraped from each Triton's metrics endpoint.
- **Model swaps**: `llm-switch` serves one model at a time. llmtop watches `~/.config/llm-switch/last`, labels the Models panel with the served model, and flashes the title when it changes.
- **GPU mapping**: each GPU row is labeled with the model it serves (e.g. `GPU1 -> qwen4-35b-a3b`), joined from the per-profile placement in `~/.config/llm-switch/<model>-gpu` (`0`, `1`, `both`, or `tp2`) and the running vLLM engine rows.
- **Clients** (`c` key): vLLM doesn't label requests by client, so per-client activity is inferred from the nginx access log in front of the LLM endpoints (`--nginx PATH`): requests per client in the last 60 s, each client's share of the request volume, an estimated tok/s (the share applied to the measured token counters), and seconds since the last request. Only `/v1/...` routes count as LLM traffic.
- **Cluster mode**: endpoints can live on any hosts (`--vllm http://h1:8104/metrics,http://h2:8107/metrics --dcgm http://h1:9400/metrics`). Every endpoint is fetched concurrently, each row shows its `host:port`, and rows group under a host header when more than one host is in play.
- **Watch mode** (`--watch`): alert mode for systemd user services. Polls without a UI, evaluates the configured rules (plus the built-in defaults unless `--no-default-alerts`), prints fired alerts, sends a `notify-send` notification per rule that sets `notify = true`, and exits non-zero when a `crit`-severity alert fires. `warn` and `info` alerts log only. A condition that holds fires once, so alerts do not repeat at poll rate.

No instrumentation required: everything comes from metrics endpoints that vLLM, Triton, and DCGM already expose.

## Usage

```sh
llmtop                                  # defaults below
llmtop --vllm http://127.0.0.1:8104/metrics
llmtop --vllm http://h1:8104/metrics,http://h2:8107/metrics --dcgm http://h1:9400/metrics
llmtop --triton http://127.0.0.1:8105/metrics   # embeddings server
llmtop --nginx /var/log/nginx/access.log    # per-client attribution
llmtop --interval 200                   # faster refresh (ms)
llmtop --once                           # debug: print one snapshot as JSON-ish and exit
llmtop --watch                          # alert mode: log alerts, notify per rule, exit non-zero on a crit alert
llmtop --print-metrics                  # print the metric names an [[alert]] rule can use, and exit
llmtop --no-default-alerts              # skip the three built-in default alert rules
```

Defaults match this workstation: DCGM on `:9400`, vLLM on `:8104` and `:8107`,
Triton on `:8105` and `:8106`.
Endpoints that are down (e.g. the model `llm-switch` isn't running) show as dim
`down:` in the status bar rather than an error.

Keys: `q` / `Esc` quit, `d` per-model detail, `c` per-client view, `a` alert log.

## Config file

`llmtop` reads `~/.config/llmtop/config.toml` at startup if it exists (`XDG_CONFIG_HOME` is respected). Precedence: CLI flags override the config file, the config file overrides the built-in defaults. Unknown keys print a warning and are ignored; a malformed file prints an error naming the file and exits.

Example `~/.config/llmtop/config.toml`:

```toml
# DCGM exporter metrics URL
dcgm = "http://127.0.0.1:9400/metrics"

# vLLM metrics endpoints (list)
vllm = ["http://127.0.0.1:8104/metrics", "http://127.0.0.1:8107/metrics"]

# Triton metrics endpoints (list)
triton = ["http://127.0.0.1:8105/metrics", "http://127.0.0.1:8106/metrics"]

# nginx access log for per-client attribution (optional)
# nginx = "/var/log/nginx/access.log"

# Poll interval in milliseconds (default: 500)
# interval_ms = 500
```

### Alert rules

`[[alert]]` tables in the config file define alert rules. Each rule names a metric, a condition, and the timing and message policy around it:

```toml
[[alert]]
metric = "kv_cache_perc"     # required; run llmtop --print-metrics for the list
condition = "above"          # above, below, rising, changed, down (see below)
threshold = 0.9              # required for above and below
for_secs = 30                # the condition must hold this long before the rule fires
cooldown_secs = 120          # suppress re-fires this long after a fire
severity = "warn"            # info, warn, or crit (default: warn)
notify = true                # send a desktop notification when the rule fires
message = "KV cache nearly full on {model}"
models = "llama*"            # optional glob (* and ?) scoping the rule to model names
```

Shorthand form: `above` and `below` take the threshold value directly, and `rising`, `changed`, `down` take `true`. This rule is the same as the one above:

```toml
[[alert]]
metric = "kv_cache_perc"
above = 0.9
for_secs = 30
severity = "warn"
notify = true
message = "KV cache nearly full on {model}"
```

Conditions:

| Condition | Fires when |
|---|---|
| `above` / `below` | the value crosses the threshold |
| `rising` | a counter increases over the last sample |
| `changed` | the value differs from the last sample, in any direction |
| `down` | the metric is absent for the series |

The `message` template can interpolate `{model}`, `{endpoint}`, and `{value}` on model rules; other placeholders stay as written. `models` is a glob that scopes the rule to models whose name matches, for per-model rules.

Metrics address snapshot fields: per-model metrics (like `kv_cache_perc`, `gen_tps`, `queue_p99`, `preemptions`), GPU metrics (`util_pct`, `temp_c`, `power_w`, `fb_used_mib`), and `endpoint_up` (1.0 up, 0.0 down). `llmtop --print-metrics` prints the full list with scopes and descriptions.

Validation runs at startup: an unknown metric or condition is an error naming the rule index and the bad key, and a threshold condition without a threshold is an error.

The three built-in watch alerts (KV cache above 90%, a non-zero preemption counter, and a vLLM or Triton endpoint down) stay as implicit default rules. `--no-default-alerts` removes them and keeps only the rules in the config file.

## Shell completion

`llmtop completion <shell>` prints a tab-completion script for `bash`, `zsh`,
`fish`, `elvish`, or `powershell`. For the current session:

```sh
source <(llmtop completion bash)   # bash
source <(llmtop completion zsh)    # zsh
llmtop completion fish | source    # fish
```

To install it permanently:

```sh
llmtop completion bash > ~/.local/share/bash-completion/completions/llmtop
llmtop completion zsh  > "${fpath[1]}/_llmtop"
llmtop completion fish > ~/.config/fish/completions/llmtop.fish
```

On this workstation it is installed at `~/.zsh/completions/_llmtop` (that
directory is on `fpath` in `~/.zshrc` before `compinit`).

## Layout

| File | Purpose |
|---|---|
| `src/metrics.rs` | Prometheus text parser + DCGM/vLLM/Triton fetchers (concurrent), tok/s counter diffing |
| `src/nginx.rs` | nginx access-log parser, per-client aggregation and token estimates |
| `src/ui.rs` | ratatui rendering (bars, sparklines, colors) |
| `src/config.rs` | TOML config file loader and precedence resolution (CLI > file > defaults) |
| `src/main.rs` | CLI, poller thread, event loop |
