# llmtop

> A personal tool I built for my own workstation — a tiny `htop`-style monitor for local LLM inference, in Rust.

![llmtop in action](docs/screenshot.gif)

- **GPUs**: utilization, memory-copy utilization, VRAM used/total, temp, power — scraped from the DCGM exporter (`:9400`).
- **Models**: running/waiting requests, KV-cache usage, prompt and generation tokens/sec (diffed from `vllm:prompt_tokens` and `vllm:generation_tokens` counters), rolling-window p50/p99 for request queue time and end-to-end latency (from the `vllm:request_queue_time_seconds` and `vllm:e2e_request_latency_seconds` histograms), prefix-cache hit rate (from `vllm:prefix_cache_*`, falling back to `vllm:prompt_tokens_cached` / `vllm:prompt_tokens`), with rolling sparkline history for tok/s, KV-cache usage %, and queue time — scraped from each vLLM's Prometheus endpoint.
- **Model swaps**: `llm-switch` serves one model at a time. llmtop watches `~/.config/llm-switch/last`, labels the Models panel with the served model, and flashes the title when it changes.
- **GPU mapping**: each GPU row is labeled with the model it serves (e.g. `GPU1 -> qwen4-35b-a3b`), joined from the per-profile placement in `~/.config/llm-switch/<model>-gpu` (`0`, `1`, `both`, or `tp2`) and the running vLLM engine rows.

No instrumentation required: everything comes from metrics endpoints that vLLM and DCGM already expose.

## Usage

```sh
llmtop                                  # defaults below
llmtop --vllm http://127.0.0.1:8104/metrics
llmtop --vllm http://h1:8104/metrics,http://h2:8107/metrics --dcgm http://h1:9400/metrics
llmtop --interval 200                   # faster refresh (ms)
llmtop --once                           # debug: print one snapshot as JSON-ish and exit
```

Defaults match this workstation: DCGM on `:9400`, vLLM on `:8104` and `:8107`.
Endpoints that are down (e.g. the model `llm-switch` isn't running) show as dim
`down:` in the status bar rather than an error.

Keys: `q` / `Esc` quit.

## Layout

| File | Purpose |
|---|---|
| `src/metrics.rs` | Prometheus text parser + DCGM/vLLM fetchers, tok/s counter diffing |
| `src/ui.rs` | ratatui rendering (bars, sparklines, colors) |
| `src/main.rs` | CLI, poller thread, event loop |

## Ideas for later

- Per-client attribution from nginx access logs (vLLM doesn't label requests by client).
