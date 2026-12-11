# llmtop

> A personal tool I built for my own workstation — a tiny `htop`-style monitor for local LLM inference, in Rust.

![llmtop in action](docs/screenshot.gif)

- **GPUs**: utilization, memory-copy utilization, VRAM used/total, temp, power — scraped from the DCGM exporter (`:9400`).
- **Models**: running/waiting requests, KV-cache usage, generated tokens/sec (diffed from `vllm:generation_tokens_total`), prefix-cache hit rate (from `vllm:prefix_cache_*`, falling back to `vllm:prompt_tokens_cached` / `vllm:prompt_tokens`), with a sparkline history — scraped from each vLLM's Prometheus endpoint.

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
- TTFT / queue-wait percentiles from vLLM histograms.
- Notice model swaps via `~/.config/llm-switch/last` and relabel rows.
