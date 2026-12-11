//! nginx access-log ingestion for per-client attribution.
//!
//! vLLM does not label requests by client, so per-client activity is
//! inferred from the nginx access log in front of the LLM endpoints:
//! requests per client in a recent window, each client's share of the
//! request volume, and that share applied to the measured token counters.

use std::{
    collections::{HashMap, VecDeque},
    path::Path,
    time::Duration,
};

/// One parsed nginx access-log line for an LLM endpoint request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NginxEntry {
    /// Client IP (the `$remote_addr` field).
    pub client: String,
    /// Request time as unix seconds (UTC).
    pub ts: i64,
    /// Request path (the `$request` target).
    pub path: String,
}

/// Per-client activity over a window: the "process list" rows.
#[derive(Debug, Clone, Default)]
pub struct ClientStats {
    pub client: String,
    /// Requests from this client inside the window.
    pub requests: u64,
    /// Share of the windowed request volume, 0.0..=1.0.
    pub share: f64,
    /// Estimated tokens/s for this client (share of the measured total
    /// token rate); None until token totals are attached or the token
    /// rate is unavailable.
    pub est_tps: Option<f64>,
    /// Seconds since this client's most recent request in the log.
    pub last_seen_ago: u64,
}

/// Rolling state for the nginx log reader: the byte offset consumed so
/// far, the trailing partial line, and the parsed entries still inside
/// the activity window.
#[derive(Debug, Default)]
pub struct NginxState {
    offset: u64,
    pending: Vec<u8>,
    entries: VecDeque<NginxEntry>,
}

impl NginxState {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Requests older than this are not client activity.
pub const CLIENT_WINDOW: Duration = Duration::from_secs(60);

/// True when the request path targets an LLM endpoint (the OpenAI-style
/// `/v1/...` routes vLLM and Triton serve behind nginx).
pub fn is_llm_path(path: &str) -> bool {
    path.starts_with("/v1/")
}

/// Parse one nginx combined-format access-log line. Returns None for
/// lines that do not carry a client, a valid timestamp, a request path,
/// and a numeric status.
pub fn parse_nginx_line(line: &str) -> Option<NginxEntry> {
    let client = line.split_whitespace().next()?;
    let ts_start = line.find('[')? + 1;
    let ts_end = ts_start + line[ts_start..].find(']')?;
    let ts = parse_nginx_time(&line[ts_start..ts_end])?;
    // The request target sits between the first pair of quotes after the
    // timestamp; the status must be numeric right after the closing quote.
    let rest = &line[ts_end..];
    let req_start = rest.find('"')? + 1;
    let req = &rest[req_start..];
    let req_end = req.find('"')?;
    let mut fields = req[..req_end].split_whitespace();
    let _method = fields.next()?;
    let path = fields.next()?;
    let status = rest[req_start + req_end + 1..].split_whitespace().next()?;
    status.parse::<u16>().ok()?;
    Some(NginxEntry {
        client: client.to_string(),
        ts,
        path: path.to_string(),
    })
}

/// Parse an nginx `$time_local` stamp like `10/Oct/2025:13:55:36 +0000`
/// into unix seconds (UTC).
pub fn parse_nginx_time(s: &str) -> Option<i64> {
    let (dt, off) = s.split_once(' ')?;
    let (date, time) = dt.split_once(':')?;
    let mut dp = date.split('/');
    let day: u32 = dp.next()?.parse().ok()?;
    let month = month_index(dp.next()?)?;
    let year: i64 = dp.next()?.parse().ok()?;
    let mut tp = time.split(':');
    let h: i64 = tp.next()?.parse().ok()?;
    let mi: i64 = tp.next()?.parse().ok()?;
    let sec: i64 = tp.next()?.parse().ok()?;
    let (sign, oh, om) = parse_offset(off)?;
    Some(
        days_from_civil(year, month, day) * 86400 + h * 3600 + mi * 60 + sec
            - sign * (oh * 3600 + om * 60),
    )
}

fn month_index(name: &str) -> Option<u32> {
    Some(match name {
        "Jan" => 1,
        "Feb" => 2,
        "Mar" => 3,
        "Apr" => 4,
        "May" => 5,
        "Jun" => 6,
        "Jul" => 7,
        "Aug" => 8,
        "Sep" => 9,
        "Oct" => 10,
        "Nov" => 11,
        "Dec" => 12,
        _ => return None,
    })
}

/// Parse a numeric zone offset like `+0000` or `-0530` into
/// (sign, hours, minutes).
fn parse_offset(s: &str) -> Option<(i64, i64, i64)> {
    let sign = match s.as_bytes().first() {
        Some(b'+') => 1,
        Some(b'-') => -1,
        _ => return None,
    };
    if s.len() < 5 {
        return None;
    }
    let (h, m) = s[1..].split_at(2);
    Some((sign, h.parse().ok()?, m.parse().ok()?))
}

/// Days between the unix epoch and a civil date (Howard Hinnant's
/// `days_from_civil`); March-based month index, leap years included.
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400; // [0, 399]
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) as i64 + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// Aggregate windowed log entries into per-client rows, busiest first
/// (ties broken by client name).
pub fn client_activity(entries: &[NginxEntry], now: i64) -> Vec<ClientStats> {
    let mut map: HashMap<&str, (u64, i64)> = HashMap::new();
    for e in entries {
        let slot = map.entry(&e.client).or_insert((0, e.ts));
        slot.0 += 1;
        slot.1 = slot.1.max(e.ts);
    }
    let total: u64 = map.values().map(|&(r, _)| r).sum();
    let mut out: Vec<ClientStats> = map
        .into_iter()
        .map(|(client, (requests, last))| ClientStats {
            client: client.to_string(),
            requests,
            share: requests as f64 / total as f64,
            est_tps: None,
            last_seen_ago: (now - last).max(0) as u64,
        })
        .collect();
    out.sort_by(|a, b| {
        b.requests
            .cmp(&a.requests)
            .then_with(|| a.client.cmp(&b.client))
    });
    out
}

/// Apply an estimated tokens/s to each client: its share of the request
/// volume times the measured total token rate. Clients stay None when the
/// total is not positive (no token counters measured yet).
pub fn attach_token_estimates(clients: &mut [ClientStats], total_tps: f64) {
    for c in clients.iter_mut() {
        c.est_tps = if total_tps > 0.0 {
            Some(c.share * total_tps)
        } else {
            None
        };
    }
}

/// Read log lines appended since the previous poll, expire entries older
/// than `now - window`, and return per-client activity. `path` None
/// disables the source. A truncated file (rotation) restarts the reader;
/// a trailing partial line is held back until its newline arrives.
pub fn poll_clients(
    path: Option<&Path>,
    state: &mut NginxState,
    now: i64,
    window: Duration,
) -> Vec<ClientStats> {
    let Some(path) = path else {
        return Vec::new();
    };
    use std::io::{Read, Seek, SeekFrom};
    if let Ok(meta) = std::fs::metadata(path) {
        let size = meta.len();
        if size < state.offset {
            // Rotated or truncated: start over from the top.
            state.offset = 0;
            state.pending.clear();
            state.entries.clear();
        }
        if size > state.offset {
            if let Ok(mut f) = std::fs::File::open(path) {
                let mut buf = Vec::new();
                if f.seek(SeekFrom::Start(state.offset)).is_ok() && f.read_to_end(&mut buf).is_ok()
                {
                    state.offset += buf.len() as u64;
                    let mut chunk = std::mem::take(&mut state.pending);
                    chunk.extend_from_slice(&buf);
                    // Hold the trailing partial line for the next poll.
                    match chunk.iter().rposition(|&b| b == b'\n') {
                        Some(c) => {
                            state.pending = chunk.split_off(c + 1);
                            for l in String::from_utf8_lossy(&chunk).lines() {
                                if let Some(e) = parse_nginx_line(l) {
                                    if is_llm_path(&e.path) {
                                        state.entries.push_back(e);
                                    }
                                }
                            }
                        }
                        None => state.pending = chunk,
                    }
                }
            }
        }
    }
    let cutoff = now.saturating_sub(window.as_secs() as i64);
    while state
        .entries
        .front()
        .map(|e| e.ts < cutoff)
        .unwrap_or(false)
    {
        state.entries.pop_front();
    }
    client_activity(state.entries.make_contiguous(), now)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

    /// Create a fresh temp log file and return its path.
    fn temp_log(content: &str) -> std::path::PathBuf {
        let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("llmtop-issue10-{n}.log"));
        std::fs::write(&path, content).unwrap();
        path
    }

    /// One combined-format access-log line.
    fn line(client: &str, time: &str, path: &str, status: u16) -> String {
        format!("{client} - - [{time}] \"POST {path} HTTP/1.1\" {status} 512 \"-\" \"curl/8.0\"\n")
    }

    #[test]
    fn parse_line_extracts_client_time_path_and_validates_status() {
        let e = parse_nginx_line(&line(
            "203.0.113.7",
            "10/Oct/2025:13:55:36 +0000",
            "/v1/chat/completions",
            200,
        ))
        .unwrap();
        assert_eq!(e.client, "203.0.113.7");
        assert_eq!(e.ts, 1_760_104_536);
        assert_eq!(e.path, "/v1/chat/completions");
    }

    #[test]
    fn parse_line_rejects_malformed_lines() {
        assert!(parse_nginx_line("").is_none());
        assert!(parse_nginx_line("garbage without structure").is_none());
        // No timestamp bracket.
        assert!(parse_nginx_line(
            "10.0.0.1 - - 10/Oct/2025 \"POST /v1/x HTTP/1.1\" 200 5 \"-\" \"-\""
        )
        .is_none());
        // Non-numeric status.
        assert!(parse_nginx_line(
            "10.0.0.1 - - [10/Oct/2025:13:55:36 +0000] \"POST /v1/x HTTP/1.1\" ok 5 \"-\" \"-\""
        )
        .is_none());
    }

    #[test]
    fn parse_time_handles_utc_and_offsets() {
        assert_eq!(
            parse_nginx_time("10/Oct/2025:13:55:36 +0000"),
            Some(1_760_104_536)
        );
        // Same instant, logged in a +0200 zone.
        assert_eq!(
            parse_nginx_time("10/Oct/2025:15:55:36 +0200"),
            Some(1_760_104_536)
        );
        assert_eq!(
            parse_nginx_time("10/Oct/2025:13:55:36 -0500"),
            Some(1_760_104_536 + 5 * 3600)
        );
        // Leap day.
        assert_eq!(
            parse_nginx_time("29/Feb/2024:12:00:00 +0000"),
            Some(1_709_208_000)
        );
        // Epoch.
        assert_eq!(parse_nginx_time("01/Jan/1970:00:00:00 +0000"), Some(0));
        assert!(parse_nginx_time("garbage").is_none());
        assert!(parse_nginx_time("32/Xxx/2025:13:55:36 +0000").is_none());
    }

    #[test]
    fn llm_path_matches_v1_routes_only() {
        assert!(is_llm_path("/v1/chat/completions"));
        assert!(is_llm_path("/v1/completions"));
        assert!(is_llm_path("/v1/embeddings"));
        assert!(!is_llm_path("/health"));
        assert!(!is_llm_path("/"));
        assert!(!is_llm_path("/metrics"));
    }

    #[test]
    fn activity_aggregates_per_client_busiest_first() {
        let e = |client: &str, ts: i64| NginxEntry {
            client: client.to_string(),
            ts,
            path: "/v1/chat/completions".to_string(),
        };
        let entries = vec![
            e("10.0.0.1", 98),
            e("10.0.0.2", 90),
            e("10.0.0.1", 95),
            e("10.0.0.1", 99),
        ];
        let rows = client_activity(&entries, 100);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].client, "10.0.0.1");
        assert_eq!(rows[0].requests, 3);
        assert!((rows[0].share - 0.75).abs() < 1e-9);
        assert_eq!(rows[0].last_seen_ago, 1);
        assert_eq!(rows[1].client, "10.0.0.2");
        assert_eq!(rows[1].requests, 1);
        assert!((rows[1].share - 0.25).abs() < 1e-9);
        assert_eq!(rows[1].last_seen_ago, 10);
    }

    #[test]
    fn activity_empty_when_no_entries() {
        assert!(client_activity(&[], 100).is_empty());
    }

    #[test]
    fn token_estimates_split_total_by_share() {
        let mut rows = client_activity(
            &[
                NginxEntry {
                    client: "10.0.0.1".into(),
                    ts: 99,
                    path: "/v1/x".into(),
                },
                NginxEntry {
                    client: "10.0.0.2".into(),
                    ts: 99,
                    path: "/v1/x".into(),
                },
            ],
            100,
        );
        attach_token_estimates(&mut rows, 80.0);
        assert!((rows[0].est_tps.unwrap() - 40.0).abs() < 1e-9);
        assert!((rows[1].est_tps.unwrap() - 40.0).abs() < 1e-9);
        // No measured token rate: estimates stay absent.
        let mut rows2 = rows;
        attach_token_estimates(&mut rows2, 0.0);
        assert!(rows2.iter().all(|c| c.est_tps.is_none()));
    }

    #[test]
    fn poll_reads_appended_lines_incrementally() {
        let path = temp_log("");
        let mut state = NginxState::new();
        // First poll: nothing logged yet.
        assert!(poll_clients(Some(&path), &mut state, 100, CLIENT_WINDOW).is_empty());
        // A line lands; the next poll sees it.
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        writeln!(
            f,
            "{}",
            line(
                "10.0.0.1",
                "01/Jan/1970:00:01:36 +0000",
                "/v1/chat/completions",
                200
            )
        )
        .unwrap();
        drop(f);
        let rows = poll_clients(Some(&path), &mut state, 100, CLIENT_WINDOW);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].client, "10.0.0.1");
        assert_eq!(rows[0].requests, 1);
        // A second identical poll must not double-count the same bytes.
        let rows = poll_clients(Some(&path), &mut state, 100, CLIENT_WINDOW);
        assert_eq!(rows[0].requests, 1);
    }

    #[test]
    fn poll_expires_old_entries() {
        let path = temp_log(&line(
            "10.0.0.1",
            "01/Jan/1970:00:00:10 +0000",
            "/v1/chat/completions",
            200,
        ));
        let mut state = NginxState::new();
        // now = 100 s, request at 10 s: outside a 60 s window.
        assert!(poll_clients(Some(&path), &mut state, 100, CLIENT_WINDOW).is_empty());
    }

    #[test]
    fn poll_ignores_non_llm_paths() {
        let path = temp_log(&line(
            "10.0.0.1",
            "01/Jan/1970:00:00:50 +0000",
            "/health",
            200,
        ));
        let mut state = NginxState::new();
        assert!(poll_clients(Some(&path), &mut state, 100, CLIENT_WINDOW).is_empty());
    }

    #[test]
    fn poll_restarts_after_rotation() {
        let path = temp_log(&line(
            "10.0.0.1",
            "01/Jan/1970:00:00:50 +0000",
            "/v1/chat/completions",
            200,
        ));
        let mut state = NginxState::new();
        assert_eq!(
            poll_clients(Some(&path), &mut state, 100, CLIENT_WINDOW)[0].requests,
            1
        );
        // Rotation: the log is truncated and a new line lands at the top.
        std::fs::write(
            &path,
            line(
                "10.0.0.2",
                "01/Jan/1970:00:00:55 +0000",
                "/v1/completions",
                200,
            ),
        )
        .unwrap();
        let rows = poll_clients(Some(&path), &mut state, 100, CLIENT_WINDOW);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].client, "10.0.0.2");
    }

    #[test]
    fn poll_none_path_is_disabled() {
        let mut state = NginxState::new();
        assert!(poll_clients(None, &mut state, 100, CLIENT_WINDOW).is_empty());
    }

    #[test]
    fn poll_holds_partial_line_until_newline() {
        let mut state = NginxState::new();
        let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("llmtop-issue10-partial-{n}.log"));
        // A half-written line (no trailing newline) must not be counted.
        std::fs::write(
            &path,
            "10.0.0.1 - - [01/Jan/1970:00:00:50 +0000] \"POST /v1/chat/com",
        )
        .unwrap();
        assert!(poll_clients(Some(&path), &mut state, 100, CLIENT_WINDOW).is_empty());
        // The writer finishes the line.
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        writeln!(f, "ions HTTP/1.1\" 200 5 \"-\" \"-\"").unwrap();
        drop(f);
        let rows = poll_clients(Some(&path), &mut state, 100, CLIENT_WINDOW);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].requests, 1);
        std::fs::remove_file(&path).ok();
    }
}
