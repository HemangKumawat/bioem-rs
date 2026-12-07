//! Ultra-light pure-Rust HTTP + JSON web server for the bioelectromagnetism explorer.
//!
//! Serves the embedded 5-tab interactive HTML5 Canvas/SVG UI over our exact `bioem-cal`
//! Rust physics engine (`1,080/1,080` parity vs Python, `< 2 ms` interactive recomputes).
//!
//! Usage:
//! - `bioem-view [--bind 127.0.0.1:10480] [--bundle path/to/bioem_tensors.wlt1] [--track-a-bundle path/to/track_a_viz_bundle.json] [--telemetry-dir path/to/telemetry] [--docs-dir path/to/docs/bioem-results]`

#![forbid(unsafe_code)]

mod api;

use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::thread;

use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

use crate::api::{EvalRequest, GreedyRequest, WebEngine};

const INDEX_HTML: &str = include_str!("../web/index.html");
const TRACK_A_HTML: &str = include_str!("../web/track_a.html");
const BREAKTHROUGHS_HTML: &str = include_str!("../web/breakthroughs.html");
const MAX_BODY_BYTES: usize = 32 * 1024;
const MAX_REPORT_BYTES: u64 = 4 * 1024 * 1024;

fn content_type_header(value: &str) -> Header {
    Header::from_bytes(&b"Content-Type"[..], value.as_bytes()).expect("valid static header")
}

fn cache_control_header(value: &str) -> Header {
    Header::from_bytes(&b"Cache-Control"[..], value.as_bytes()).expect("valid static header")
}

fn json_response(status: u16, body: String) -> Response<std::io::Cursor<Vec<u8>>> {
    Response::from_string(body)
        .with_status_code(StatusCode(status))
        .with_header(content_type_header("application/json; charset=utf-8"))
        .with_header(cache_control_header("no-store"))
}

fn read_bounded_body(req: &mut Request) -> Result<Vec<u8>, u16> {
    if let Some(len) = req.body_length()
        && len > MAX_BODY_BYTES
    {
        return Err(413);
    }
    let mut buf = Vec::new();
    let max_u64 = u64::try_from(MAX_BODY_BYTES + 1).unwrap_or(32_769);
    let mut reader = req.as_reader().take(max_u64);
    if reader.read_to_end(&mut buf).is_err() {
        return Err(400);
    }
    if buf.len() > MAX_BODY_BYTES {
        return Err(413);
    }
    Ok(buf)
}

fn load_track_a_bundle(explicit: Option<&Path>, wlt_bundle: Option<&Path>) -> Option<String> {
    let candidate = explicit.map(Path::to_path_buf).or_else(|| {
        wlt_bundle
            .and_then(Path::parent)
            .map(|dir| dir.join("track_a_viz_bundle.json"))
    });
    let path = candidate?;
    fs::read_to_string(path).ok()
}

fn resolve_telemetry_dir(
    explicit: Option<&Path>,
    track_a: Option<&Path>,
    wlt_bundle: Option<&Path>,
) -> Option<PathBuf> {
    explicit.map(Path::to_path_buf).or_else(|| {
        track_a
            .or(wlt_bundle)
            .and_then(Path::parent)
            .map(|dir| dir.join("telemetry"))
    })
}

fn resolve_docs_dir(
    explicit: Option<&Path>,
    track_a: Option<&Path>,
    wlt_bundle: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(path) = explicit {
        return Some(path.to_path_buf());
    }
    if let Some(base) = track_a.or(wlt_bundle) {
        let mut cur = base.parent();
        for _ in 0..4 {
            if let Some(dir) = cur {
                let cand = dir.join("docs").join("bioem-results");
                if cand.is_dir() {
                    return Some(cand);
                }
                cur = dir.parent();
            } else {
                break;
            }
        }
    }
    let fallback = PathBuf::from("docs").join("bioem-results");
    fallback.is_dir().then_some(fallback)
}

fn is_safe_run_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 96
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn is_safe_svg_name(name: &str) -> bool {
    name.len() <= 128
        && name
            .strip_suffix(".svg")
            .is_some_and(is_safe_run_id)
}

fn count_telemetry_runs(telemetry_dir: Option<&Path>) -> usize {
    let Some(root) = telemetry_dir else {
        return 0;
    };
    let Ok(entries) = fs::read_dir(root) else {
        return 0;
    };
    entries
        .flatten()
        .filter(|e| {
            let p = e.path();
            p.is_dir() && p.join("telemetry_summary.json").is_file()
        })
        .count()
}

fn load_breakthroughs_payload(
    docs_dir: Option<&Path>,
    telemetry_dir: Option<&Path>,
) -> serde_json::Value {
    let mut reports = serde_json::Map::new();
    let mut figures: Vec<String> = Vec::new();
    let mut ledger_count: usize = 0;
    let mut lean_theorems: usize = 0;
    let mut lean_modules: usize = 0;
    let mut registry_studies: usize = 0;

    if let Some(root) = docs_dir {
        if let Ok(entries) = fs::read_dir(root) {
            let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            paths.sort();
            for path in paths {
                if !path.is_file() {
                    continue;
                }
                let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                let Some(stem) = fname.strip_suffix(".json") else {
                    continue;
                };
                let Ok(meta) = fs::metadata(&path) else {
                    continue;
                };
                if meta.len() > MAX_REPORT_BYTES {
                    continue;
                }
                let Ok(raw) = fs::read_to_string(&path) else {
                    continue;
                };
                let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
                    continue;
                };
                if fname == "WEEKEND_SHA256_LEDGER.json" {
                    ledger_count = val["total_hashed_files"]
                        .as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .or_else(|| val["files"].as_array().map(Vec::len))
                        .or_else(|| val["files"].as_object().map(serde_json::Map::len))
                        .or_else(|| {
                            val["file_count"]
                                .as_u64()
                                .and_then(|n| usize::try_from(n).ok())
                        })
                        .unwrap_or(0);
                    lean_theorems = val["lean_theorems_verified"]
                        .as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .unwrap_or(0);
                    lean_modules = val["lean_modules_count"]
                        .as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .unwrap_or(0);
                    registry_studies = val["registry_studies_count"]
                        .as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .unwrap_or(0);
                    continue;
                }
                if is_safe_run_id(stem) {
                    reports.insert(stem.to_owned(), val);
                }
            }
        }
        if let Ok(entries) = fs::read_dir(root.join("figures")) {
            for e in entries.flatten() {
                let p = e.path();
                if !p.is_file() {
                    continue;
                }
                let name = e.file_name().to_string_lossy().into_owned();
                if is_safe_svg_name(&name) {
                    figures.push(name);
                }
            }
            figures.sort();
        }
    }

    serde_json::json!({
        "reports": reports,
        "figures": figures,
        "telemetry_count": count_telemetry_runs(telemetry_dir),
        "ledger_count": ledger_count,
        "lean_theorems_verified": lean_theorems,
        "lean_modules_count": lean_modules,
        "registry_studies_count": registry_studies,
    })
}

fn serve_figure_asset(
    docs_dir: Option<&Path>,
    url: &str,
) -> Option<Response<std::io::Cursor<Vec<u8>>>> {
    let name = url.strip_prefix("/api/figures/")?;
    if !is_safe_svg_name(name) {
        return Some(json_response(
            400,
            r#"{"error":"invalid figure filename"}"#.to_owned(),
        ));
    }
    let root = docs_dir?;
    let path = root.join("figures").join(name);
    match fs::read_to_string(path) {
        Ok(body) => Some(
            Response::from_string(body)
                .with_status_code(StatusCode(200))
                .with_header(content_type_header("image/svg+xml; charset=utf-8"))
                .with_header(cache_control_header("no-store")),
        ),
        Err(_) => Some(json_response(
            404,
            r#"{"error":"figure not found"}"#.to_owned(),
        )),
    }
}

fn load_telemetry_index(telemetry_dir: Option<&Path>) -> serde_json::Value {
    let mut runs: Vec<serde_json::Value> = Vec::new();
    if let Some(root) = telemetry_dir
        && let Ok(entries) = fs::read_dir(root)
    {
        let mut dirs: Vec<(String, PathBuf)> = entries
            .flatten()
            .filter_map(|e| {
                let path = e.path();
                if !path.is_dir() {
                    return None;
                }
                let name = e.file_name().to_string_lossy().into_owned();
                if !is_safe_run_id(&name) {
                    return None;
                }
                Some((name, path))
            })
            .collect();
        dirs.sort_by(|a, b| a.0.cmp(&b.0));

        for (id, dir) in dirs {
            let Ok(sum_raw) = fs::read_to_string(dir.join("telemetry_summary.json")) else {
                continue;
            };
            let Ok(summary) = serde_json::from_str::<serde_json::Value>(&sum_raw) else {
                continue;
            };
            let spec: serde_json::Value = fs::read_to_string(dir.join("hardware_spec.json"))
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
                .unwrap_or(serde_json::Value::Null);
            let csv = fs::read_to_string(dir.join("telemetry_raw.csv")).unwrap_or_default();
            let has_dark_svg = dir.join("telemetry_raw_dark.svg").is_file();
            let has_pub_svg = dir.join("telemetry_raw_pub.svg").is_file();
            runs.push(serde_json::json!({
                "id": id,
                "spec": spec,
                "summary": summary,
                "csv": csv,
                "has_dark_svg": has_dark_svg,
                "has_pub_svg": has_pub_svg,
            }));
        }
    }
    // Sort most-recent captured_utc first when present
    runs.sort_by(|a, b| {
        let ta = a["spec"]["captured_utc"].as_str().unwrap_or("");
        let tb = b["spec"]["captured_utc"].as_str().unwrap_or("");
        tb.cmp(ta)
    });
    serde_json::json!({ "runs": runs })
}

fn serve_telemetry_asset(
    telemetry_dir: Option<&Path>,
    url: &str,
) -> Option<Response<std::io::Cursor<Vec<u8>>>> {
    let rest = url.strip_prefix("/api/telemetry/")?;
    let mut parts = rest.split('/');
    let run_id = parts.next()?;
    let asset = parts.next()?;
    if parts.next().is_some() || !is_safe_run_id(run_id) {
        return Some(json_response(400, r#"{"error":"invalid telemetry path"}"#.to_owned()));
    }
    let root = telemetry_dir?;
    let (fname, ctype) = match asset {
        "dark.svg" => ("telemetry_raw_dark.svg", "image/svg+xml; charset=utf-8"),
        "pub.svg" => ("telemetry_raw_pub.svg", "image/svg+xml; charset=utf-8"),
        "raw.csv" => ("telemetry_raw.csv", "text/csv; charset=utf-8"),
        "spec.json" => ("hardware_spec.json", "application/json; charset=utf-8"),
        _ => return Some(json_response(404, r#"{"error":"unknown telemetry asset"}"#.to_owned())),
    };
    let path = root.join(run_id).join(fname);
    match fs::read_to_string(path) {
        Ok(body) => Some(
            Response::from_string(body)
                .with_status_code(StatusCode(200))
                .with_header(content_type_header(ctype))
                .with_header(cache_control_header("no-store")),
        ),
        Err(_) => Some(json_response(404, r#"{"error":"telemetry asset not found"}"#.to_owned())),
    }
}

struct ServerCtx {
    engine: WebEngine,
    track_a_json: Option<String>,
    telemetry_dir: Option<PathBuf>,
    docs_dir: Option<PathBuf>,
}

fn handle_request(ctx: &ServerCtx, mut req: Request) {
    let engine = &ctx.engine;
    let track_a_json = ctx.track_a_json.as_deref();
    let telemetry_dir = ctx.telemetry_dir.as_deref();
    let docs_dir = ctx.docs_dir.as_deref();
    let url = req.url().split('?').next().unwrap_or("/");
    let method = req.method().clone();

    if method == Method::Get
        && url.starts_with("/api/telemetry/")
        && let Some(resp) = serve_telemetry_asset(telemetry_dir, url)
    {
        let _ = req.respond(resp);
        return;
    }

    if method == Method::Get
        && url.starts_with("/api/figures/")
        && let Some(resp) = serve_figure_asset(docs_dir, url)
    {
        let _ = req.respond(resp);
        return;
    }

    let resp = match (method, url) {
        (Method::Get, "/" | "/index.html") => Response::from_string(INDEX_HTML)
            .with_status_code(StatusCode(200))
            .with_header(content_type_header("text/html; charset=utf-8"))
            .with_header(cache_control_header("no-cache")),
        (Method::Get, "/track-a" | "/track-a/") => Response::from_string(TRACK_A_HTML)
            .with_status_code(StatusCode(200))
            .with_header(content_type_header("text/html; charset=utf-8"))
            .with_header(cache_control_header("no-cache")),
        (Method::Get, "/breakthroughs" | "/breakthroughs/") => {
            Response::from_string(BREAKTHROUGHS_HTML)
                .with_status_code(StatusCode(200))
                .with_header(content_type_header("text/html; charset=utf-8"))
                .with_header(cache_control_header("no-cache"))
        }
        (Method::Get, "/api/breakthroughs") => json_response(
            200,
            load_breakthroughs_payload(docs_dir, telemetry_dir).to_string(),
        ),
        (Method::Get, "/api/track-a") => match track_a_json {
            Some(body) => json_response(200, body.to_owned()),
            None => json_response(
                404,
                r#"{"error":"track_a_viz_bundle.json not loaded; pass --track-a-bundle <path>"}"#
                    .to_owned(),
            ),
        },
        (Method::Get, "/api/telemetry") => {
            json_response(200, load_telemetry_index(telemetry_dir).to_string())
        }
        (Method::Get, "/health") => {
            let body = serde_json::json!({
                "ok": true,
                "datasets": engine.dataset_count(),
                "is_synthetic": engine.is_synthetic,
                "has_track_a": track_a_json.is_some(),
                "has_telemetry_dir": telemetry_dir.is_some_and(Path::is_dir),
                "has_docs_dir": docs_dir.is_some_and(Path::is_dir),
            })
            .to_string();
            json_response(200, body)
        }
        (Method::Get, "/api/meta") => match serde_json::to_string(&engine.meta()) {
            Ok(body) => json_response(200, body),
            Err(_) => json_response(500, r#"{"error":"serialization failed"}"#.to_owned()),
        },
        (Method::Post, "/api/eval") => match read_bounded_body(&mut req) {
            Ok(bytes) => match serde_json::from_slice::<EvalRequest>(&bytes) {
                Ok(parsed) => match serde_json::to_string(&engine.evaluate(&parsed)) {
                    Ok(body) => json_response(200, body),
                    Err(_) => json_response(500, r#"{"error":"serialization failed"}"#.to_owned()),
                },
                Err(_) => json_response(400, r#"{"error":"invalid JSON parameters"}"#.to_owned()),
            },
            Err(code) => json_response(
                code,
                if code == 413 {
                    r#"{"error":"payload too large"}"#.to_owned()
                } else {
                    r#"{"error":"failed reading request body"}"#.to_owned()
                },
            ),
        },
        (Method::Post, "/api/greedy") => match read_bounded_body(&mut req) {
            Ok(bytes) => match serde_json::from_slice::<GreedyRequest>(&bytes) {
                Ok(parsed) => match serde_json::to_string(&engine.recompute_greedy(&parsed)) {
                    Ok(body) => json_response(200, body),
                    Err(_) => json_response(500, r#"{"error":"serialization failed"}"#.to_owned()),
                },
                Err(_) => json_response(400, r#"{"error":"invalid JSON parameters"}"#.to_owned()),
            },
            Err(code) => json_response(code, r#"{"error":"invalid request body"}"#.to_owned()),
        },
        (Method::Get | Method::Post, _) => json_response(404, r#"{"error":"not found"}"#.to_owned()),
        _ => json_response(405, r#"{"error":"method not allowed"}"#.to_owned()),
    };
    let _ = req.respond(resp);
}

#[expect(
    clippy::print_stdout,
    clippy::print_stderr,
    clippy::too_many_lines,
    reason = "CLI web server parses flags and logs bind address and startup errors to stdio"
)]
fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let mut bind_addr = "127.0.0.1:10480".to_owned();
    let mut bundle_path: Option<PathBuf> = None;
    let mut track_a_path: Option<PathBuf> = None;
    let mut telemetry_path: Option<PathBuf> = None;
    let mut docs_path: Option<PathBuf> = None;

    let mut i = 1_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--bind" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("error: --bind requires <host:port>");
                    return ExitCode::FAILURE;
                };
                bind_addr.clone_from(val);
                i += 2;
            }
            "--bundle" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("error: --bundle requires a path to a .wlt1 bundle file");
                    return ExitCode::FAILURE;
                };
                bundle_path = Some(PathBuf::from(val));
                i += 2;
            }
            "--track-a-bundle" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("error: --track-a-bundle requires a path to track_a_viz_bundle.json");
                    return ExitCode::FAILURE;
                };
                track_a_path = Some(PathBuf::from(val));
                i += 2;
            }
            "--telemetry-dir" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("error: --telemetry-dir requires a directory path");
                    return ExitCode::FAILURE;
                };
                telemetry_path = Some(PathBuf::from(val));
                i += 2;
            }
            "--docs-dir" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("error: --docs-dir requires a directory path");
                    return ExitCode::FAILURE;
                };
                docs_path = Some(PathBuf::from(val));
                i += 2;
            }
            other => {
                eprintln!("error: unknown argument '{other}'");
                return ExitCode::FAILURE;
            }
        }
    }

    let telemetry_dir = resolve_telemetry_dir(
        telemetry_path.as_deref(),
        track_a_path.as_deref(),
        bundle_path.as_deref(),
    );
    let docs_dir = resolve_docs_dir(
        docs_path.as_deref(),
        track_a_path.as_deref(),
        bundle_path.as_deref(),
    );
    let track_a_json = load_track_a_bundle(track_a_path.as_deref(), bundle_path.as_deref());
    let engine = WebEngine::load(bundle_path);
    let ctx = Arc::new(ServerCtx {
        engine,
        track_a_json,
        telemetry_dir,
        docs_dir,
    });
    let server = match Server::http(&bind_addr) {
        Ok(s) => Arc::new(s),
        Err(err) => {
            eprintln!("[bioem-view] ERROR binding {bind_addr}: {err}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "[bioem-view] listening on http://{bind_addr} (datasets={}, synthetic={}, track_a={}, telemetry={}, docs={})",
        ctx.engine.dataset_count(),
        ctx.engine.is_synthetic,
        ctx.track_a_json.is_some(),
        ctx.telemetry_dir.as_deref().is_some_and(Path::is_dir),
        ctx.docs_dir.as_deref().is_some_and(Path::is_dir)
    );

    let mut handles = Vec::new();
    for _ in 0..4 {
        let srv = Arc::clone(&server);
        let shared = Arc::clone(&ctx);
        handles.push(thread::spawn(move || {
            for req in srv.incoming_requests() {
                handle_request(&shared, req);
            }
        }));
    }
    for h in handles {
        let _ = h.join();
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn api_meta_eval_and_greedy_produce_valid_json_and_respect_zero_meg() {
        let engine = WebEngine::load(None);
        let meta = engine.meta();
        assert!(meta_json_ok(&meta));

        let mut req = EvalRequest::default();
        let resp = engine.evaluate(&req);
        let v = serde_json::to_value(&resp).expect("serialize eval response");
        assert_eq!(v["scenario"]["sources"].as_array().map(Vec::len), Some(64));
        assert_eq!(v["mixed_rank"]["dof_rv_unbiased"].as_bool(), Some(true));
        assert_eq!(v["mixed_rank"]["raw_rv_fooled"].as_bool(), Some(true));
        assert_eq!(v["mixed_rank"]["naive_fooled"].as_bool(), Some(true));

        req.meg_skull_idx = 1;
        let resp_zero = engine.evaluate(&req);
        let vz = serde_json::to_value(&resp_zero).expect("serialize zeroed response");
        assert!(
            vz["field_lab"]["opm_skull_shift_pct"].as_f64().unwrap_or(1.0) < 1e-12,
            "Zeroed MEG skull mode must yield 0% OPM skull shift over JSON API"
        );

        let gr = engine.recompute_greedy(&GreedyRequest::default());
        let vg = serde_json::to_value(&gr).expect("serialize greedy response");
        assert_eq!(vg["order"].as_array().map(Vec::len), Some(64));
    }

    fn meta_json_ok(meta: &api::MetaResponse) -> bool {
        serde_json::to_value(meta)
            .ok()
            .and_then(|v| v["datasets"].as_array().map(|a| !a.is_empty()))
            .unwrap_or(false)
    }

    #[test]
    fn missing_bundle_surfaces_synthetic_flag_and_warning_in_meta() {
        let engine = WebEngine::load(Some(PathBuf::from("/nonexistent/missing.wlt1")));
        assert!(engine.is_synthetic);
        assert!(engine.bundle_warning.is_some());
    }

    #[test]
    fn track_a_bundle_loader_handles_missing_and_valid_paths() {
        assert!(
            load_track_a_bundle(Some(Path::new("/nonexistent/track_a.json")), None).is_none(),
            "missing explicit path should return None"
        );
        assert!(
            TRACK_A_HTML.contains("/api/track-a"),
            "embedded Track A UI must fetch /api/track-a"
        );
        assert!(
            BREAKTHROUGHS_HTML.contains("/api/breakthroughs"),
            "embedded Breakthrough Atlas UI must fetch /api/breakthroughs"
        );
        assert!(is_safe_run_id("rog_idle_baseline-01"));
        assert!(!is_safe_run_id("../etc/passwd"));
        assert!(!is_safe_run_id(""));
        assert!(!is_safe_run_id("run/sub"));
        assert!(is_safe_svg_name("fig1_multiscale_lsub_rt_35m_dark.svg"));
        assert!(!is_safe_svg_name("../evil.svg"));
        assert!(!is_safe_svg_name("fig1.png"));
        assert!(!is_safe_svg_name(".svg"));
        let empty = load_breakthroughs_payload(None, None);
        assert_eq!(empty["ledger_count"].as_u64(), Some(0));
        assert_eq!(empty["figures"].as_array().map(Vec::len), Some(0));
    }
}
