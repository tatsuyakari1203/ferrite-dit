//! Wave FD-W25p remote-mode tests: a tiny `std::net::TcpListener` mock HTTP server verifies that
//! `--server` wiring for `skin-blotch-v8`, `lens-match` (live + `--dry-run`), and `roi-chain-lock`
//! uploads assets, posts the exact JSON payloads with a Bearer auth header, downloads + atomically
//! writes the output PNG, propagates 400/404/503 cleanly, and rejects bad opacity/mask flags before
//! any HTTP traffic. Fully offline; no CUDA / engine / external deps.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use serde_json::{Value, json};

use ferrite_cli::cli::{
    Cli, Command, LensMatchArgs, RoiChainLockArgs, SkinBlotchV8Args, SkinBlotchV8PresetArg,
};

// Fixed 64-hex SHAs the mock asset store hands back.
const INPUT_SHA: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const OUT_SHA: &str = "2222222222222222222222222222222222222222222222222222222222222222";
const LENS_SHA: &str = "3333333333333333333333333333333333333333333333333333333333333333";
const ROI_SHA: &str = "4444444444444444444444444444444444444444444444444444444444444444";
/// Payload served for every downloaded output asset.
const PNG_BYTES: &[u8] = b"\x89PNG-ferrite-w25p-mock-payload";

// ---------------------------------------------------------------------------
// Tiny mock HTTP server (std threads; zero external deps)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Recorded {
    method: String,
    path: String,
    authorization: Option<String>,
    content_type: Option<String>,
    body: Vec<u8>,
}

type Handler = Arc<dyn Fn(&str, &str, Option<&str>, &[u8]) -> (u16, Vec<u8>) + Send + Sync>;

struct MockServer {
    url: String,
    requests: Arc<Mutex<Vec<Recorded>>>,
    shutdown: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl MockServer {
    fn spawn(handler: Handler) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        let addr = listener.local_addr().expect("local addr");
        listener.set_nonblocking(true).expect("nonblocking");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let shutdown = Arc::new(AtomicBool::new(false));
        let req_c = Arc::clone(&requests);
        let shut_c = Arc::clone(&shutdown);
        let thread = std::thread::spawn(move || {
            while !shut_c.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        if let Some(rec) = read_request(&mut stream) {
                            let auth = rec.authorization.clone();
                            let (status, body) =
                                handler(&rec.method, &rec.path, auth.as_deref(), &rec.body);
                            req_c.lock().expect("requests lock").push(rec);
                            write_response(&mut stream, status, &body);
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        Self {
            url: format!("http://{addr}"),
            requests,
            shutdown,
            thread: Some(thread),
        }
    }

    fn url(&self) -> &str {
        &self.url
    }

    fn requests(&self) -> Vec<Recorded> {
        self.requests.lock().expect("requests lock").clone()
    }

    fn find(&self, method: &str, path: &str) -> Option<Recorded> {
        self.find_all(method, path).into_iter().next()
    }

    fn find_all(&self, method: &str, path: &str) -> Vec<Recorded> {
        self.requests()
            .into_iter()
            .filter(|r| r.method == method && r.path == path)
            .collect()
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Read one full HTTP/1.1 request (headers until `\r\n\r\n`, then `Content-Length` bytes of body).
fn read_request(stream: &mut TcpStream) -> Option<Recorded> {
    let mut buf: Vec<u8> = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        if stream.read(&mut byte).ok()? != 1 {
            return None;
        }
        buf.push(byte[0]);
        if buf.ends_with(b"\r\n\r\n") {
            break;
        }
        if buf.len() > 1024 * 1024 {
            return None;
        }
    }
    let head = String::from_utf8_lossy(&buf).to_string();
    let mut lines = head.split("\r\n");
    let request_line = lines.next()?;
    let mut parts = request_line.split(' ');
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();
    let mut authorization = None;
    let mut content_type = None;
    let mut content_length = 0usize;
    for line in lines {
        if line.is_empty() {
            break;
        }
        let Some((k, v)) = line.split_once(':') else {
            continue;
        };
        match k.trim().to_ascii_lowercase().as_str() {
            "authorization" => authorization = Some(v.trim().to_string()),
            "content-type" => content_type = Some(v.trim().to_string()),
            "content-length" => content_length = v.trim().parse().unwrap_or(0),
            _ => {}
        }
    }
    let mut body = vec![0u8; content_length];
    stream.read_exact(&mut body).ok()?;
    Some(Recorded {
        method,
        path,
        authorization,
        content_type,
        body,
    })
}

fn write_response(stream: &mut TcpStream, status: u16, body: &[u8]) {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        503 => "Service Unavailable",
        _ => "Error",
    };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

/// Standard happy-path handler: asset upload always returns [`INPUT_SHA`]; each V8 endpoint returns a
/// receipt pointing at its own output SHA; `GET /v1/assets/{sha}` serves [`PNG_BYTES`] for the three
/// known output SHAs and 404s otherwise. Lens-match honors `dry_run` from the posted body.
fn standard_handler() -> Handler {
    Arc::new(|method, path, _auth, body| {
        match (method, path) {
            ("POST", "/v1/assets") => (
                200,
                serde_json::to_vec(&json!({
                    "sha256": INPUT_SHA, "content_type": "image/png", "bytes": body.len(),
                }))
                .expect("json"),
            ),
            ("POST", "/v1/v8/skin-blotch") => (
                200,
                serde_json::to_vec(&json!({
                    "ok": true, "kind": "v8_skin_blotch", "dry_run": false,
                    "asset_sha256": OUT_SHA, "width": 4, "height": 4,
                    "preset": "natural", "elapsed_ms": 1.5,
                }))
                .expect("json"),
            ),
            ("POST", "/v1/v8/lens-match") => {
                let req: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
                if req.get("dry_run").and_then(Value::as_bool).unwrap_or(false) {
                    (
                        200,
                        serde_json::to_vec(&json!({
                            "ok": true, "kind": "v8_lens_match", "dry_run": true,
                            "preset": "wide-13to27", "opacity": 1.0, "linear": false,
                            "config_summary": { "deveil_strength": 0.2 },
                        }))
                        .expect("json"),
                    )
                } else {
                    (
                        200,
                        serde_json::to_vec(&json!({
                            "ok": true, "kind": "v8_lens_match", "dry_run": false,
                            "asset_sha256": LENS_SHA, "width": 4, "height": 4,
                            "preset": "wide-13to27", "elapsed_ms": 2.5,
                        }))
                        .expect("json"),
                    )
                }
            }
            ("POST", "/v1/v8/roi-chain-lock") => (
                200,
                serde_json::to_vec(&json!({
                    "ok": true, "kind": "roi_chain_lock", "dry_run": false,
                    "asset_sha256": ROI_SHA, "width": 4, "height": 4,
                    "num_shapes": 1, "elapsed_ms": 3.5,
                }))
                .expect("json"),
            ),
            ("GET", p) if p.starts_with("/v1/assets/") => {
                match &p["/v1/assets/".len()..] {
                    s if s == OUT_SHA || s == LENS_SHA || s == ROI_SHA => {
                        (200, PNG_BYTES.to_vec())
                    }
                    _ => (404, b"{\"error\":\"asset not found\"}".to_vec()),
                }
            }
            _ => (404, b"{\"error\":\"not found\"}".to_vec()),
        }
    })
}

// ---------------------------------------------------------------------------
// Test scaffolding (temp dirs + arg builders; mirrors w25h_cli_v8.rs style)
// ---------------------------------------------------------------------------

struct TempGuard(PathBuf);

static COUNTER: AtomicU64 = AtomicU64::new(0);

impl TempGuard {
    fn new(prefix: &str) -> Self {
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("{prefix}-{}-{seq}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn cli_with(server: String, api_key: Option<String>, command: Command) -> Cli {
    Cli {
        server: Some(server),
        api_key,
        json: false,
        lib: None,
        models: vec![],
        vae: None,
        te: None,
        tokenizer: None,
        seedvr2_vae: None,
        minimax_vae: None,
        moge2: None,
        command,
    }
}

fn skin_args(input: PathBuf, out: PathBuf) -> SkinBlotchV8Args {
    SkinBlotchV8Args {
        input,
        out,
        preset: SkinBlotchV8PresetArg::Standard,
        opacity: 1.0,
        protect_mask: None,
        chain_mask: None,
        linear: false,
        lib_path: None,
    }
}

fn lens_args(input: PathBuf, out: PathBuf) -> LensMatchArgs {
    LensMatchArgs {
        input,
        out,
        preset: String::from("wide-13to27"),
        opacity: 1.0,
        linear: false,
        dry_run: false,
        lib_path: None,
    }
}

fn roi_args(composited: PathBuf, orig: PathBuf, out: PathBuf) -> RoiChainLockArgs {
    RoiChainLockArgs {
        composited,
        orig,
        out,
        chain_mask: None,
        chain_threshold: 0.15,
        rect: vec![],
        ellipse: vec![],
        normalized: false,
        lib_path: None,
    }
}

// ---------------------------------------------------------------------------
// skin-blotch-v8 remote round trip
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn skin_blotch_remote_uploads_posts_and_writes_output() {
    let dir = TempGuard::new("ferrite-w25p-skin");
    let input = dir.0.join("in.png");
    std::fs::write(&input, b"input-bytes").expect("write input");
    let out = dir.0.join("out.png");

    let mock = MockServer::spawn(standard_handler());
    let cli = cli_with(
        mock.url().to_string(),
        Some("test-key".to_string()),
        Command::SkinBlotchV8(skin_args(input.clone(), out.clone())),
    );
    let rec = ferrite_cli::run(cli).await.expect("remote skin blotch");

    // Receipt carries the local output path and the server's asset SHA.
    assert_eq!(rec["output"], json!(out.display().to_string()));
    assert_eq!(rec["asset_sha256"], json!(OUT_SHA));

    // Output written atomically with the downloaded bytes.
    assert!(out.exists());
    assert_eq!(std::fs::read(&out).expect("read out"), PNG_BYTES);

    // Asset upload: Bearer auth + inferred content type + raw bytes.
    let up = mock.find("POST", "/v1/assets").expect("asset upload");
    assert_eq!(up.authorization.as_deref(), Some("Bearer test-key"));
    assert_eq!(up.content_type.as_deref(), Some("image/png"));
    assert_eq!(up.body, b"input-bytes");

    // V8 post payload + auth header.
    let post = mock.find("POST", "/v1/v8/skin-blotch").expect("skin-blotch post");
    assert_eq!(post.authorization.as_deref(), Some("Bearer test-key"));
    let body: Value = serde_json::from_slice(&post.body).expect("post body json");
    assert_eq!(body["image_sha256"], json!(INPUT_SHA));
    assert_eq!(body["preset"], json!("standard"));
    assert_eq!(body["opacity"], json!(1.0));
    assert_eq!(body["linear"], json!(false));
    assert_eq!(body["dry_run"], json!(false));

    // Output asset downloaded from /v1/assets/{sha}.
    assert!(mock.find("GET", &format!("/v1/assets/{OUT_SHA}")).is_some());
}

// ---------------------------------------------------------------------------
// lens-match remote live + dry-run
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lens_match_remote_live_and_dry_run() {
    let dir = TempGuard::new("ferrite-w25p-lens");
    let input = dir.0.join("in.png");
    std::fs::write(&input, b"lens-input").expect("write input");
    let out = dir.0.join("out.png");

    let mock = MockServer::spawn(standard_handler());

    // Dry run: server summary returned, nothing downloaded or written.
    let mut args = lens_args(input.clone(), out.clone());
    args.dry_run = true;
    let cli = cli_with(mock.url().to_string(), None, Command::LensMatch(args));
    let rec = ferrite_cli::run(cli).await.expect("lens dry run");
    assert_eq!(rec["dry_run"], json!(true));
    assert_eq!(rec["kind"], json!("v8_lens_match"));
    assert!(!out.exists(), "dry run must not write --out");

    // Live run: output downloaded + written atomically.
    let mut args = lens_args(input, out.clone());
    args.dry_run = false;
    let cli = cli_with(mock.url().to_string(), None, Command::LensMatch(args));
    let rec = ferrite_cli::run(cli).await.expect("lens live run");
    assert_eq!(rec["output"], json!(out.display().to_string()));
    assert_eq!(rec["asset_sha256"], json!(LENS_SHA));
    assert!(out.exists());
    assert_eq!(std::fs::read(&out).expect("read out"), PNG_BYTES);

    // Both posts carried the right dry_run flag; no Bearer header when no --api-key.
    let posts = mock.find_all("POST", "/v1/v8/lens-match");
    assert_eq!(posts.len(), 2);
    let dry_body: Value = serde_json::from_slice(&posts[0].body).expect("dry body");
    let live_body: Value = serde_json::from_slice(&posts[1].body).expect("live body");
    assert_eq!(dry_body["dry_run"], json!(true));
    assert_eq!(live_body["dry_run"], json!(false));
    for p in &posts {
        assert_eq!(p.authorization, None);
    }
    // The input was uploaded once per run as a raw PNG asset.
    let uploads = mock.find_all("POST", "/v1/assets");
    assert_eq!(uploads.len(), 2);
    for u in &uploads {
        assert_eq!(u.content_type.as_deref(), Some("image/png"));
        assert_eq!(u.body, b"lens-input");
    }
}

// ---------------------------------------------------------------------------
// roi-chain-lock remote round trip with rect + ellipse shapes
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn roi_chain_lock_remote_posts_shapes_and_writes_output() {
    let dir = TempGuard::new("ferrite-w25p-roi");
    let composited = dir.0.join("comp.png");
    std::fs::write(&composited, b"comp-bytes").expect("write composited");
    let orig = dir.0.join("orig.png");
    std::fs::write(&orig, b"orig-bytes").expect("write orig");
    let out = dir.0.join("out.png");

    let mock = MockServer::spawn(standard_handler());
    let mut args = roi_args(composited.clone(), orig.clone(), out.clone());
    args.rect = vec![String::from("0,0,2,2,0.5")];
    args.ellipse = vec![String::from("2,2,1,1,0")];
    let cli = cli_with(mock.url().to_string(), Some("k".to_string()), Command::RoiChainLock(args));
    let rec = ferrite_cli::run(cli).await.expect("remote roi chain lock");

    assert_eq!(rec["output"], json!(out.display().to_string()));
    assert_eq!(rec["asset_sha256"], json!(ROI_SHA));
    assert!(out.exists());
    assert_eq!(std::fs::read(&out).expect("read out"), PNG_BYTES);

    // Both images uploaded (source first, then edited).
    let uploads = mock.find_all("POST", "/v1/assets");
    assert_eq!(uploads.len(), 2);
    assert_eq!(uploads[0].body, b"orig-bytes");
    assert_eq!(uploads[1].body, b"comp-bytes");

    // Payload carries both SHAs + tagged shape list.
    let post = mock.find("POST", "/v1/v8/roi-chain-lock").expect("roi post");
    assert_eq!(post.authorization.as_deref(), Some("Bearer k"));
    let body: Value = serde_json::from_slice(&post.body).expect("roi body json");
    assert_eq!(body["source_sha256"], json!(INPUT_SHA));
    assert_eq!(body["edited_sha256"], json!(INPUT_SHA));
    let shapes = body["shapes"].as_array().expect("shapes array");
    assert_eq!(shapes.len(), 2);
    assert_eq!(shapes[0]["kind"], json!("rect"));
    assert_eq!(shapes[0]["x0"], json!(0.0));
    assert_eq!(shapes[0]["y0"], json!(0.0));
    assert_eq!(shapes[0]["x1"], json!(2.0));
    assert_eq!(shapes[0]["y1"], json!(2.0));
    assert_eq!(shapes[0]["feather_px"], json!(0.5));
    assert_eq!(shapes[0]["normalized"], json!(false));
    assert_eq!(shapes[1]["kind"], json!("rotated_ellipse"));
    assert_eq!(shapes[1]["cx"], json!(2.0));
    assert_eq!(shapes[1]["cy"], json!(2.0));
    assert_eq!(shapes[1]["rx"], json!(1.0));
    assert_eq!(shapes[1]["ry"], json!(1.0));
    assert_eq!(shapes[1]["angle_rad"], json!(0.0));
}

// ---------------------------------------------------------------------------
// Clean error propagation on 400 / 404 / 503
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http_errors_propagate_cleanly() {
    let dir = TempGuard::new("ferrite-w25p-err");
    let input = dir.0.join("in.png");
    std::fs::write(&input, b"x").expect("write input");

    // skin-blotch -> 400, lens-match -> 503, roi-chain-lock -> 200 but asset download -> 404.
    let handler: Handler = Arc::new(|method, path, _, _| match (method, path) {
        ("POST", "/v1/assets") => (200, b"{\"sha256\":\"abc\"}".to_vec()),
        ("POST", "/v1/v8/skin-blotch") => (400, b"{\"error\":\"bad preset\"}".to_vec()),
        ("POST", "/v1/v8/lens-match") => (503, b"{\"error\":\"engine busy\"}".to_vec()),
        ("POST", "/v1/v8/roi-chain-lock") => (200, b"{\"asset_sha256\":\"deadbeef\"}".to_vec()),
        ("GET", _) => (404, b"{\"error\":\"asset not found\"}".to_vec()),
        _ => (404, b"{\"error\":\"not found\"}".to_vec()),
    });
    let mock = MockServer::spawn(handler);

    let cli = cli_with(
        mock.url().to_string(),
        None,
        Command::SkinBlotchV8(skin_args(input.clone(), dir.0.join("o1.png"))),
    );
    match ferrite_cli::run(cli).await.unwrap_err() {
        ferrite_cli::CliError::Http { status, message } => {
            assert_eq!(status, 400);
            assert_eq!(message, "bad preset");
        }
        other => panic!("expected Http 400, got {other:?}"),
    }

    let cli = cli_with(
        mock.url().to_string(),
        None,
        Command::LensMatch(lens_args(input.clone(), dir.0.join("o2.png"))),
    );
    match ferrite_cli::run(cli).await.unwrap_err() {
        ferrite_cli::CliError::Http { status, message } => {
            assert_eq!(status, 503);
            assert_eq!(message, "engine busy");
        }
        other => panic!("expected Http 503, got {other:?}"),
    }

    let cli = cli_with(
        mock.url().to_string(),
        None,
        Command::RoiChainLock(roi_args(
            input.clone(),
            input.clone(),
            dir.0.join("o3.png"),
        )),
    );
    match ferrite_cli::run(cli).await.unwrap_err() {
        ferrite_cli::CliError::Http { status, message } => {
            assert_eq!(status, 404);
            assert_eq!(message, "asset not found");
        }
        other => panic!("expected Http 404, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Upfront opacity / mask rejection BEFORE any HTTP traffic
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn upfront_rejections_make_no_http_traffic() {
    let mock = MockServer::spawn(standard_handler());

    // Out-of-range opacity on skin-blotch.
    let mut args = skin_args(PathBuf::from("missing.png"), PathBuf::from("out.png"));
    args.opacity = 1.5;
    let cli = cli_with(mock.url().to_string(), None, Command::SkinBlotchV8(args));
    let err = ferrite_cli::run(cli).await.unwrap_err();
    assert!(matches!(err, ferrite_cli::CliError::Config(_)), "{err:?}");
    assert!(err.to_string().contains("--opacity"), "{err}");

    // NaN opacity on lens-match.
    let mut args = lens_args(PathBuf::from("missing.png"), PathBuf::from("out.png"));
    args.opacity = f32::NAN;
    let cli = cli_with(mock.url().to_string(), None, Command::LensMatch(args));
    let err = ferrite_cli::run(cli).await.unwrap_err();
    assert!(matches!(err, ferrite_cli::CliError::Config(_)), "{err:?}");
    assert!(err.to_string().contains("--opacity"), "{err}");

    // Mask planes rejected in remote mode before any upload.
    let mut args = skin_args(PathBuf::from("missing.png"), PathBuf::from("out.png"));
    args.protect_mask = Some(PathBuf::from("mask.png"));
    let cli = cli_with(mock.url().to_string(), None, Command::SkinBlotchV8(args));
    let err = ferrite_cli::run(cli).await.unwrap_err();
    assert!(matches!(err, ferrite_cli::CliError::Config(_)), "{err:?}");
    assert!(err.to_string().contains("--protect-mask"), "{err}");

    let mut args = roi_args(
        PathBuf::from("comp.png"),
        PathBuf::from("orig.png"),
        PathBuf::from("out.png"),
    );
    args.chain_mask = Some(PathBuf::from("mask.png"));
    let cli = cli_with(mock.url().to_string(), None, Command::RoiChainLock(args));
    let err = ferrite_cli::run(cli).await.unwrap_err();
    assert!(matches!(err, ferrite_cli::CliError::Config(_)), "{err:?}");
    assert!(err.to_string().contains("--chain-mask"), "{err}");

    // Not a single request reached the mock server.
    assert!(mock.requests().is_empty(), "no HTTP traffic expected");
}