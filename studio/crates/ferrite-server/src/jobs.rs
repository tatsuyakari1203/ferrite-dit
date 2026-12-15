//! Async single-writer GPU job queue: FIFO channel drained by one dedicated worker thread so GPU
//! access is strictly serialized (zero VRAM double-allocation) while HTTP/SSE/WS handlers stay
//! non-blocking async.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{SystemTime, UNIX_EPOCH};

use base64::Engine;
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

use ferrite_studio_core::pipeline::{MinimaxH3Request, SeedVr2UpscaleRequest, StepProgress};
use ferrite_studio_core::recipe::{FerriteRecipe, RefEntry, RefKind};
use ferrite_studio_core::{ServiceError, StudioService};

use crate::assets::AssetStore;

/// Maximum number of job records retained in history (latest 128).
const MAX_HISTORY: usize = 128;
/// Broadcast channel capacity for [`JobEvent`] fan-out.
const EVENT_CHANNEL_CAPACITY: usize = 512;

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Discriminant of a queued job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobKind {
    Generate,
    Upscale,
    MinimaxH3,
    LoraFold,
}

/// Lifecycle state of a job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

impl JobStatus {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

/// Tagged JSON-RPC-friendly job payload.
// `FerriteRecipe` is a large value variant; boxing it would churn every call site for zero
// runtime benefit (jobs are enqueued by value and drained FIFO), so the size delta is accepted.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum JobRequest {
    Generate {
        recipe: FerriteRecipe,
        #[serde(default)]
        ref_asset_sha256s: Vec<String>,
        #[serde(default)]
        mask_asset_sha256: Option<String>,
    },
    Upscale {
        request: SeedVr2UpscaleRequest,
        #[serde(default)]
        input_asset_sha256: Option<String>,
    },
    MinimaxH3 {
        request: MinimaxH3Request,
    },
    LoraFold {
        request: ferrite_studio_core::LoraFoldRequest,
    },
}

impl JobRequest {
    pub fn kind(&self) -> JobKind {
        match self {
            Self::Generate { .. } => JobKind::Generate,
            Self::Upscale { .. } => JobKind::Upscale,
            Self::MinimaxH3 { .. } => JobKind::MinimaxH3,
            Self::LoraFold { .. } => JobKind::LoraFold,
        }
    }
}

/// Persistent record of one job (bounded history of latest 128).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobRecord {
    pub id: String,
    pub kind: JobKind,
    pub status: JobStatus,
    pub created_unix_ms: u64,
    pub started_unix_ms: Option<u64>,
    pub finished_unix_ms: Option<u64>,
    pub progress: Option<StepProgress>,
    pub shot_id: Option<String>,
    pub asset_sha256: Option<String>,
    pub elapsed_ms: Option<f64>,
    pub result: Option<serde_json::Value>,
    pub error: Option<String>,
}

/// Live event broadcast to SSE / WebSocket subscribers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobEvent {
    pub job_id: String,
    /// `"queued" | "progress" | "completed" | "failed" | "cancelled"`.
    pub event_type: &'static str,
    pub status: JobStatus,
    pub progress: Option<StepProgress>,
    pub shot_id: Option<String>,
    pub asset_sha256: Option<String>,
    pub elapsed_ms: Option<f64>,
    pub error: Option<String>,
}

struct QueuedJob {
    id: String,
    request: JobRequest,
    cancel: Arc<AtomicBool>,
}

struct JobState {
    records: HashMap<String, JobRecord>,
    /// Insertion order (front = oldest) for bounded history trimming.
    order: VecDeque<String>,
    cancels: HashMap<String, Arc<AtomicBool>>,
}

/// Single-writer GPU job manager. Submit via [`JobManager::submit`]; the dedicated
/// `ferrite-gpu-worker` thread drains the FIFO channel so only one GPU job runs at a time.
pub struct JobManager {
    state: Arc<Mutex<JobState>>,
    tx_jobs: std::sync::mpsc::Sender<QueuedJob>,
    events_tx: broadcast::Sender<JobEvent>,
    worker: Option<JoinHandle<()>>,
}

impl Drop for JobManager {
    fn drop(&mut self) {
        // Signal shutdown through the FIFO channel and join the worker thread cleanly.
        let _ = self.tx_jobs.send(QueuedJob {
            id: String::new(),
            request: JobRequest::LoraFold {
                request: shutdown_marker(),
            },
            cancel: Arc::new(AtomicBool::new(true)),
        });
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn shutdown_marker() -> ferrite_studio_core::LoraFoldRequest {
    ferrite_studio_core::LoraFoldRequest {
        base_path: String::new(),
        loras: Vec::new(),
        out_path: String::new(),
        allow_unmapped: false,
        force_cpu: true,
        seed: 0,
    }
}

impl JobManager {
    /// Spawn the dedicated GPU worker thread bound to `service` + `assets`.
    pub fn new(service: Arc<StudioService>, assets: Arc<AssetStore>) -> Self {
        let (tx_jobs, rx_jobs) = std::sync::mpsc::channel::<QueuedJob>();
        let (events_tx, _) = broadcast::channel::<JobEvent>(EVENT_CHANNEL_CAPACITY);
        let state = Arc::new(Mutex::new(JobState {
            records: HashMap::new(),
            order: VecDeque::new(),
            cancels: HashMap::new(),
        }));

        let worker_service = Arc::clone(&service);
        let worker_assets = Arc::clone(&assets);
        let worker_state = Arc::clone(&state);
        let worker_events = events_tx.clone();
        let worker = thread::Builder::new()
            .name("ferrite-gpu-worker".into())
            .spawn(move || {
                worker_loop(
                    rx_jobs,
                    worker_service,
                    worker_assets,
                    worker_state,
                    worker_events,
                );
            })
            // Spawn failure leaves `rx_jobs` dropped, so `submit` fails fast with a queue-closed
            // error instead of panicking the caller.
            .ok();

        Self {
            state,
            tx_jobs,
            events_tx,
            worker,
        }
    }

    /// Subscribe to the global [`JobEvent`] broadcast (SSE / WS hubs).
    pub fn subscribe(&self) -> broadcast::Receiver<JobEvent> {
        self.events_tx.subscribe()
    }

    /// Enqueue a job; returns its initial [`JobRecord`] (`Queued`).
    pub fn submit(&self, request: JobRequest) -> Result<JobRecord, ServiceError> {
        let id = uuid::Uuid::new_v4().to_string();
        let cancel = Arc::new(AtomicBool::new(false));
        let record = JobRecord {
            id: id.clone(),
            kind: request.kind(),
            status: JobStatus::Queued,
            created_unix_ms: now_unix_ms(),
            started_unix_ms: None,
            finished_unix_ms: None,
            progress: None,
            shot_id: None,
            asset_sha256: None,
            elapsed_ms: None,
            result: None,
            error: None,
        };
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.records.insert(id.clone(), record.clone());
            st.order.push_back(id.clone());
            st.cancels.insert(id.clone(), Arc::clone(&cancel));
            trim_history(&mut st);
        }
        let _ = self.events_tx.send(JobEvent {
            job_id: id.clone(),
            event_type: "queued",
            status: JobStatus::Queued,
            progress: None,
            shot_id: None,
            asset_sha256: None,
            elapsed_ms: None,
            error: None,
        });
        self.tx_jobs
            .send(QueuedJob {
                id,
                request,
                cancel,
            })
            .map_err(|_| ServiceError::Engine("job queue closed".into()))?;
        Ok(record)
    }

    pub fn get(&self, id: &str) -> Option<JobRecord> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .records
            .get(id)
            .cloned()
    }

    /// Number of jobs currently waiting in the FIFO backlog.
    pub fn queue_depth(&self) -> usize {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.records
            .values()
            .filter(|r| r.status == JobStatus::Queued)
            .count()
    }

    /// Records in insertion order (oldest first), bounded to the latest 128.
    pub fn list(&self) -> Vec<JobRecord> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.order
            .iter()
            .filter_map(|id| st.records.get(id).cloned())
            .collect()
    }

    /// Request cancellation. Queued jobs are marked `Cancelled` immediately; running jobs observe
    /// the flag before execution and inside the denoising progress callback.
    pub fn cancel(&self, id: &str) -> bool {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(record) = st.records.get(id) else {
            return false;
        };
        if record.status.is_terminal() {
            return false;
        }
        let was_queued = record.status == JobStatus::Queued;
        if let Some(flag) = st.cancels.get(id) {
            flag.store(true, Ordering::Release);
        }
        if was_queued {
            if let Some(record) = st.records.get_mut(id) {
                record.status = JobStatus::Cancelled;
                record.finished_unix_ms = Some(now_unix_ms());
            }
            let event = JobEvent {
                job_id: id.to_string(),
                event_type: "cancelled",
                status: JobStatus::Cancelled,
                progress: None,
                shot_id: None,
                asset_sha256: None,
                elapsed_ms: None,
                error: None,
            };
            drop(st);
            let _ = self.events_tx.send(event);
            return true;
        }
        true
    }
}

fn trim_history(st: &mut JobState) {
    while st.order.len() > MAX_HISTORY {
        // Evict the oldest *terminal* job only; never drop Queued/Running records.
        let victim = st
            .order
            .iter()
            .position(|id| st.records.get(id).is_some_and(|r| r.status.is_terminal()));
        let Some(pos) = victim else { break };
        if let Some(id) = st.order.remove(pos) {
            st.records.remove(&id);
            st.cancels.remove(&id);
        }
    }
}

fn worker_loop(
    rx_jobs: std::sync::mpsc::Receiver<QueuedJob>,
    service: Arc<StudioService>,
    assets: Arc<AssetStore>,
    state: Arc<Mutex<JobState>>,
    events_tx: broadcast::Sender<JobEvent>,
) {
    while let Ok(job) = rx_jobs.recv() {
        if job.id.is_empty() {
            // Shutdown marker sent by `Drop`.
            break;
        }
        let started = std::time::Instant::now();
        // Mid-job cancellation point #1: checked BEFORE execution (instant `Cancelled` if queued).
        let cancelled_before = job.cancel.load(Ordering::Acquire);
        let already_cancelled = {
            let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
            let mut already = false;
            if let Some(record) = st.records.get_mut(&job.id) {
                if record.status == JobStatus::Cancelled {
                    // Never resurrect a job `JobManager::cancel` already terminalized
                    // (covers the cancel-race window after `cancelled_before` was sampled).
                    already = true;
                } else if cancelled_before && record.status == JobStatus::Queued {
                    record.status = JobStatus::Cancelled;
                    record.finished_unix_ms = Some(now_unix_ms());
                    already = true;
                } else {
                    record.status = JobStatus::Running;
                    record.started_unix_ms = Some(now_unix_ms());
                }
            }
            already
        };
        if cancelled_before && !already_cancelled {
            emit(
                &events_tx,
                &job.id,
                "cancelled",
                JobStatus::Cancelled,
                None,
                None,
                None,
                None,
                None,
            );
            continue;
        }
        if cancelled_before && already_cancelled {
            // `JobManager::cancel` already marked + announced this job; nothing left to run.
            continue;
        }

        let outcome = execute_job(&service, &assets, &job, &events_tx, &state);
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(record) = st.records.get_mut(&job.id) {
            match outcome {
                Ok(out) => {
                    record.status = JobStatus::Completed;
                    record.shot_id = out.shot_id;
                    record.asset_sha256 = out.asset_sha256;
                    record.result = out.result;
                    record.error = None;
                }
                Err(err) => {
                    let is_cancel = job.cancel.load(Ordering::Acquire)
                        || matches!(err, ServiceError::Cancelled);
                    if is_cancel {
                        record.status = JobStatus::Cancelled;
                        record.error = Some("cancelled".into());
                    } else {
                        record.status = JobStatus::Failed;
                        record.error = Some(err.to_string());
                    }
                }
            }
            record.finished_unix_ms = Some(now_unix_ms());
            record.elapsed_ms = Some(elapsed_ms);
            trim_history(&mut st);
        }
        let (status, event_type, error) = {
            let record = st.records.get(&job.id);
            match record {
                Some(r) if r.status == JobStatus::Completed => {
                    (JobStatus::Completed, "completed", None)
                }
                Some(r) if r.status == JobStatus::Cancelled => {
                    (JobStatus::Cancelled, "cancelled", r.error.clone())
                }
                _ => (
                    JobStatus::Failed,
                    "failed",
                    record.and_then(|r| r.error.clone()),
                ),
            }
        };
        let shot_id = st.records.get(&job.id).and_then(|r| r.shot_id.clone());
        let asset_sha256 = st.records.get(&job.id).and_then(|r| r.asset_sha256.clone());
        drop(st);
        emit(
            &events_tx,
            &job.id,
            event_type,
            status,
            None,
            shot_id.as_deref(),
            asset_sha256.as_deref(),
            error.as_deref(),
            Some(elapsed_ms),
        );
    }
}

struct JobOutcome {
    shot_id: Option<String>,
    asset_sha256: Option<String>,
    result: Option<serde_json::Value>,
}

/// Resolve an uploaded-asset SHA key to its on-disk path and append it as an image ref.
fn push_asset_ref(
    recipe: &mut FerriteRecipe,
    assets: &AssetStore,
    sha: &str,
    forced_name: Option<&str>,
) -> Result<(), ServiceError> {
    let Some(path) = assets.path_of(sha) else {
        return Err(ServiceError::InvalidRequest(format!(
            "unknown asset sha256: {sha}"
        )));
    };
    let name = forced_name
        .map(str::to_string)
        .or_else(|| {
            path.file_stem()
                .and_then(|n| n.to_str())
                .map(str::to_string)
        })
        .unwrap_or_else(|| "ref".to_string());
    recipe.refs.push(RefEntry {
        path: path.to_string_lossy().into_owned(),
        name,
        kind: RefKind::Image,
        weight: 1.0,
    });
    Ok(())
}

fn execute_job(
    service: &StudioService,
    assets: &AssetStore,
    job: &QueuedJob,
    events_tx: &broadcast::Sender<JobEvent>,
    state: &Arc<Mutex<JobState>>,
) -> Result<JobOutcome, ServiceError> {
    match &job.request {
        JobRequest::Generate {
            recipe,
            ref_asset_sha256s,
            mask_asset_sha256,
        } => {
            // Resolve uploaded-asset SHA keys to real on-disk paths the pipeline can read.
            let mut recipe = recipe.clone();
            if !ref_asset_sha256s.is_empty() {
                // Drop browser-only placeholder filenames whose bytes were uploaded via `ref_asset_sha256s`.
                recipe
                    .refs
                    .retain(|r| std::path::Path::new(&r.path).exists());
            }
            for sha in ref_asset_sha256s {
                push_asset_ref(&mut recipe, assets, sha, None)?;
            }
            if let Some(sha) = mask_asset_sha256 {
                let Some(mask_path) = assets.path_of(sha) else {
                    return Err(ServiceError::InvalidRequest(format!(
                        "unknown asset sha256: {sha}"
                    )));
                };
                recipe.mask_path = Some(mask_path.to_string_lossy().into_owned());
            }
            let cancel = Arc::clone(&job.cancel);
            let tx = events_tx.clone();
            let jid = job.id.clone();
            let st = Arc::clone(state);
            let mut cb = move |p: StepProgress| -> bool {
                // Mirror the latest denoise step into the live job record.
                if let Ok(mut st) = st.lock()
                    && let Some(rec) = st.records.get_mut(&jid)
                {
                    rec.progress = Some(p.clone());
                }
                let _ = tx.send(JobEvent {
                    job_id: jid.clone(),
                    event_type: "progress",
                    status: JobStatus::Running,
                    progress: Some(p),
                    shot_id: None,
                    asset_sha256: None,
                    elapsed_ms: None,
                    error: None,
                });
                !cancel.load(Ordering::Acquire)
            };
            let resp = service.generate_with_progress(recipe, Some(&mut cb))?;
            Ok(finish_result(assets, resp)?)
        }
        JobRequest::Upscale {
            request,
            input_asset_sha256,
        } => {
            // Resolve the uploaded input asset SHA to the concrete path the upscaler reads.
            let mut req = request.clone();
            if let Some(sha) = input_asset_sha256 {
                let path = assets.path_of(sha).ok_or_else(|| {
                    ServiceError::InvalidRequest(format!("unknown input asset sha256: {sha}"))
                })?;
                req.input_path = Some(path.to_string_lossy().into_owned());
            }
            let resp = service.upscale_seedvr2(&req)?;
            let shot_id = resp.shot_id.clone();
            let asset_sha256 = store_preview_png(assets, resp.preview_png_b64.as_deref())?;
            Ok(JobOutcome {
                shot_id,
                asset_sha256,
                result: serde_json::to_value(&resp).ok(),
            })
        }
        JobRequest::MinimaxH3 { request } => {
            let resp = service.generate_minimax_h3(request)?;
            Ok(finish_result(assets, resp)?)
        }
        JobRequest::LoraFold { request } => {
            let resp = service.lora_fold(request);
            Ok(JobOutcome {
                shot_id: None,
                asset_sha256: None,
                result: serde_json::to_value(&resp).ok(),
            })
        }
    }
}

fn finish_result(
    assets: &AssetStore,
    resp: ferrite_studio_core::GenerateResponse,
) -> Result<JobOutcome, ServiceError> {
    let shot_id = Some(resp.id.clone());
    let asset_sha256 = store_preview_png(assets, resp.preview_png_b64.as_deref())?;
    Ok(JobOutcome {
        shot_id,
        asset_sha256,
        result: serde_json::to_value(&resp).ok(),
    })
}

fn store_preview_png(
    assets: &AssetStore,
    b64: Option<&str>,
) -> Result<Option<String>, ServiceError> {
    let Some(b64) = b64 else { return Ok(None) };
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .map_err(|e| ServiceError::Engine(format!("base64 preview decode: {e}")))?;
    let meta = assets
        .put(&bytes, "image/png")
        .map_err(|e| ServiceError::Engine(format!("asset store: {e}")))?;
    Ok(Some(meta.sha256))
}

#[allow(clippy::too_many_arguments)]
fn emit(
    tx: &broadcast::Sender<JobEvent>,
    job_id: &str,
    event_type: &'static str,
    status: JobStatus,
    progress: Option<StepProgress>,
    shot_id: Option<&str>,
    asset_sha256: Option<&str>,
    error: Option<&str>,
    elapsed_ms: Option<f64>,
) {
    let _ = tx.send(JobEvent {
        job_id: job_id.to_string(),
        event_type,
        status,
        progress,
        shot_id: shot_id.map(str::to_string),
        asset_sha256: asset_sha256.map(str::to_string),
        elapsed_ms,
        error: error.map(str::to_string),
    });
}
