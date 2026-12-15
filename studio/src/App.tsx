import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  attachLibraryApi,
  batchExportApi,
  bootstrapEmbeddedServer,
  cancelJobApi,
  classifyFileClient,
  classifyFilesApi,
  fetchAssetBlobUrl,
  fetchCapabilities,
  fetchHealthV1,
  fetchModels,
  exportRemoteImageApi,
  fetchShotImageBlobUrl,
  generateShotApi,
  getActiveServerConfig,
  loadTokenizerApi,
  loraDryRunApi,
  loraFoldApi,
  listJobsApi,
  recipeToCleanJson,
  registerModelApi,
  renderDarkroomBinaryApi,
  subscribeJobEvents,
  subscribeTauriDrop,
  submitGenerateJobApi,
  submitUpscaleJobApi,
  triggerDownload,
  uploadAssetApi,
} from './api';
import { DarkroomCanvas, type DarkroomCanvasHandle } from './components/DarkroomCanvas';
import { DropOverlay } from './components/DropOverlay';
import { Filmstrip } from './components/Filmstrip';
import { JobQueueDrawer } from './components/JobQueueDrawer';
import { PromptBar } from './components/PromptBar';
import { RightRail } from './components/RightRail';
import { ServerModal } from './components/ServerModal';
import { TopBar } from './components/TopBar';
import { applyThemeToDocument, formatVramSummary, loadTheme, saveTheme } from './serverStore';
import { buildDarkroomCssFilter, renderGradedImageBlob } from './darkroomCanvas';
import {
  batchExportExt,
  ColorFixMode,
  createDefaultProGrade,
  createDefaultRecipe,
  DEFAULT_MODELS,
  EngineCapabilities,
  ExportFormat,
  FerriteRecipe,
  HistoryShot,
  isDistilledFourStep,
  JobEvent,
  JobRecord,
  ModelDescriptor,
  ProColorGrade,
  ServerConnectionConfig,
  ServerHealthV1,
  StudioMode,
  StudioTheme,
} from './types';

function randomSeed(): number {
  return Math.floor(Math.random() * 2_147_483_647);
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return v !== null && typeof v === 'object' && !Array.isArray(v);
}

function pickFiniteNumber(v: unknown, fallback: number): number {
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

const INITIAL_CAPS: EngineCapabilities = {
  engine_mode: 'offline',
  library_path: null,
  load_error: null,
  searched_paths: [],
  core_dit: false,
  qwen3_te: false,
  vae_ext: false,
  darkroom_fx: false,
  lora_fold: false,
  optical_v4: false,
  samplers: false,
  edit_ops: false,
  alpha_matting: false,
  nvfp4_hw_supported: null,
  resolved_core_kernels: 0,
  total_core_kernels: 34,
  platform_library_name: 'ferrite_dit.dll',
};

export function App() {
  const [recipe, setRecipe] = useState<FerriteRecipe>(createDefaultRecipe);
  const [models, setModels] = useState<ModelDescriptor[]>(DEFAULT_MODELS);
  const [capabilities, setCapabilities] = useState<EngineCapabilities>(INITIAL_CAPS);
  const [seedLocked, setSeedLocked] = useState(false);
  const [isShooting, setIsShooting] = useState(false);
  const [dragVisible, setDragVisible] = useState(false);

  // Wave 4B — theme, server health, job queue & GPU Darkroom preview state.
  const [theme, setTheme] = useState<StudioTheme>(() => loadTheme());
  const [health, setHealth] = useState<ServerHealthV1 | null>(null);
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [serverCfg, setServerCfg] = useState<ServerConnectionConfig>(() => getActiveServerConfig());
  const [serverModalOpen, setServerModalOpen] = useState(false);
  const [queueOpen, setQueueOpen] = useState(false);
  const [controlsOpen, setControlsOpen] = useState(false);
  const [gpuGradedUrl, setGpuGradedUrl] = useState<string | null>(null);
  const [darkroomMs, setDarkroomMs] = useState<number | null>(null);

  // Wave FD-S4 — Pro Color Grading Darkroom state + grade clipboard + batch export busy flag.
  const [proGrade, setProGrade] = useState<ProColorGrade>(() => createDefaultProGrade());
  const [gradeClipboard, setGradeClipboard] = useState<ProColorGrade | null>(null);
  const [batchBusy, setBatchBusy] = useState(false);

  // Lifted 4K–8K Upscale settings shared between App (primary button routing) and RightRail.
  const [upscaleSettings, setUpscaleSettings] = useState<{
    width: number;
    height: number;
    colorFix: ColorFixMode;
  }>({ width: 3840, height: 2160, colorFix: 'wavelet' });

  const [beforeUrl, setBeforeUrl] = useState<string | null>(null);
  const [afterUrl, setAfterUrl] = useState<string | null>(null);
  const [sourceLabel, setSourceLabel] = useState<string | null>(null);
  const [lastElapsedMs, setLastElapsedMs] = useState<number | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [loraStatus, setLoraStatus] = useState<string | null>(null);

  const [shots, setShots] = useState<HistoryShot[]>([]);
  const [activeShotId, setActiveShotId] = useState<string | null>(null);
  // Actual pixel dimensions of the active shot's rendered image, measured from the
  // displayed blob (server shots may differ from the recipe, e.g. server clamps to
  // native 1024x1024). Null when no shot is active → HUD falls back to recipe dims.
  const [activeShotDims, setActiveShotDims] = useState<{ width: number; height: number } | null>(
    null,
  );

  // Expand / Inpaint brush state
  const [maskBrushRadius, setMaskBrushRadius] = useState(44);
  const [maskFeather, setMaskFeather] = useState(50);
  const [maskErase, setMaskErase] = useState(false);
  const [maskClearSignal, setMaskClearSignal] = useState(0);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const lutInputRef = useRef<HTMLInputElement>(null);
  const recipeInputRef = useRef<HTMLInputElement>(null);
  const toastTimer = useRef<number | null>(null);
  const dragDepth = useRef(0);
  const trackedBlobUrls = useRef<Set<string>>(new Set());
  const canvasRef = useRef<DarkroomCanvasHandle>(null);
  const gpuUrlRef = useRef<string | null>(null);
  const jobClosers = useRef<Map<string, () => void>>(new Map());
  const recipeRef = useRef(recipe);
  useEffect(() => {
    recipeRef.current = recipe;
  }, [recipe]);

  const online = capabilities.engine_mode === 'cuda';
  // Wave FD-S4 — the Pro Darkroom renders through the server surface (embedded loopback or remote),
  // so any reachable health endpoint counts as render-capable even when the local engine is offline.
  const serverReachable = online || health !== null;

  // Persist + reflect the active theme on <html data-theme="...">.
  useEffect(() => {
    applyThemeToDocument(theme);
    saveTheme(theme);
  }, [theme]);

  const showToast = useCallback((msg: string, ms = 4200) => {
    setStatusMessage(msg);
    if (toastTimer.current !== null) window.clearTimeout(toastTimer.current);
    toastTimer.current = window.setTimeout(() => {
      toastTimer.current = null;
      setStatusMessage(null);
    }, ms);
  }, []);

  // Reclaim any tracked `blob:` URL no longer referenced by canvas, filmstrip, or recipe refs.
  useEffect(() => {
    const active = new Set<string>();
    if (beforeUrl) active.add(beforeUrl);
    if (afterUrl) active.add(afterUrl);
    for (const r of recipe.refs) {
      if (r.previewUrl) active.add(r.previewUrl);
    }
    for (const shot of shots) {
      if (shot.beforeUrl) active.add(shot.beforeUrl);
      if (shot.afterUrl) active.add(shot.afterUrl);
      for (const r of shot.recipe.refs) {
        if (r.previewUrl) active.add(r.previewUrl);
      }
    }
    for (const url of Array.from(trackedBlobUrls.current)) {
      if (!active.has(url)) {
        URL.revokeObjectURL(url);
        trackedBlobUrls.current.delete(url);
      }
    }
  }, [beforeUrl, afterUrl, shots, recipe.refs]);

  // Revoke all remaining `blob:` URLs, close SSE streams & cancel pending toast timer on unmount.
  useEffect(() => {
    const blobs = trackedBlobUrls.current;
    const closers = jobClosers.current;
    return () => {
      if (toastTimer.current !== null) {
        window.clearTimeout(toastTimer.current);
        toastTimer.current = null;
      }
      for (const close of closers.values()) close();
      closers.clear();
      if (gpuUrlRef.current) {
        URL.revokeObjectURL(gpuUrlRef.current);
        gpuUrlRef.current = null;
      }
      for (const url of Array.from(blobs)) {
        URL.revokeObjectURL(url);
      }
      blobs.clear();
    };
  }, []);

  // Probe live Tauri IPC / local HTTP API on mount.
  useEffect(() => {
    let cancelled = false;
    void fetchCapabilities()
      .then((caps) => {
        if (!cancelled) setCapabilities(caps);
      })
      .catch(() => {});
    void fetchModels()
      .then((list) => {
        if (!cancelled) setModels(list);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  // Refresh server health (VRAM summary, queue depth) on mount and after reconnects.
  const refreshHealth = useCallback(() => {
    void fetchHealthV1()
      .then((h) => setHealth(h))
      .catch(() => setHealth(null));
  }, []);
  useEffect(() => {
    refreshHealth();
  }, [refreshHealth, online]);

  // Real GPU Darkroom preview: when online AND the active shot has a server shotId,
  // debounce (~90ms) slider/stock/beauty/optical/LUT changes into renderDarkroomBinaryApi.
  // Offline or local dropped images fall back to the CSS-filter preview in DarkroomCanvas.
  const activeShot = shots.find((s) => s.id === activeShotId) ?? null;
  const serverShotId = activeShot?.shotId ?? null;

  // Measure the active shot's real (width, height) from its rendered image so the
  // EXIF HUD reflects the actual shot instead of a stale recipe preset.
  const dimsKeyRef = useRef<string | null>(null);
  useEffect(() => {
    const src = gpuGradedUrl ?? afterUrl ?? beforeUrl;
    const key = activeShot ? `${activeShot.id}|${afterUrl}|${beforeUrl}` : null;
    // Clear stale measured dims whenever the active shot or its source changes,
    // so old dimensions never linger while a new image loads or fails.
    if (dimsKeyRef.current !== key) {
      dimsKeyRef.current = key;
      setActiveShotDims(null);
    }
    if (!activeShot || !src) return;
    let cancelled = false;
    const img = new Image();
    img.onload = () => {
      if (cancelled) return;
      const w = img.naturalWidth;
      const h = img.naturalHeight;
      if (Number.isFinite(w) && Number.isFinite(h) && w > 0 && h > 0) {
        setActiveShotDims({ width: w, height: h });
      } else {
        setActiveShotDims(null);
      }
    };
    img.onerror = () => {
      if (!cancelled) setActiveShotDims(null);
    };
    img.src = src;
    return () => {
      cancelled = true;
      img.onload = null;
      img.onerror = null;
    };
  }, [activeShot, gpuGradedUrl, afterUrl, beforeUrl]);

  // Recipe handed to the canvas/HUD: active shot's real dims when available,
  // otherwise the live recipe (initial preset stays cleanly in sync with TopBar).
  const canvasRecipe = useMemo(
    () =>
      activeShotDims
        ? { ...recipe, width: activeShotDims.width, height: activeShotDims.height }
        : recipe,
    [recipe, activeShotDims],
  );
  useEffect(() => {
    if (!online || !serverShotId) {
      if (gpuUrlRef.current) {
        URL.revokeObjectURL(gpuUrlRef.current);
        gpuUrlRef.current = null;
      }
      setGpuGradedUrl(null);
      setDarkroomMs(null);
      return;
    }
    const ctrl = new AbortController();
    const id = window.setTimeout(() => {
      renderDarkroomBinaryApi(
        serverShotId,
        {
          sliders: recipe.sliders,
          film_stock: recipe.film_stock,
          beauty_preset: recipe.beauty_preset,
          optical_preset: recipe.optical_preset,
          pop_strength: recipe.pop_strength,
          lut_cube: recipe.lut_cube,
          lut_strength: 1.0,
        },
        'webp',
        ctrl.signal,
      )
        .then(({ blob, elapsedMs }) => {
          if (ctrl.signal.aborted) return;
          const url = URL.createObjectURL(blob);
          if (gpuUrlRef.current) URL.revokeObjectURL(gpuUrlRef.current);
          gpuUrlRef.current = url;
          setGpuGradedUrl(url);
          setDarkroomMs(elapsedMs);
        })
        .catch(() => {});
    }, 90);
    return () => {
      window.clearTimeout(id);
      ctrl.abort();
    };
  }, [
    online,
    serverShotId,
    recipe.sliders,
    recipe.film_stock,
    recipe.beauty_preset,
    recipe.optical_preset,
    recipe.pop_strength,
    recipe.lut_cube,
  ]);

  // Load a completed job's output image into the Before/After canvas + Filmstrip.
  const loadJobResult = useCallback(
    async (jobRec: JobRecord) => {
      try {
        let url: string | null = null;
        if (jobRec.shot_id) url = await fetchShotImageBlobUrl(jobRec.shot_id, 'png');
        else if (jobRec.asset_sha256) url = await fetchAssetBlobUrl(jobRec.asset_sha256);
        if (!url) return;
        trackedBlobUrls.current.add(url);
        const cur = recipeRef.current;
        setBeforeUrl(url);
        setAfterUrl(url);
        setSourceLabel(cur.model);
        setLastElapsedMs(jobRec.elapsed_ms);
        const entry: HistoryShot = {
          id: jobRec.id,
          timestamp: new Date().toLocaleTimeString(),
          recipe: { ...cur },
          beforeUrl: url,
          afterUrl: url,
          sourceLabel: cur.model,
          engineMode: 'cuda',
          elapsedMs: jobRec.elapsed_ms,
          note: 'Server render',
          shotId: jobRec.shot_id,
          assetSha256: jobRec.asset_sha256,
        };
        setShots((prev) => [entry, ...prev].slice(0, 12));
        setActiveShotId(entry.id);
        refreshHealth();
        showToast('Render complete.');
      } catch (err) {
        showToast(`Failed to load result: ${err instanceof Error ? err.message : String(err)}`);
      }
    },
    [refreshHealth, showToast],
  );

  // Apply one SSE event to the jobs list; load completed results into the canvas.
  const applyJobEvent = useCallback(
    (job: JobRecord, ev: JobEvent) => {
      setJobs((prev) =>
        prev.map((j) =>
          j.id === ev.job_id
            ? {
                ...j,
                status: ev.status,
                progress: ev.progress ?? j.progress,
                shot_id: ev.shot_id ?? j.shot_id,
                asset_sha256: ev.asset_sha256 ?? j.asset_sha256,
                elapsed_ms: ev.elapsed_ms ?? j.elapsed_ms,
                error: ev.error,
              }
            : j,
        ),
      );
      if (ev.status === 'completed') {
        void loadJobResult({
          ...job,
          status: 'completed',
          shot_id: ev.shot_id ?? job.shot_id,
          asset_sha256: ev.asset_sha256 ?? job.asset_sha256,
          elapsed_ms: ev.elapsed_ms ?? job.elapsed_ms,
        });
      }
      // Terminal state: close + drop the SSE subscription so jobClosers never leak.
      if (
        ev.status === 'completed' ||
        ev.status === 'failed' ||
        ev.status === 'cancelled'
      ) {
        const closer = jobClosers.current.get(ev.job_id);
        if (closer) closer();
        jobClosers.current.delete(ev.job_id);
      }
    },
    [loadJobResult],
  );

  // Subscribe SSE for a job (idempotent per id) so live progress reaches the drawer.
  const subscribeJob = useCallback(
    (job: JobRecord) => {
      if (jobClosers.current.has(job.id)) return;
      const close = subscribeJobEvents(
        job.id,
        (ev) => applyJobEvent(job, ev),
        () => {},
      );
      jobClosers.current.set(job.id, close);
    },
    [applyJobEvent],
  );

  // Track a submitted job: live SSE progress into the queue drawer + canvas badge.
  const trackJob = useCallback(
    (job: JobRecord) => {
      setJobs((prev) => [job, ...prev.filter((j) => j.id !== job.id)].slice(0, 24));
      subscribeJob(job);
    },
    [subscribeJob],
  );

  // Hydrate the queue from the server on mount & reconnect so active jobs stay tracked.
  const refreshJobs = useCallback(() => {
    if (!online) return;
    void listJobsApi()
      .then((list) => {
        setJobs(list.slice(0, 24));
        for (const j of list) {
          if (j.status === 'queued' || j.status === 'running') subscribeJob(j);
        }
      })
      .catch(() => {});
  }, [online, subscribeJob]);
  useEffect(() => {
    refreshJobs();
  }, [refreshJobs]);

  // Wave FD-S4 — automatic Tauri embedded loopback server bootstrap: activate the embedded
  // 127.0.0.1 URL + per-launch Bearer token so every /v1/* call shares the desktop engine state.
  useEffect(() => {
    void bootstrapEmbeddedServer().then((info) => {
      if (!info) return;
      setServerCfg(getActiveServerConfig());
      refreshHealth();
      refreshJobs();
    });
  }, [refreshHealth, refreshJobs]);

  const handleCancelJob = useCallback((id: string) => {
    void cancelJobApi(id)
      .then((j) => setJobs((prev) => prev.map((x) => (x.id === j.id ? j : x))))
      .catch(() => {});
  }, []);

  const handleOpenJob = useCallback(
    (job: JobRecord) => {
      setQueueOpen(false);
      void loadJobResult(job);
    },
    [loadJobResult],
  );

  const handleConnected = useCallback(() => {
    setServerCfg(getActiveServerConfig());
    void fetchCapabilities()
      .then(setCapabilities)
      .catch(() => {});
    void fetchModels()
      .then(setModels)
      .catch(() => {});
    refreshHealth();
    refreshJobs();
    showToast('Connected to server.');
  }, [refreshHealth, refreshJobs, showToast]);

  const handleFreeVram = useCallback(() => {
    refreshHealth();
  }, [refreshHealth]);

  // Apply classified file paths (from Tauri native drop events where real OS paths are provided).
  const ingestOsPaths = useCallback(
    async (paths: string[]) => {
      if (paths.length === 0) return;
      let items;
      try {
        items = await classifyFilesApi(paths);
      } catch (err) {
        showToast(
          `Failed to classify dropped files: ${err instanceof Error ? err.message : String(err)}`,
        );
        return;
      }
      const summary: string[] = [];

      for (const item of items) {
        switch (item.kind) {
          case 'engine_library': {
            const caps = await attachLibraryApi(item.path);
            setCapabilities(caps);
            summary.push(
              caps.engine_mode === 'cuda'
                ? `Attached ${item.file_name} (CUDA Ready)`
                : `Failed to load ${item.file_name}: ${caps.load_error ?? 'check CUDA runtime'}`,
            );
            break;
          }
          case 'tokenizer': {
            const mode = await loadTokenizerApi(item.path).catch((err) =>
              `error: ${err instanceof Error ? err.message : String(err)}`,
            );
            summary.push(`Tokenizer ${item.file_name} (${mode})`);
            break;
          }
          case 'model_checkpoint': {
            try {
              const updated = await registerModelApi(recipe.model, item.path);
              setModels(updated);
              summary.push(`Registered model ${item.file_name}`);
            } catch (err) {
              summary.push(
                `Failed to register ${item.file_name}: ${err instanceof Error ? err.message : String(err)}`,
              );
            }
            break;
          }
          case 'lora_adapter': {
            const cleanName = item.file_name.replace(/\.safetensors$/i, '');
            setRecipe((prev) => ({
              ...prev,
              loras: [
                ...prev.loras.filter((l) => l.path !== item.path),
                { path: item.path, name: cleanName, strength: 0.7, folded: false },
              ],
            }));
            summary.push(`Added LoRA ${cleanName}`);
            break;
          }
          case 'ref_kv_bank': {
            setRecipe((prev) => ({
              ...prev,
              mode: prev.mode === 'create' ? 'edit_ref' : prev.mode,
              refs: [
                ...prev.refs.filter((r) => r.path !== item.path),
                { path: item.path, name: item.file_name, kind: 'fdit_kv', weight: 1.0 },
              ],
            }));
            summary.push(`Pinned .fditkv ${item.file_name}`);
            break;
          }
          case 'lut_cube': {
            setRecipe((prev) => ({ ...prev, lut_cube: item.path }));
            summary.push(`Loaded LUT ${item.file_name}`);
            break;
          }
          case 'image_reference': {
            setRecipe((prev) => ({
              ...prev,
              refs: [
                ...prev.refs.filter((r) => r.path !== item.path),
                { path: item.path, name: item.file_name, kind: 'image', weight: 1.0 },
              ],
            }));
            summary.push(`Added image ref ${item.file_name}`);
            break;
          }
          case 'text_encoder':
          case 'vae_checkpoint': {
            summary.push(`Detected ${item.detail}: ${item.file_name}`);
            break;
          }
          case 'recipe': {
            summary.push(`Detected recipe ${item.file_name} (use Import for browser reads)`);
            break;
          }
          default:
            summary.push(`Unsupported file: ${item.file_name}`);
        }
      }
      if (summary.length) showToast(summary.join(' · '));
    },
    [recipe.model, showToast],
  );

  // Subscribe to Tauri v2 native window drag-drop events when inside desktop shell.
  useEffect(() => {
    let cancelled = false;
    let unlisten: (() => void) | null = null;
    void subscribeTauriDrop(
      () => setDragVisible(true),
      () => setDragVisible(false),
      (paths) => {
        void ingestOsPaths(paths).catch((err) =>
          showToast(`Drop failed: ${err instanceof Error ? err.message : String(err)}`),
        );
      },
    )
      .then((fn) => {
        if (cancelled) {
          fn?.();
        } else {
          unlisten = fn;
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
      if (unlisten) {
        unlisten();
        unlisten = null;
      }
    };
  }, [ingestOsPaths, showToast]);

  // Handle browser FileList (HTML5 drag-and-drop or hidden <input type="file">).
  const ingestBrowserFiles = useCallback(
    async (fileList: FileList | File[]) => {
      const files = Array.from(fileList);
      if (files.length === 0) return;
      const summary: string[] = [];

      for (const file of files) {
        const cls = classifyFileClient(file.name);
        if (cls.kind === 'recipe') {
          try {
            const raw: unknown = JSON.parse(await file.text());
            if (!isPlainObject(raw)) {
              throw new Error('recipe root must be a JSON object');
            }
            const parsed = raw as Partial<FerriteRecipe>;
            if (typeof parsed.schema_version !== 'number' || typeof parsed.model !== 'string' || !parsed.model.trim()) {
              throw new Error('missing schema_version or model');
            }
            if (parsed.loras !== undefined && !Array.isArray(parsed.loras)) {
              throw new Error('loras must be an array');
            }
            if (parsed.refs !== undefined && !Array.isArray(parsed.refs)) {
              throw new Error('refs must be an array');
            }
            const defaults = createDefaultRecipe();
            const parsedSliders: Record<string, unknown> = isPlainObject(parsed.sliders)
              ? parsed.sliders
              : {};
            const parsedAdvanced: Record<string, unknown> = isPlainObject(parsed.advanced)
              ? parsed.advanced
              : {};
            const parsedMatting: Record<string, unknown> = isPlainObject(
              parsedAdvanced.matting,
            )
              ? parsedAdvanced.matting
              : {};
            const next: FerriteRecipe = {
              ...defaults,
              ...parsed,
              schema_version: pickFiniteNumber(parsed.schema_version, defaults.schema_version),
              seed: pickFiniteNumber(parsed.seed, defaults.seed),
              width: pickFiniteNumber(parsed.width, defaults.width),
              height: pickFiniteNumber(parsed.height, defaults.height),
              steps: pickFiniteNumber(parsed.steps, defaults.steps),
              denoise: pickFiniteNumber(parsed.denoise, defaults.denoise),
              pop_strength: pickFiniteNumber(parsed.pop_strength, defaults.pop_strength),
              loras: Array.isArray(parsed.loras) ? parsed.loras : defaults.loras,
              refs: Array.isArray(parsed.refs) ? parsed.refs : defaults.refs,
              sliders: {
                ...defaults.sliders,
                ...parsedSliders,
                texture: pickFiniteNumber(parsedSliders.texture, defaults.sliders.texture),
                atmosphere: pickFiniteNumber(
                  parsedSliders.atmosphere,
                  defaults.sliders.atmosphere,
                ),
                film_grade: pickFiniteNumber(parsedSliders.film_grade, defaults.sliders.film_grade),
              },
              advanced: {
                ...defaults.advanced,
                ...parsedAdvanced,
                untwist: pickFiniteNumber(parsedAdvanced.untwist, defaults.advanced.untwist),
                detail_daemon: pickFiniteNumber(
                  parsedAdvanced.detail_daemon,
                  defaults.advanced.detail_daemon,
                ),
                noise_color_strength: pickFiniteNumber(
                  parsedAdvanced.noise_color_strength,
                  defaults.advanced.noise_color_strength,
                ),
                matting: {
                  ...defaults.advanced.matting,
                  ...parsedMatting,
                  guided_radius: pickFiniteNumber(
                    parsedMatting.guided_radius,
                    defaults.advanced.matting.guided_radius,
                  ),
                  guided_eps: pickFiniteNumber(
                    parsedMatting.guided_eps,
                    defaults.advanced.matting.guided_eps,
                  ),
                },
              },
            };
            if (isDistilledFourStep(next.steps)) {
              next.advanced = {
                ...next.advanced,
                sampler:
                  next.advanced.sampler === 'res_2s' ? 'euler' : next.advanced.sampler,
                guidance: 'standard',
              };
            }
            setRecipe(next);
            summary.push(`Restored recipe ${file.name}`);
          } catch (err) {
            summary.push(
              `Invalid recipe ${file.name}: ${err instanceof Error ? err.message : String(err)}`,
            );
          }
        } else if (cls.kind === 'image_reference') {
          if (file.name.toLowerCase().endsWith('.exr')) {
            setRecipe((prev) => ({
              ...prev,
              refs: [
                ...prev.refs,
                { path: file.name, name: file.name, kind: 'image', weight: 1.0 },
              ],
            }));
            summary.push(`Registered OpenEXR ${file.name} (attach DLL for 16-bit view)`);
          } else {
            const url = URL.createObjectURL(file);
            trackedBlobUrls.current.add(url);
            setBeforeUrl(url);
            setAfterUrl(url);
            setSourceLabel(file.name);
            setLastElapsedMs(null);
            const shot: HistoryShot = {
              id: `img-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`,
              timestamp: new Date().toLocaleTimeString(),
              recipe: { ...recipe },
              beforeUrl: url,
              afterUrl: url,
              sourceLabel: file.name,
              engineMode: capabilities.engine_mode,
              elapsedMs: null,
              note: 'Loaded source image',
            };
            setShots((prev) => [shot, ...prev].slice(0, 12));
            setActiveShotId(shot.id);
            if (recipe.mode === 'edit_ref') {
              setRecipe((prev) => ({
                ...prev,
                refs: [
                  ...prev.refs,
                  { path: file.name, name: file.name, kind: 'image', weight: 1.0, previewUrl: url },
                ],
              }));
            }
            summary.push(`Loaded ${file.name} into Darkroom viewer`);
          }
        } else if (cls.kind === 'lut_cube') {
          setRecipe((prev) => ({ ...prev, lut_cube: file.name }));
          summary.push(`Attached LUT ${file.name}`);
        } else if (cls.kind === 'lora_adapter') {
          const cleanName = file.name.replace(/\.safetensors$/i, '');
          setRecipe((prev) => ({
            ...prev,
            loras: [
              ...prev.loras,
              { path: file.name, name: cleanName, strength: 0.7, folded: false },
            ],
          }));
          summary.push(`Added LoRA ${cleanName}`);
        } else if (cls.kind === 'ref_kv_bank') {
          setRecipe((prev) => ({
            ...prev,
            mode: prev.mode === 'create' ? 'edit_ref' : prev.mode,
            refs: [
              ...prev.refs,
              { path: file.name, name: file.name, kind: 'fdit_kv', weight: 1.0 },
            ],
          }));
          summary.push(`Pinned .fditkv ${file.name}`);
        } else if (cls.kind === 'model_checkpoint') {
          setModels((prev) =>
            prev.map((m) =>
              m.id === recipe.model ? { ...m, local_path: file.name, registered: true } : m,
            ),
          );
          summary.push(`Registered checkpoint ${file.name}`);
        } else if (cls.kind === 'engine_library') {
          summary.push(`Run desktop shell to attach native ${file.name}`);
        } else if (cls.kind === 'tokenizer') {
          summary.push(`Selected tokenizer ${file.name}`);
        } else {
          summary.push(`Unsupported file: ${file.name}`);
        }
      }
      if (summary.length) showToast(summary.join(' · '));
    },
    [capabilities.engine_mode, recipe, showToast],
  );

  // Window-wide HTML5 drag-and-drop listeners (works seamlessly in Vite browser preview).
  useEffect(() => {
    const onDragEnter = (e: DragEvent) => {
      if (!e.dataTransfer?.types.includes('Files')) return;
      e.preventDefault();
      dragDepth.current += 1;
      setDragVisible(true);
    };
    const onDragOver = (e: DragEvent) => {
      if (!e.dataTransfer?.types.includes('Files')) return;
      e.preventDefault();
    };
    const onDragLeave = (e: DragEvent) => {
      e.preventDefault();
      dragDepth.current = Math.max(0, dragDepth.current - 1);
      if (dragDepth.current === 0) setDragVisible(false);
    };
    const onDrop = (e: DragEvent) => {
      e.preventDefault();
      dragDepth.current = 0;
      setDragVisible(false);
      if (e.dataTransfer?.files?.length) {
        void ingestBrowserFiles(e.dataTransfer.files);
      }
    };
    window.addEventListener('dragenter', onDragEnter);
    window.addEventListener('dragover', onDragOver);
    window.addEventListener('dragleave', onDragLeave);
    window.addEventListener('drop', onDrop);
    return () => {
      window.removeEventListener('dragenter', onDragEnter);
      window.removeEventListener('dragover', onDragOver);
      window.removeEventListener('dragleave', onDragLeave);
      window.removeEventListener('drop', onDrop);
    };
  }, [ingestBrowserFiles]);

  const handleModeChange = (mode: StudioMode) => {
    setRecipe((prev) => {
      const next = { ...prev, mode };
      if (mode === 'expand_inpaint' && prev.denoise === 1.0) {
        next.denoise = 0.85;
      } else if (mode === 'create') {
        next.denoise = 1.0;
      }
      return next;
    });
  };

  const handleModelChange = (modelId: string) => {
    const found = models.find((m) => m.id === modelId);
    setRecipe((prev) => {
      const nextSteps = found?.default_steps ?? prev.steps;
      const distilled = isDistilledFourStep(nextSteps);
      const minPx = found?.min_recommended_px ?? null;
      const needsMinBump = minPx !== null && prev.width * prev.height < minPx;
      const nextWidth = needsMinBump ? (found?.default_width ?? 2048) : prev.width;
      const nextHeight = needsMinBump ? (found?.default_height ?? 2048) : prev.height;
      return {
        ...prev,
        model: modelId,
        quant: found?.default_quant ?? prev.quant,
        steps: nextSteps,
        width: nextWidth,
        height: nextHeight,
        advanced: {
          ...prev.advanced,
          dype:
            modelId === 'minimax-h3' ||
            ((modelId === 'flux3' || modelId.includes('flux3')) &&
              Math.max(nextWidth, nextHeight) <= 2560)
              ? false
              : prev.advanced.dype,
          sampler:
            distilled && (prev.advanced.sampler === 'res_2s' || prev.advanced.sampler === 'heun_pp')
              ? 'euler'
              : prev.advanced.sampler,
          guidance: distilled ? 'standard' : prev.advanced.guidance,
        },
      };
    });
  };

  const handleShoot = async () => {
    // In Upscale mode the primary button routes to the dedicated upscale job path.
    if (recipe.mode === 'upscale') {
      void handleUpscale({
        targetWidth: upscaleSettings.width,
        targetHeight: upscaleSettings.height,
        colorFix: upscaleSettings.colorFix,
      });
      return;
    }
    const nextSeed = seedLocked ? recipe.seed : randomSeed();
    const shotRecipe: FerriteRecipe = { ...recipe, seed: nextSeed };
    setRecipe(shotRecipe);
    setIsShooting(true);
    try {
      // Online CUDA engine: submit a real /v1/jobs job with uploaded refs + painted mask.
      if (online) {
        try {
          const refShas: string[] = [];
          const keptRefs: typeof shotRecipe.refs = [];
          for (const r of shotRecipe.refs) {
            if (r.kind === 'image' && r.previewUrl?.startsWith('blob:')) {
              const blob = await fetch(r.previewUrl).then((x) => x.blob());
              const meta = await uploadAssetApi(blob);
              refShas.push(meta.sha256);
            } else {
              keptRefs.push(r);
            }
          }
          let maskSha: string | null = null;
          if (shotRecipe.mode === 'expand_inpaint') {
            const mblob = (await canvasRef.current?.exportMaskPngBlob()) ?? null;
            if (mblob) {
              const m = await uploadAssetApi(mblob, 'image/png');
              maskSha = m.sha256;
            }
          }
          const job = await submitGenerateJobApi(
            { ...shotRecipe, refs: keptRefs },
            {
              refAssetSha256s: refShas,
              maskAssetSha256: maskSha,
            },
          );
          trackJob(job);
          showToast('Queued on server — watch the Queue drawer for progress.');
          return;
        } catch (err) {
          showToast(`Server job failed (${err instanceof Error ? err.message : String(err)}) — using local engine.`);
        }
      }
      // Fallback: legacy Tauri IPC / local HTTP generate endpoint.
      const res = await generateShotApi(shotRecipe);
      setLastElapsedMs(res.elapsed_ms);
      const entry: HistoryShot = {
        id: res.id,
        timestamp: new Date().toLocaleTimeString(),
        recipe: shotRecipe,
        beforeUrl,
        afterUrl,
        sourceLabel: shotRecipe.model,
        engineMode: res.engine_mode,
        elapsedMs: res.elapsed_ms,
        note: res.message,
      };
      setShots((prev) => [entry, ...prev].slice(0, 12));
      setActiveShotId(entry.id);
      showToast(res.message, 5000);
    } catch (err) {
      showToast(`Shoot failed: ${(err as Error).message}`, 5000);
    } finally {
      setIsShooting(false);
    }
  };

  // Dedicated 4K–8K Upscale panel action (RightRail, upscale mode).
  const handleUpscale = async (opts: {
    targetWidth: number;
    targetHeight: number;
    colorFix: ColorFixMode;
  }) => {
    if (!online) {
      showToast('Upscale requires a connected server.');
      return;
    }
    setIsShooting(true);
    try {
      const shot = shots.find((s) => s.id === activeShotId) ?? null;
      let inputSha: string | null = shot?.assetSha256 ?? null;
      if (!inputSha) {
        const src = afterUrl ?? beforeUrl;
        if (!src) {
          showToast('Load or generate an image before upscaling.');
          return;
        }
        const blob = await fetch(src).then((x) => x.blob());
        const meta = await uploadAssetApi(blob);
        inputSha = meta.sha256;
      }
      const job = await submitUpscaleJobApi({
        shot_id: shot?.shotId ?? null,
        input_asset_sha256: inputSha,
        target_width: opts.targetWidth,
        target_height: opts.targetHeight,
        color_fix: opts.colorFix,
        seed: recipe.seed,
      });
      trackJob(job);
      showToast('Upscale queued — watch the Queue drawer for progress.');
    } catch (err) {
      showToast(`Upscale failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setIsShooting(false);
    }
  };

  const handleExport = async (format: ExportFormat) => {
    const stem = `ferrite_${recipe.model}_s${recipe.seed}`;
    if (format === 'recipe_json') {
      triggerDownload(`${stem}.ferrite.json`, recipeToCleanJson(recipe), 'application/json');
      showToast(`Exported ${stem}.ferrite.json`);
      return;
    }
    // Online: export through the server (real GPU grading incl. 16-bit EXR).
    if (online) {
      const shot = shots.find((s) => s.id === activeShotId) ?? null;
      try {
        const res = await exportRemoteImageApi({
          shot_id: shot?.shotId ?? null,
          format,
          recipe,
          download: true,
        });
        if (res.blob) {
          triggerDownload(
            res.filename ?? `${stem}.${format === 'exr16' ? 'exr' : format === 'jpg95' || format === 'jpg100' ? 'jpg' : 'png'}`,
            res.blob,
            res.blob.type || 'application/octet-stream',
          );
          showToast(res.message || `Exported ${res.filename ?? stem}.`);
        } else {
          showToast(res.message || 'Export failed.');
        }
        return;
      } catch (err) {
        showToast(`Export failed: ${err instanceof Error ? err.message : String(err)}`);
        return;
      }
    }
    if (format === 'exr16') {
      showToast('16-bit OpenEXR export requires a connected server with Darkroom FX.');
      return;
    }
    const src = afterUrl ?? beforeUrl;
    if (!src) {
      showToast('Load or generate an image before exporting.');
      return;
    }
    try {
      const { filter } = buildDarkroomCssFilter(
        recipe.sliders,
        recipe.film_stock,
        recipe.beauty_preset,
        recipe.optical_preset,
        recipe.pop_strength,
      );
      const blob = await renderGradedImageBlob(src, filter, format);
      const ext = format === 'png8' ? 'png' : 'jpg';
      triggerDownload(`${stem}.${ext}`, blob, blob.type);
      showToast(`Exported ${stem}.${ext}`);
    } catch (err) {
      showToast(`Export failed: ${(err as Error).message}`);
    }
  };

  // Wave FD-S4 — Batch export every server-backed shot through POST /v1/batch/export.
  const handleBatchExport = async (format: ExportFormat) => {
    const targets = shots.filter((s) => s.shotId);
    if (targets.length === 0) {
      showToast('Batch export requires server-backed shots.');
      return;
    }
    setBatchBusy(true);
    try {
      const ext = batchExportExt(format);
      const items = targets.map((s, i) => ({
        shot_id: s.shotId as string,
        out_path: `ferrite_batch_${String(i + 1).padStart(3, '0')}_s${s.recipe.seed}.${ext}`,
        format,
        grade: s.grade ?? proGrade,
      }));
      const res = await batchExportApi(items);
      showToast(
        `Batch export complete — ${res.succeeded}/${res.total} succeeded${res.failed > 0 ? `, ${res.failed} failed` : ''}.`,
      );
    } catch (err) {
      showToast(`Batch export failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setBatchBusy(false);
    }
  };

  const handleCopyGrade = () => {
    const active = shots.find((s) => s.id === activeShotId) ?? null;
    setGradeClipboard(active?.grade ?? proGrade);
    showToast('Pro Color Grade copied to clipboard.');
  };

  const handlePasteGrade = (shot: HistoryShot) => {
    if (!gradeClipboard) return;
    setShots((prev) => prev.map((s) => (s.id === shot.id ? { ...s, grade: gradeClipboard } : s)));
    setProGrade(gradeClipboard);
    showToast('Pro Color Grade pasted onto the active shot.');
  };

  const handleSyncGradeAll = () => {
    if (!gradeClipboard) return;
    setShots((prev) => prev.map((s) => (s.shotId ? { ...s, grade: gradeClipboard } : s)));
    showToast('Pro Color Grade synced across all server-backed shots.');
  };

  const handleLoraDryRun = async () => {
    const baseModel = models.find((m) => m.id === recipe.model);
    if (!baseModel?.local_path) {
      setLoraStatus('Drop a base .safetensors checkpoint first to run compatibility check.');
      return;
    }
    try {
      const res = await loraDryRunApi(
        baseModel.local_path,
        recipe.loras.map((l) => ({ path: l.path, strength: l.strength })),
      );
      setLoraStatus(res.message);
    } catch (err) {
      setLoraStatus(
        `Compatibility check failed: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  };

  const handleLoraFold = async () => {
    const baseModel = models.find((m) => m.id === recipe.model);
    if (!baseModel?.local_path) {
      setLoraStatus('Drop a base .safetensors checkpoint first to fold ConvRot LoRA.');
      return;
    }
    const outPath = /\.safetensors$/i.test(baseModel.local_path)
      ? baseModel.local_path.replace(/\.safetensors$/i, '_folded.safetensors')
      : `${baseModel.local_path}_folded.safetensors`;
    try {
      const res = await loraFoldApi(
        baseModel.local_path,
        recipe.loras.map((l) => ({ path: l.path, strength: l.strength })),
        outPath,
      );
      setLoraStatus(res.message);
      if (res.ok) {
        setRecipe((prev) => ({
          ...prev,
          loras: prev.loras.map((l) => ({ ...l, folded: true })),
        }));
      }
    } catch (err) {
      setLoraStatus(`LoRA fold failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  return (
    <div className="studio-shell">
      <TopBar
        recipe={recipe}
        models={models}
        capabilities={capabilities}
        hasImage={Boolean(beforeUrl || afterUrl)}
        theme={theme}
        serverLabel={serverCfg.mode === 'local' ? 'Local' : 'Remote'}
        vramSummary={online ? formatVramSummary(health?.vram ?? null) : null}
        queueCount={jobs.filter((j) => j.status === 'queued' || j.status === 'running').length}
        queueStepBadge={
          (() => {
            const running = jobs.find((j) => j.status === 'running');
            return running?.progress
              ? `${running.progress.step}/${running.progress.total_steps}`
              : null;
          })()
        }
        onToggleTheme={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
        onOpenServerModal={() => setServerModalOpen(true)}
        onOpenQueue={() => setQueueOpen(true)}
        onToggleControls={() => setControlsOpen((v) => !v)}
        onModeChange={handleModeChange}
        onModelChange={handleModelChange}
        onResolutionChange={(width, height, enableDype) =>
          setRecipe((prev) => ({
            ...prev,
            width,
            height,
            advanced:
              enableDype !== undefined ? { ...prev.advanced, dype: enableDype } : prev.advanced,
          }))
        }
        onExport={(fmt) => void handleExport(fmt)}
        onImportRecipeClick={() => recipeInputRef.current?.click()}
      />

      <main className="studio-body">
        <div className="center-column">
          <DarkroomCanvas
            ref={canvasRef}
            recipe={canvasRecipe}
            beforeUrl={beforeUrl}
            afterUrl={afterUrl}
            sourceLabel={sourceLabel}
            engineMode={capabilities.engine_mode}
            lastElapsedMs={lastElapsedMs}
            statusMessage={statusMessage}
            isShooting={isShooting}
            maskBrushRadius={maskBrushRadius}
            maskFeather={maskFeather}
            maskErase={maskErase}
            maskClearSignal={maskClearSignal}
            isGpuGraded={Boolean(gpuGradedUrl)}
            gpuGradedUrl={gpuGradedUrl}
            darkroomMs={darkroomMs}
            onOpenFilePicker={() => fileInputRef.current?.click()}
          />

          <div className="bottom-deck">
            <Filmstrip
              shots={shots}
              activeId={activeShotId}
              onSelect={(shot) => {
                setActiveShotId(shot.id);
                setRecipe(shot.recipe);
                setBeforeUrl(shot.beforeUrl);
                setAfterUrl(shot.afterUrl);
                setSourceLabel(shot.sourceLabel);
                setLastElapsedMs(shot.elapsedMs);
              }}
              onPinAsRef={(shot) => {
                const url = shot.afterUrl ?? shot.beforeUrl;
                if (!url) return;
                setRecipe((prev) => ({
                  ...prev,
                  mode: 'edit_ref',
                  refs: [
                    ...prev.refs,
                    {
                      path: shot.sourceLabel,
                      name: `${shot.sourceLabel} #${shot.recipe.seed % 1000}`,
                      kind: 'image',
                      weight: 1.0,
                      previewUrl: url,
                    },
                  ],
                }));
                showToast(`Pinned ${shot.sourceLabel} as Edit & Ref input`);
              }}
              gradeClipboard={gradeClipboard}
              onCopyGrade={handleCopyGrade}
              onPasteGrade={handlePasteGrade}
              onSyncGradeAll={handleSyncGradeAll}
              onBatchExport={(fmt) => void handleBatchExport(fmt)}
              batchExporting={batchBusy}
            />

            <PromptBar
              prompt={recipe.prompt}
              negativePrompt={recipe.negative_prompt}
              seed={recipe.seed}
              seedLocked={seedLocked}
              mode={recipe.mode}
              isShooting={isShooting}
              onPromptChange={(prompt) => setRecipe((prev) => ({ ...prev, prompt }))}
              onNegativeChange={(negative_prompt) =>
                setRecipe((prev) => ({ ...prev, negative_prompt }))
              }
              onSeedChange={(seed) => setRecipe((prev) => ({ ...prev, seed }))}
              onToggleSeedLock={() => setSeedLocked((v) => !v)}
              onRandomSeed={() => setRecipe((prev) => ({ ...prev, seed: randomSeed() }))}
              onShoot={() => void handleShoot()}
            />
          </div>
        </div>

        <RightRail
          recipe={recipe}
          capabilities={capabilities}
          maskBrushRadius={maskBrushRadius}
          maskFeather={maskFeather}
          maskErase={maskErase}
          loraStatus={loraStatus}
          onSlidersChange={(sliders) => setRecipe((prev) => ({ ...prev, sliders }))}
          onFilmStockChange={(film_stock) => setRecipe((prev) => ({ ...prev, film_stock }))}
          onBeautyChange={(beauty_preset) => setRecipe((prev) => ({ ...prev, beauty_preset }))}
          onClearLut={() => setRecipe((prev) => ({ ...prev, lut_cube: null }))}
          onOpenLutPicker={() => lutInputRef.current?.click()}
          onOpenAssetPicker={() => fileInputRef.current?.click()}
          onRemoveRef={(idx) =>
            setRecipe((prev) => ({ ...prev, refs: prev.refs.filter((_, i) => i !== idx) }))
          }
          onLoraStrengthChange={(idx, strength) =>
            setRecipe((prev) => ({
              ...prev,
              loras: prev.loras.map((l, i) => (i === idx ? { ...l, strength } : l)),
            }))
          }
          onRemoveLora={(idx) =>
            setRecipe((prev) => ({ ...prev, loras: prev.loras.filter((_, i) => i !== idx) }))
          }
          onLoraDryRun={() => void handleLoraDryRun()}
          onLoraFold={() => void handleLoraFold()}
          onUpdateRecipe={(patch) =>
            setRecipe((prev) => {
              const next = { ...prev, ...patch };
              if (patch.steps !== undefined && isDistilledFourStep(patch.steps)) {
                next.advanced = {
                  ...next.advanced,
                  sampler:
                    next.advanced.sampler === 'res_2s' ? 'euler' : next.advanced.sampler,
                  guidance: 'standard',
                };
              }
              return next;
            })
          }
          onUpdateAdvanced={(patch) =>
            setRecipe((prev) => ({ ...prev, advanced: { ...prev.advanced, ...patch } }))
          }
          onExpandRatio={(width, height) => setRecipe((prev) => ({ ...prev, width, height }))}
          onMaskBrushRadius={setMaskBrushRadius}
          onMaskFeather={setMaskFeather}
          onMaskErase={setMaskErase}
          onClearMask={() => setMaskClearSignal((n) => n + 1)}
          onUpscale={(opts) => void handleUpscale(opts)}
          isUpscaling={isShooting && recipe.mode === 'upscale'}
          upscaleSettings={upscaleSettings}
          onUpscaleSettingsChange={(patch) => setUpscaleSettings((prev) => ({ ...prev, ...patch }))}
          drawerOpen={controlsOpen}
          onCloseDrawer={() => setControlsOpen(false)}
          proGrade={proGrade}
          onProGradeChange={setProGrade}
          darkroomShotId={serverShotId}
          darkroomCanRender={serverReachable}
          onToast={showToast}
          onModelsScanned={(list) => setModels(list)}
        />
      </main>

      <ServerModal
        open={serverModalOpen}
        onClose={() => setServerModalOpen(false)}
        health={health}
        capabilities={capabilities}
        onConnected={handleConnected}
        onFreeVram={handleFreeVram}
      />

      <JobQueueDrawer
        open={queueOpen}
        onClose={() => setQueueOpen(false)}
        jobs={jobs}
        onCancel={handleCancelJob}
        onOpen={handleOpenJob}
      />

      {/* Hidden native file pickers */}
      <input
        ref={fileInputRef}
        type="file"
        multiple
        hidden
        accept=".png,.jpg,.jpeg,.webp,.exr,.safetensors,.fditkv,.cube,.json,.dll,.so"
        onChange={(e) => {
          if (e.target.files?.length) void ingestBrowserFiles(e.target.files);
          e.target.value = '';
        }}
      />
      <input
        ref={lutInputRef}
        type="file"
        hidden
        accept=".cube"
        onChange={(e) => {
          if (e.target.files?.length) void ingestBrowserFiles(e.target.files);
          e.target.value = '';
        }}
      />
      <input
        ref={recipeInputRef}
        type="file"
        hidden
        accept=".json,.ferrite.json"
        onChange={(e) => {
          if (e.target.files?.length) void ingestBrowserFiles(e.target.files);
          e.target.value = '';
        }}
      />

      <DropOverlay visible={dragVisible} />
    </div>
  );
}
