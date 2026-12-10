import {
  AssetMeta,
  AuxPaths,
  AuxPathsPatch,
  AutoBalanceResult,
  BatchExportItem,
  BatchExportResponse,
  BeautyPreset,
  ClassifiedFile,
  ColorFixMode,
  DarkroomGradeJsonResponse,
  DarkroomParamsDto,
  DarkroomSliders,
  DEFAULT_MODELS,
  DroppedFileKind,
  EngineCapabilities,
  ExportFormat,
  FerriteRecipe,
  FilmStock,
  GenerateResponse,
  ImportPhotoResponse,
  JobEvent,
  JobRecord,
  LocalServerInfo,
  LoraDryRunResponse,
  LoraFoldResponse,
  ModelDescriptor,
  OpticalPreset,
  ProColorGrade,
  RgbHistogram256,
  ScanModelsResponse,
  ServerConnectionConfig,
  ServerHealthV1,
  VramInfo,
} from './types';
import { inferDefaultBaseUrl, loadServerConfig, normalizeServerUrl, saveServerConfig } from './serverStore';

interface TauriGlobal {
  core?: {
    invoke: <T>(cmd: string, args?: Record<string, unknown>) => Promise<T>;
  };
  webview?: {
    getCurrentWebview: () => {
      onDragDropEvent: (
        cb: (ev: { payload: { type: string; paths?: string[] } }) => void,
      ) => Promise<() => void>;
    };
  };
}

function getTauri(): TauriGlobal | null {
  const w = window as unknown as { __TAURI__?: TauriGlobal };
  return w.__TAURI__?.core?.invoke ? w.__TAURI__ : null;
}

const API_BASE = inferDefaultBaseUrl();

// ---------------------------------------------------------------------------
// Wave 4A — active server connection (Local Tauri OR Remote LAN/WAN ferrite-server).
// ---------------------------------------------------------------------------

let activeCfg: ServerConnectionConfig = loadServerConfig();

export function getActiveServerConfig(): ServerConnectionConfig {
  return activeCfg;
}

export function setActiveServerConfig(cfg: ServerConnectionConfig): void {
  // Validate strictly (http/https only, no credentials/query/hash) before activating.
  const normalized: ServerConnectionConfig = { ...cfg, url: normalizeServerUrl(cfg.url) };
  activeCfg = normalized;
  saveServerConfig(normalized);
}

function resolveBaseUrl(cfg?: ServerConnectionConfig): string {
  const raw = (cfg ?? activeCfg).url?.trim();
  if (!raw) return API_BASE;
  try {
    return normalizeServerUrl(raw);
  } catch {
    return API_BASE;
  }
}

function authHeaders(cfg?: ServerConnectionConfig): Record<string, string> {
  const key = (cfg ?? activeCfg).apiKey?.trim();
  return key ? { Authorization: `Bearer ${key}` } : {};
}

/** Tauri IPC is bypassed entirely when talking to a remote ferrite-server. */
function getActiveTauri(): TauriGlobal | null {
  return activeCfg.mode === 'remote' ? null : getTauri();
}

const OFFLINE_CAPS: EngineCapabilities = {
  engine_mode: 'offline',
  library_path: null,
  load_error: 'Browser preview — run inside Ferrite Studio desktop shell or start local API.',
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

export class HttpStatusError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = 'HttpStatusError';
    this.status = status;
  }
}

function errorMessage(err: unknown): string {
  if (err instanceof Error) return err.message;
  return String(err);
}

function extractServerError(status: number, raw: string, fallback: string): string {
  const trimmed = raw.trim();
  if (trimmed) {
    try {
      const parsed = JSON.parse(trimmed) as { error?: unknown };
      if (typeof parsed?.error === 'string' && parsed.error.trim()) {
        return `HTTP ${status}: ${parsed.error.trim()}`;
      }
    } catch {
      // Plain-text body — return verbatim.
    }
    return `HTTP ${status}: ${trimmed}`;
  }
  return fallback ? `HTTP ${status}: ${fallback}` : `HTTP ${status}`;
}

const PROBE_TIMEOUT_MS = 3000;
const LORA_DRY_RUN_TIMEOUT_MS = 60_000;

async function httpJson<T>(
  method: 'GET' | 'POST',
  path: string,
  body?: unknown,
  timeoutMs: number | null = PROBE_TIMEOUT_MS,
  cfgOverride?: ServerConnectionConfig,
): Promise<T> {
  const ctrl = timeoutMs !== null ? new AbortController() : null;
  const timer =
    ctrl !== null && timeoutMs !== null
      ? window.setTimeout(() => ctrl.abort(), timeoutMs)
      : null;
  try {
    const res = await fetch(`${resolveBaseUrl(cfgOverride)}${path}`, {
      method,
      headers: {
        ...authHeaders(cfgOverride),
        ...(method === 'POST' || body !== undefined ? { 'Content-Type': 'application/json' } : {}),
      },
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal: ctrl?.signal,
    });
    if (!res.ok) {
      const txt = await res.text().catch(() => '');
      throw new HttpStatusError(res.status, extractServerError(res.status, txt, res.statusText));
    }
    return (await res.json()) as T;
  } finally {
    if (timer !== null) window.clearTimeout(timer);
  }
}

export function isTauriDesktop(): boolean {
  return getTauri() !== null;
}

export async function subscribeTauriDrop(
  onEnter: () => void,
  onLeave: () => void,
  onDrop: (paths: string[]) => void,
): Promise<(() => void) | null> {
  const tauri = getTauri();
  if (!tauri?.webview?.getCurrentWebview) return null;
  try {
    return await tauri.webview.getCurrentWebview().onDragDropEvent((ev) => {
      const t = ev.payload.type;
      if (t === 'enter' || t === 'over') onEnter();
      else if (t === 'leave' || t === 'cancel') onLeave();
      else if (t === 'drop') {
        onLeave();
        if (ev.payload.paths?.length) onDrop(ev.payload.paths);
      }
    });
  } catch {
    return null;
  }
}

/** Deterministic client-side classifier fallback matching Rust `classify_dropped_file`. */
export function classifyFileClient(rawPath: string): ClassifiedFile {
  const trimmed = rawPath.replace(/[/\\]+$/, '');
  const idx = Math.max(trimmed.lastIndexOf('/'), trimmed.lastIndexOf('\\'));
  const file_name = idx >= 0 ? trimmed.slice(idx + 1) : trimmed;
  const lower = file_name.toLowerCase();
  const pathLower = rawPath.toLowerCase();

  let kind: DroppedFileKind = 'unknown';
  let detail = 'Unsupported file extension';
  let confidence = 'exact';

  if (lower.endsWith('.ferrite.json')) {
    kind = 'recipe';
    detail = 'Ferrite reproducible camera recipe';
  } else if (lower === 'tokenizer.json' || lower.endsWith('_tokenizer.json')) {
    kind = 'tokenizer';
    detail = 'HuggingFace tokenizer.json';
  } else if (lower.endsWith('.fditkv')) {
    kind = 'ref_kv_bank';
    detail = 'Cached multi-ref KV-bank snapshot';
  } else if (lower.endsWith('.cube')) {
    kind = 'lut_cube';
    detail = 'Adobe .cube 3D LUT';
  } else if (/\.(png|jpe?g|webp|exr)$/.test(lower)) {
    kind = 'image_reference';
    detail = 'Reference / source image';
  } else if (
    lower === 'ferrite_dit.dll' ||
    lower === 'libferrite_dit.so' ||
    lower === 'libferrite_dit.dylib'
  ) {
    kind = 'engine_library';
    detail = 'Ferrite-DiT native CUDA runtime library';
  } else if (lower.endsWith('.safetensors')) {
    confidence = 'heuristic';
    if (
      /lora|lycoris|ultrareal|dx8152|srx_detail|outpaint/.test(lower) ||
      pathLower.includes('/loras/') ||
      pathLower.includes('\\loras\\')
    ) {
      kind = 'lora_adapter';
      detail = 'Inferred LoRA adapter (.safetensors)';
    } else if (lower.includes('vae') || lower.startsWith('ae.')) {
      kind = 'vae_checkpoint';
      detail = 'Inferred VAE checkpoint (.safetensors)';
    } else if (/qwen3|qwen_3|mistral|text_encoder|llama/.test(lower)) {
      kind = 'text_encoder';
      detail = 'Inferred text encoder checkpoint (.safetensors)';
    } else {
      kind = 'model_checkpoint';
      detail = 'Inferred DiT model checkpoint (.safetensors)';
    }
  } else {
    confidence = 'none';
  }

  return { path: rawPath, file_name, kind, confidence, detail };
}

export async function fetchCapabilities(): Promise<EngineCapabilities> {
  const tauri = getActiveTauri();
  if (tauri?.core) {
    try {
      return await tauri.core.invoke<EngineCapabilities>('get_capabilities');
    } catch (err) {
      return { ...OFFLINE_CAPS, load_error: errorMessage(err) };
    }
  }
  try {
    const raw = await httpJson<EngineCapabilities | { capabilities?: EngineCapabilities }>(
      'GET',
      '/api/capabilities',
      undefined,
      PROBE_TIMEOUT_MS,
    );
    return unwrapCaps(raw) ?? OFFLINE_CAPS;
  } catch (err) {
    if (err instanceof HttpStatusError) {
      return { ...OFFLINE_CAPS, load_error: err.message };
    }
    return OFFLINE_CAPS;
  }
}

export async function fetchModels(): Promise<ModelDescriptor[]> {
  const tauri = getActiveTauri();
  if (tauri?.core) {
    try {
      return await tauri.core.invoke<ModelDescriptor[]>('list_models');
    } catch {
      return DEFAULT_MODELS;
    }
  }
  try {
    return await httpJson<ModelDescriptor[]>('GET', '/api/models', undefined, PROBE_TIMEOUT_MS);
  } catch {
    return DEFAULT_MODELS;
  }
}

export async function classifyFilesApi(paths: string[]): Promise<ClassifiedFile[]> {
  const tauri = getActiveTauri();
  if (tauri?.core) {
    try {
      return await tauri.core.invoke<ClassifiedFile[]>('classify_files', { paths });
    } catch {
      return paths.map(classifyFileClient);
    }
  }
  try {
    return await httpJson<ClassifiedFile[]>('POST', '/api/classify', { paths }, PROBE_TIMEOUT_MS);
  } catch (err) {
    if (err instanceof HttpStatusError) throw err;
    return paths.map(classifyFileClient);
  }
}

export async function attachLibraryApi(path: string): Promise<EngineCapabilities> {
  const tauri = getActiveTauri();
  if (tauri?.core) {
    try {
      return await tauri.core.invoke<EngineCapabilities>('attach_library', { path });
    } catch (err) {
      return { ...OFFLINE_CAPS, load_error: errorMessage(err) };
    }
  }
  return OFFLINE_CAPS;
}

export async function loadTokenizerApi(path: string): Promise<string> {
  const tauri = getActiveTauri();
  if (tauri?.core) {
    try {
      return await tauri.core.invoke<string>('load_tokenizer', { path });
    } catch (err) {
      return `error: ${errorMessage(err)}`;
    }
  }
  return 'unloaded';
}

export async function registerModelApi(id: string, path: string): Promise<ModelDescriptor[]> {
  const tauri = getActiveTauri();
  if (tauri?.core) {
    try {
      return await tauri.core.invoke<ModelDescriptor[]>('register_model_path', { id, path });
    } catch (err) {
      throw new Error(errorMessage(err));
    }
  }
  return DEFAULT_MODELS.map((m) =>
    m.id === id ? { ...m, local_path: path, registered: true } : m,
  );
}

export async function generateShotApi(recipe: FerriteRecipe): Promise<GenerateResponse> {
  // Strip transient browser blob previewUrls before serializing to Rust.
  const clean: FerriteRecipe = {
    ...recipe,
    refs: recipe.refs.map(({ path, name, kind, weight }) => ({ path, name, kind, weight })),
  };
  const tauri = getActiveTauri();
  if (tauri?.core) {
    try {
      return await tauri.core.invoke<GenerateResponse>('generate_shot', { recipe: clean });
    } catch (err) {
      throw new Error(errorMessage(err));
    }
  }
  try {
    // Disable short probe timeout for generation; CUDA denoising may run for seconds/minutes.
    return await httpJson<GenerateResponse>('POST', '/api/generate', clean, null);
  } catch (err) {
    if (err instanceof HttpStatusError) throw err;
    const t = Math.min(1, Math.max(0, recipe.sliders.texture / 100));
    const a = Math.min(1, Math.max(0, recipe.sliders.atmosphere / 100));
    const g = Math.min(1, Math.max(0, recipe.sliders.film_grade / 100));
    const popStrength = Number.isFinite(recipe.pop_strength) ? recipe.pop_strength : 0;
    return {
      id: `offline-${Date.now().toString(36)}`,
      engine_mode: 'offline',
      prompt_cache_hit: false,
      elapsed_ms: null,
      te_elapsed_ms: null,
      recipe: clean,
      darkroom: {
        texture: t,
        atmosphere: a,
        film_grade: g,
        high_boost: t * 0.55,
        mid_atten: t * 0.14,
        mid_chroma_atten: t * 0.18,
        grain_strength: t * 0.012,
        grain_softness: 0.25 + 0.25 * a,
        bloom_strength: a * 0.42,
        bloom_threshold: 0.72,
        halation_strength: a * 0.28,
        halation_threshold: 0.8,
        film_stock_id: 0,
        film_stock_label: recipe.film_stock,
        beauty_preset: recipe.beauty_preset,
        optical_preset: recipe.optical_preset,
        enable_3dpop: recipe.optical_preset !== 'v41_legacy' && popStrength > 0,
        pop_strength:
          recipe.optical_preset === 'v41_legacy' ? 0 : Math.min(1.5, Math.max(0, popStrength)),
        pop_k_b3: recipe.optical_preset === 'v42_leica_pop' ? 0.4719 : 0.2866,
        pop_k_b4: recipe.optical_preset === 'v42_leica_pop' ? 0.1239 : 0.0681,
        pop_toe_s: recipe.optical_preset === 'v42_leica_pop' ? 0.0891 : 0.0781,
        lut_active: recipe.lut_cube !== null,
        engine_mode: 'offline',
        elapsed_ms: null,
      },
      prompt_cache: {
        entries: 0,
        used_bytes: 0,
        max_bytes: 256 * 1024 * 1024,
        hits: 0,
        misses: 0,
        evictions: 0,
        oversized_skips: 0,
      },
      message: 'Engine offline — attach ferrite_dit.dll to run local CUDA inference.',
    };
  }
}

export async function darkroomPreviewApi(
  sliders: DarkroomSliders,
  film_stock: FilmStock,
  beauty_preset: BeautyPreset,
  optical_preset: OpticalPreset,
  pop_strength: number,
  lut_cube: string | null,
): Promise<DarkroomParamsDto | null> {
  const req = {
    sliders,
    film_stock,
    beauty_preset,
    optical_preset,
    pop_strength,
    lut_cube,
    lut_strength: 1.0,
  };
  const tauri = getActiveTauri();
  if (tauri?.core) {
    try {
      return await tauri.core.invoke<DarkroomParamsDto>('darkroom_preview', { req });
    } catch {
      return null;
    }
  }
  try {
    return await httpJson<DarkroomParamsDto>(
      'POST',
      '/api/darkroom/preview',
      req,
      PROBE_TIMEOUT_MS,
    );
  } catch {
    return null;
  }
}

export async function loraDryRunApi(
  base_path: string,
  loras: { path: string; strength: number }[],
): Promise<LoraDryRunResponse> {
  const req = { base_path, loras };
  const tauri = getActiveTauri();
  if (tauri?.core) {
    try {
      return await tauri.core.invoke<LoraDryRunResponse>('lora_dry_run', { req });
    } catch (err) {
      return {
        ok: false,
        engine_mode: 'offline',
        mapped_count: null,
        unmapped_count: null,
        message: errorMessage(err),
      };
    }
  }
  try {
    return await httpJson<LoraDryRunResponse>(
      'POST',
      '/api/lora/dry-run',
      req,
      LORA_DRY_RUN_TIMEOUT_MS,
    );
  } catch (err) {
    if (err instanceof HttpStatusError) {
      return {
        ok: false,
        engine_mode: 'offline',
        mapped_count: null,
        unmapped_count: null,
        message: err.message,
      };
    }
    return {
      ok: false,
      engine_mode: 'offline',
      mapped_count: null,
      unmapped_count: null,
      message: 'Engine offline — attach ferrite_dit.dll to inspect safetensors LoRA compatibility.',
    };
  }
}

export async function loraFoldApi(
  base_path: string,
  loras: { path: string; strength: number }[],
  out_path: string,
): Promise<LoraFoldResponse> {
  const req = { base_path, loras, out_path, allow_unmapped: false, force_cpu: false, seed: 0 };
  const tauri = getActiveTauri();
  if (tauri?.core) {
    try {
      return await tauri.core.invoke<LoraFoldResponse>('lora_fold', { req });
    } catch (err) {
      return {
        ok: false,
        engine_mode: 'offline',
        out_path,
        mapped_count: null,
        unmapped_count: null,
        i8_layers_folded: null,
        min_cos: null,
        elapsed_ms: null,
        out_size_bytes: null,
        message: errorMessage(err),
      };
    }
  }
  try {
    // Disable short timeout: full safetensors FWHT-256 ConvRot folding can take > 3 s.
    return await httpJson<LoraFoldResponse>('POST', '/api/lora/fold', req, null);
  } catch (err) {
    if (err instanceof HttpStatusError) {
      return {
        ok: false,
        engine_mode: 'offline',
        out_path,
        mapped_count: null,
        unmapped_count: null,
        i8_layers_folded: null,
        min_cos: null,
        elapsed_ms: null,
        out_size_bytes: null,
        message: err.message,
      };
    }
    return {
      ok: false,
      engine_mode: 'offline',
      out_path,
      mapped_count: null,
      unmapped_count: null,
      i8_layers_folded: null,
      min_cos: null,
      elapsed_ms: null,
      out_size_bytes: null,
      message: 'Engine offline — attach ferrite_dit.dll to fold ConvRot LoRA weights.',
    };
  }
}

export function recipeToCleanJson(recipe: FerriteRecipe): string {
  const clean: FerriteRecipe = {
    ...recipe,
    refs: recipe.refs.map(({ path, name, kind, weight }) => ({ path, name, kind, weight })),
  };
  return JSON.stringify(clean, null, 2);
}

export function triggerDownload(filename: string, content: BlobPart, mime: string): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ---------------------------------------------------------------------------
// Wave 4A — unified networked ferrite-server `/v1/*` protocol.
// All calls route through the active ServerConnectionConfig and attach
// `Authorization: Bearer <apiKey>` automatically when a key is set.
// ---------------------------------------------------------------------------

async function httpError(res: Response): Promise<HttpStatusError> {
  const txt = await res.text().catch(() => '');
  return new HttpStatusError(res.status, extractServerError(res.status, txt, res.statusText));
}

/**
 * Fetch a blob from an absolute URL or a base-relative path.
 * Bearer auth is attached ONLY when the target shares the active server's origin,
 * so API keys never leak to unrelated hosts (e.g. export result URLs).
 */
async function fetchAuthedBlob(pathOrUrl: string, signal?: AbortSignal): Promise<Blob> {
  const base = resolveBaseUrl();
  let target = pathOrUrl;
  let sameServer = true;
  if (/^https?:\/\//i.test(pathOrUrl)) {
    try {
      sameServer = new URL(target).origin === new URL(base).origin;
    } catch {
      sameServer = false;
    }
  } else {
    target = `${base}${pathOrUrl}`;
  }
  const res = await fetch(target, { headers: sameServer ? authHeaders() : {}, signal });
  if (!res.ok) throw await httpError(res);
  return await res.blob();
}

/** Unwrap `{ capabilities: ... }` responses; pass through bare EngineCapabilities. */
function unwrapCaps(
  data: EngineCapabilities | { capabilities?: EngineCapabilities } | undefined,
): EngineCapabilities | undefined {
  if (data && typeof data === 'object' && 'capabilities' in data && data.capabilities) {
    return data.capabilities;
  }
  return data as EngineCapabilities | undefined;
}

/** Normalize model list payloads: bare array, `{ models: [...] }`, or id-keyed object map. */
function normalizeModels(data: unknown): ModelDescriptor[] {
  if (Array.isArray(data)) return data as ModelDescriptor[];
  if (data && typeof data === 'object') {
    const obj = data as Record<string, unknown>;
    if (Array.isArray(obj.models)) return obj.models as ModelDescriptor[];
    if (Array.isArray(obj.data)) return obj.data as ModelDescriptor[];
    const vals = Object.values(obj).filter(
      (v) => v && typeof v === 'object' && 'id' in (v as Record<string, unknown>),
    );
    if (vals.length) return vals as ModelDescriptor[];
  }
  return [];
}

/** Fill optional health fields with safe defaults so partial payloads render cleanly. */
function normalizeHealth(raw: Partial<ServerHealthV1> | null): ServerHealthV1 | null {
  if (!raw) return null;
  return {
    status: raw.status ?? 'unknown',
    version: raw.version ?? '',
    engine_mode: raw.engine_mode ?? 'offline',
    tokenizer_mode: raw.tokenizer_mode ?? '',
    auth_required: raw.auth_required ?? false,
    queue_depth: raw.queue_depth ?? 0,
    active_job_id: raw.active_job_id ?? null,
    vram: raw.vram ?? null,
    loaded_models: raw.loaded_models ?? null,
    prompt_cache: raw.prompt_cache ?? {
      entries: 0,
      used_bytes: 0,
      max_bytes: 0,
      hits: 0,
      misses: 0,
      evictions: 0,
      oversized_skips: 0,
    },
    shot_store: raw.shot_store ?? null,
    uptime_s: raw.uptime_s ?? 0,
  };
}

export async function fetchHealthV1(
  overrideCfg?: ServerConnectionConfig,
): Promise<ServerHealthV1 | null> {
  try {
    const raw = await httpJson<Partial<ServerHealthV1>>(
      'GET',
      '/v1/health',
      undefined,
      PROBE_TIMEOUT_MS * 2,
      overrideCfg,
    );
    return normalizeHealth(raw);
  } catch {
    return null;
  }
}

export async function testServerConnection(
  cfg: ServerConnectionConfig,
): Promise<{
  ok: boolean;
  health?: ServerHealthV1;
  capabilities?: EngineCapabilities;
  models?: ModelDescriptor[];
  error?: string;
}> {
  const where = cfg.url?.trim() || 'server';
  let validatedUrl: string;
  try {
    validatedUrl = normalizeServerUrl(cfg.url);
  } catch (err) {
    return { ok: false, error: errorMessage(err) };
  }
  const probeCfg: ServerConnectionConfig = { ...cfg, url: validatedUrl };
  let health: ServerHealthV1 | null;
  try {
    health = normalizeHealth(
      await httpJson<Partial<ServerHealthV1>>(
        'GET',
        '/v1/health',
        undefined,
        PROBE_TIMEOUT_MS * 2,
        probeCfg,
      ),
    );
  } catch (err) {
    if (err instanceof HttpStatusError && (err.status === 401 || err.status === 403)) {
      return {
        ok: false,
        error: `Authentication rejected (HTTP ${err.status}) — check the API key for ${where}.`,
      };
    }
    return {
      ok: false,
      error: `No response from ${where} — check the address and that Ferrite Server is running.`,
    };
  }
  if (health === null) {
    return {
      ok: false,
      error: `Unexpected health payload from ${where}.`,
    };
  }
  let capabilities: EngineCapabilities | undefined;
  let models: ModelDescriptor[] | undefined;
  try {
    const rawCaps = await httpJson<EngineCapabilities | { capabilities?: EngineCapabilities }>(
      'GET',
      '/v1/capabilities',
      undefined,
      PROBE_TIMEOUT_MS,
      probeCfg,
    );
    capabilities = unwrapCaps(rawCaps);
  } catch (err) {
    if (err instanceof HttpStatusError && (err.status === 401 || err.status === 403)) {
      return {
        ok: false,
        error: `Authentication rejected for capabilities (HTTP ${err.status}) — check the API key for ${where}.`,
      };
    }
    // Optional probe — server may not expose it yet.
  }
  try {
    models = normalizeModels(
      await httpJson<unknown>('GET', '/v1/models', undefined, PROBE_TIMEOUT_MS, probeCfg),
    );
  } catch (err) {
    if (err instanceof HttpStatusError && (err.status === 401 || err.status === 403)) {
      return {
        ok: false,
        error: `Authentication rejected for models (HTTP ${err.status}) — check the API key for ${where}.`,
      };
    }
    // Optional probe — server may not expose it yet.
  }
  return { ok: true, health, capabilities, models };
}

export async function loadModelOnServerApi(payload: {
  id?: string;
  path?: string;
  kind?: string;
}): Promise<{
  ok: boolean;
  models?: ModelDescriptor[];
  capabilities?: EngineCapabilities;
  error?: string;
}> {
  try {
    const raw = await httpJson<{
      ok?: boolean;
      models?: ModelDescriptor[] | Record<string, ModelDescriptor> | { models?: ModelDescriptor[] };
      capabilities?: EngineCapabilities | { capabilities?: EngineCapabilities };
      error?: string;
    } | ModelDescriptor[]>('POST', '/v1/models/load', payload, null);
    if (Array.isArray(raw)) {
      // Bare model list response.
      return { ok: true, models: raw as ModelDescriptor[] };
    }
    return {
      ok: raw.ok ?? true,
      models: normalizeModels(raw.models),
      capabilities: unwrapCaps(raw.capabilities),
      error: raw.error,
    };
  } catch (err) {
    if (err instanceof HttpStatusError) return { ok: false, error: err.message };
    return { ok: false, error: errorMessage(err) };
  }
}

export async function unloadModelsApi(): Promise<{ ok: boolean; vram: VramInfo | null }> {
  try {
    const res = await httpJson<{ ok?: boolean; vram?: VramInfo | null }>(
      'POST',
      '/v1/models/unload',
      {},
      null,
    );
    return { ok: res.ok ?? true, vram: res.vram ?? null };
  } catch {
    return { ok: false, vram: null };
  }
}

export async function uploadAssetApi(blob: Blob, contentType?: string): Promise<AssetMeta> {
  const res = await fetch(`${resolveBaseUrl()}/v1/assets`, {
    method: 'POST',
    headers: {
      'Content-Type': contentType ?? 'application/octet-stream',
      ...authHeaders(),
    },
    body: blob,
  });
  if (!res.ok) throw await httpError(res);
  const raw = (await res.json()) as Record<string, unknown>;
  const bytes =
    typeof raw.bytes === 'number'
      ? raw.bytes
      : typeof raw.size_bytes === 'number'
        ? raw.size_bytes
        : typeof raw.size === 'number'
          ? raw.size
          : 0;
  const sha256 = typeof raw.sha256 === 'string' ? raw.sha256 : '';
  return {
    sha256,
    bytes,
    content_type:
      typeof raw.content_type === 'string'
        ? raw.content_type
        : typeof raw.contentType === 'string'
          ? raw.contentType
          : 'application/octet-stream',
    // Synthesize the canonical download URL when the server omits it.
    url:
      typeof raw.url === 'string' && raw.url.trim()
        ? raw.url
        : sha256
          ? `${resolveBaseUrl()}/v1/assets/${encodeURIComponent(sha256)}`
          : '',
  };
}

/**
 * Fetch an asset with Bearer auth and wrap it in an object URL so authenticated
 * remote servers work cleanly in `<img src>` WITHOUT embedding the API key in URLs.
 */
export async function fetchAssetBlobUrl(sha256: string): Promise<string> {
  const blob = await fetchAuthedBlob(`/v1/assets/${encodeURIComponent(sha256)}`);
  return URL.createObjectURL(blob);
}

export async function fetchShotImageBlobUrl(
  shotId: string,
  fmt: 'png' | 'jpeg' | 'webp' = 'png',
): Promise<string> {
  const blob = await fetchAuthedBlob(
    `/v1/shots/${encodeURIComponent(shotId)}/image?format=${encodeURIComponent(fmt)}`,
  );
  return URL.createObjectURL(blob);
}

export async function submitGenerateJobApi(
  recipe: FerriteRecipe,
  opts?: { refAssetSha256s?: string[]; maskAssetSha256?: string | null },
): Promise<JobRecord> {
  // Strip transient browser blob previewUrls before serializing to the server.
  const clean: FerriteRecipe = {
    ...recipe,
    refs: recipe.refs.map(({ path, name, kind, weight }) => ({ path, name, kind, weight })),
  };
  return httpJson<JobRecord>(
    'POST',
    '/v1/jobs',
    {
      kind: 'generate',
      recipe: clean,
      ref_asset_sha256s: opts?.refAssetSha256s ?? [],
      mask_asset_sha256: opts?.maskAssetSha256 ?? null,
    },
    null,
  );
}

export async function submitUpscaleJobApi(req: {
  shot_id?: string | null;
  input_asset_sha256?: string | null;
  target_width: number;
  target_height: number;
  color_fix: ColorFixMode;
  seed: number;
}): Promise<JobRecord> {
  // Nested request body: upscale params live under `request`; input asset id stays top-level.
  return httpJson<JobRecord>(
    'POST',
    '/v1/jobs',
    { kind: 'upscale', request: req, input_asset_sha256: req.input_asset_sha256 ?? null },
    null,
  );
}

export async function listJobsApi(): Promise<JobRecord[]> {
  const data = await httpJson<JobRecord[] | { jobs?: JobRecord[] }>(
    'GET',
    '/v1/jobs',
    undefined,
    PROBE_TIMEOUT_MS,
  );
  return Array.isArray(data) ? data : (data.jobs ?? []);
}

export async function getJobApi(id: string): Promise<JobRecord> {
  return httpJson<JobRecord>('GET', `/v1/jobs/${encodeURIComponent(id)}`, undefined, PROBE_TIMEOUT_MS);
}

export async function cancelJobApi(id: string): Promise<JobRecord> {
  const raw = await httpJson<JobRecord | { job?: JobRecord }>(
    'POST',
    `/v1/jobs/${encodeURIComponent(id)}/cancel`,
    {},
    null,
  );
  if (raw && typeof raw === 'object' && 'job' in raw && raw.job) return raw.job;
  if (raw && typeof raw === 'object' && 'status' in raw) return raw as JobRecord;
  // Non-record response (e.g. ack-only) — refetch the authoritative job record.
  return getJobApi(id);
}

/**
 * Subscribe to a job's SSE event stream. Handles BOTH named events
 * (queued/progress/completed/failed/cancelled) AND unnamed `message` events,
 * and auto-closes on terminal state so EventSource never reconnect-loop.
 * The API key rides in `?token=` because EventSource cannot set custom headers.
 */
export function subscribeJobEvents(
  jobId: string,
  onEvent: (ev: JobEvent) => void,
  onError?: (err: Error) => void,
): () => void {
  const cfg = activeCfg;
  let url = `${resolveBaseUrl(cfg)}/v1/jobs/${encodeURIComponent(jobId)}/events`;
  const key = cfg.apiKey?.trim();
  if (key) url += `${url.includes('?') ? '&' : '?'}token=${encodeURIComponent(key)}`;

  let es: EventSource | null = null;
  let closed = false;
  const close = (): void => {
    if (!closed) {
      closed = true;
      es?.close();
      es = null;
    }
  };

  const handle = (ev: MessageEvent): void => {
    try {
      const parsed = JSON.parse(ev.data) as JobEvent;
      onEvent(parsed);
      if (
        parsed.status === 'completed' ||
        parsed.status === 'failed' ||
        parsed.status === 'cancelled'
      ) {
        close();
      }
    } catch (err) {
      onError?.(err instanceof Error ? err : new Error(String(err)));
    }
  };

  try {
    if (typeof globalThis.EventSource === 'undefined') {
      onError?.(new Error('EventSource is not available in this environment.'));
      return close;
    }
    es = new globalThis.EventSource(url);
    for (const name of ['status', 'queued', 'progress', 'completed', 'failed', 'cancelled']) {
      es.addEventListener(name, handle);
    }
    es.addEventListener('message', handle);
    es.onerror = () => {
      if (closed) return;
      onError?.(new Error('Job event stream disconnected.'));
      // Fully closed streams stay closed; transient CONNECTING retries are left
      // to the browser, but terminal states already closed us above.
      if (es?.readyState === globalThis.EventSource.CLOSED) close();
    };
  } catch (err) {
    onError?.(err instanceof Error ? err : new Error(String(err)));
  }
  return close;
}

export async function renderDarkroomBinaryApi(
  shotId: string,
  req: {
    sliders: DarkroomSliders;
    film_stock: FilmStock;
    beauty_preset: BeautyPreset;
    optical_preset: OpticalPreset;
    pop_strength: number;
    lut_cube: string | null;
    lut_strength: number;
  },
  format: 'webp' | 'jpeg' | 'png' = 'webp',
  signal?: AbortSignal,
): Promise<{ blob: Blob; elapsedMs: number | null }> {
  const qs = format ? `?format=${encodeURIComponent(format)}` : '';
  const res = await fetch(`${resolveBaseUrl()}/v1/darkroom/render${qs}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...authHeaders() },
    // Nested request body: the render params live under `request`.
    body: JSON.stringify({ shot_id: shotId, request: req, format }),
    signal,
  });
  if (!res.ok) throw await httpError(res);
  const blob = await res.blob();
  const msRaw = res.headers.get('X-Darkroom-Ms');
  const ms = msRaw !== null ? Number(msRaw) : NaN;
  return { blob, elapsedMs: Number.isFinite(ms) ? ms : null };
}

export async function exportRemoteImageApi(req: {
  shot_id?: string | null;
  format: ExportFormat;
  recipe: FerriteRecipe;
  out_path?: string;
  download?: boolean;
}): Promise<{ blob?: Blob; filename?: string; ok: boolean; message: string }> {
  const clean: FerriteRecipe = {
    ...req.recipe,
    refs: req.recipe.refs.map(({ path, name, kind, weight }) => ({ path, name, kind, weight })),
  };
  // Fall back to a generated filename when out_path is missing/blank.
  const extByFormat: Record<ExportFormat, string> = {
    png8: 'png',
    jpg95: 'jpg',
    jpg100: 'jpg',
    exr16: 'exr',
    recipe_json: 'json',
  };
  const outPath = req.out_path?.trim() || `ferrite-export.${extByFormat[req.format] ?? 'bin'}`;
  const res = await fetch(`${resolveBaseUrl()}/v1/export`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...authHeaders() },
    body: JSON.stringify({
      shot_id: req.shot_id ?? null,
      format: req.format,
      recipe: clean,
      out_path: outPath,
      download: req.download ?? true,
    }),
  });
  const contentType = res.headers.get('Content-Type') ?? '';
  if (contentType.includes('application/json')) {
    const data = (await res.json().catch(() => ({}))) as {
      ok?: boolean;
      message?: string;
      filename?: string;
      url?: string;
    };
    let blob: Blob | undefined;
    if (typeof data.url === 'string' && data.url.trim()) {
      try {
        blob = await fetchAuthedBlob(data.url.trim());
      } catch {
        // Best-effort — JSON metadata alone is still a valid result.
      }
    }
    return {
      blob,
      filename: data.filename,
      ok: data.ok ?? res.ok,
      message: data.message ?? (res.ok ? 'Export complete.' : 'Export failed.'),
    };
  }
  if (!res.ok) throw await httpError(res);
  const blob = await res.blob();
  const disposition = res.headers.get('Content-Disposition') ?? '';
  const match = /filename\*?=(?:UTF-8'')?"?([^";]+)"?/i.exec(disposition);
  const fallbackName = req.out_path ? req.out_path.split(/[/\\]/).pop() : undefined;
  return {
    blob,
    filename: match?.[1] ?? fallbackName ?? 'ferrite-export',
    ok: true,
    message: 'Export complete.',
  };
}

// ---------------------------------------------------------------------------
// Wave FD-S4 — Studio Server v2 darkroom surface: photo/RAW import, live histogram,
// Pro Color Grade render, GPU Auto Balance, model folder auto-scan, aux paths,
// batch export, and the Tauri embedded loopback server bootstrap.
// All endpoints route through the active ServerConnectionConfig (the embedded
// loopback server in desktop mode) with Bearer auth attached automatically.
// ---------------------------------------------------------------------------

/** `POST /v1/shots/import` — multipart `file` upload of a photo / camera RAW container. */
export async function importPhotoFileApi(file: File): Promise<ImportPhotoResponse> {
  const form = new FormData();
  form.append('file', file, file.name);
  const res = await fetch(`${resolveBaseUrl()}/v1/shots/import`, {
    method: 'POST',
    headers: { ...authHeaders() },
    body: form,
  });
  if (!res.ok) throw await httpError(res);
  return (await res.json()) as ImportPhotoResponse;
}

/** `POST /v1/shots/import` — JSON `{ path }` variant (traversal-guarded server-side). */
export async function importPhotoPathApi(path: string): Promise<ImportPhotoResponse> {
  return httpJson<ImportPhotoResponse>('POST', '/v1/shots/import', { path }, null);
}

/** `GET /v1/shots/{id}/histogram` — live 256-bin RGB + luma histogram of a stored shot. */
export async function fetchShotHistogramApi(shotId: string): Promise<RgbHistogram256> {
  return httpJson<RgbHistogram256>(
    'GET',
    `/v1/shots/${encodeURIComponent(shotId)}/histogram`,
    undefined,
    PROBE_TIMEOUT_MS * 2,
  );
}

/** `POST /v1/darkroom/grade-json` — full Pro Color Grade render as base64 JSON + telemetry. */
export async function darkroomGradeJsonApi(
  shotId: string,
  grade: ProColorGrade,
): Promise<DarkroomGradeJsonResponse> {
  return httpJson<DarkroomGradeJsonResponse>(
    'POST',
    '/v1/darkroom/grade-json',
    { shot_id: shotId, grade },
    null,
  );
}

/** `POST /v1/darkroom/auto-balance` — 1-click GPU Auto Balance solve (honest errors when offline). */
export async function autoBalanceApi(shotId: string): Promise<AutoBalanceResult> {
  return httpJson<AutoBalanceResult>('POST', '/v1/darkroom/auto-balance', { shot_id: shotId }, null);
}

/** `POST /v1/models/scan` — bounded model-directory auto-scan with traversal guard. */
export async function scanModelsApi(dir: string): Promise<ScanModelsResponse> {
  return httpJson<ScanModelsResponse>('POST', '/v1/models/scan', { dir }, null);
}

/** `GET /v1/models/aux` — snapshot of the registered auxiliary asset paths. */
export async function getAuxPathsApi(): Promise<AuxPaths> {
  return httpJson<AuxPaths>('GET', '/v1/models/aux', undefined, PROBE_TIMEOUT_MS * 2);
}

/** `POST /v1/models/aux` — patch auxiliary asset paths; returns the merged AuxPaths. */
export async function patchAuxPathsApi(patch: AuxPathsPatch): Promise<AuxPaths> {
  return httpJson<AuxPaths>('POST', '/v1/models/aux', patch, null);
}

/** `POST /v1/batch/export` — export up to 256 graded shots; per-item failures never fatal. */
export async function batchExportApi(items: BatchExportItem[]): Promise<BatchExportResponse> {
  return httpJson<BatchExportResponse>('POST', '/v1/batch/export', { items }, null);
}

/** Tauri IPC `get_local_server_info` — embedded loopback server info (null outside desktop). */
export async function getLocalServerInfoApi(): Promise<LocalServerInfo | null> {
  const tauri = getTauri();
  if (!tauri?.core) return null;
  try {
    return await tauri.core.invoke<LocalServerInfo>('get_local_server_info');
  } catch {
    return null;
  }
}

/**
 * Wave FD-S4 — automatic Tauri embedded loopback server bootstrap: when running inside the
 * desktop shell, query `get_local_server_info` and activate the embedded `127.0.0.1` URL +
 * per-launch Bearer token as the active server connection so every `/v1/*` call shares the exact
 * engine state. Returns the info when the embedded server is ready, else null.
 */
export async function bootstrapEmbeddedServer(): Promise<LocalServerInfo | null> {
  if (!isTauriDesktop()) return null;
  const info = await getLocalServerInfoApi();
  if (!info || !info.ready) return null;
  const cfg = getActiveServerConfig();
  if (cfg.mode !== 'local' || cfg.url !== info.url || cfg.apiKey !== info.token) {
    setActiveServerConfig({
      mode: 'local',
      url: info.url,
      apiKey: info.token,
      label: 'Embedded Loopback',
    });
  }
  return info;
}
