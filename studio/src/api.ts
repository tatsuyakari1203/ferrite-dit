import {
  BeautyPreset,
  ClassifiedFile,
  DarkroomParamsDto,
  DarkroomSliders,
  DEFAULT_MODELS,
  DroppedFileKind,
  EngineCapabilities,
  FerriteRecipe,
  FilmStock,
  GenerateResponse,
  LoraDryRunResponse,
  LoraFoldResponse,
  ModelDescriptor,
  OpticalPreset,
} from './types';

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

const API_BASE =
  (import.meta.env.VITE_FERRITE_API_URL as string | undefined)?.replace(/\/+$/, '') ||
  'http://127.0.0.1:7865';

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
): Promise<T> {
  const ctrl = timeoutMs !== null ? new AbortController() : null;
  const timer =
    ctrl !== null && timeoutMs !== null
      ? window.setTimeout(() => ctrl.abort(), timeoutMs)
      : null;
  try {
    const res = await fetch(`${API_BASE}${path}`, {
      method,
      headers:
        method === 'POST' || body !== undefined ? { 'Content-Type': 'application/json' } : undefined,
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
  const tauri = getTauri();
  if (tauri?.core) {
    try {
      return await tauri.core.invoke<EngineCapabilities>('get_capabilities');
    } catch (err) {
      return { ...OFFLINE_CAPS, load_error: errorMessage(err) };
    }
  }
  try {
    return await httpJson<EngineCapabilities>('GET', '/api/capabilities', undefined, PROBE_TIMEOUT_MS);
  } catch (err) {
    if (err instanceof HttpStatusError) {
      return { ...OFFLINE_CAPS, load_error: err.message };
    }
    return OFFLINE_CAPS;
  }
}

export async function fetchModels(): Promise<ModelDescriptor[]> {
  const tauri = getTauri();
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
  const tauri = getTauri();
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
  const tauri = getTauri();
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
  const tauri = getTauri();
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
  const tauri = getTauri();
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
  const tauri = getTauri();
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
  const tauri = getTauri();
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
  const tauri = getTauri();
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
  const tauri = getTauri();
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
