export type StudioMode = 'create' | 'edit_ref' | 'expand_inpaint' | 'upscale';

export type FilmStock =
  | 'agx_neutral'
  | 'portra400'
  | 'vision3_250d'
  | 'vision3_500t'
  | 'provia100f'
  | 'trix400';

export type BeautyPreset = 'editorial_beauty' | 'raw_macro' | 'neutral';

export type VramMode = 'auto' | 'resident' | 'stream';

export type ColorFixMode = 'lab' | 'wavelet' | 'adain';

export type EngineMode = 'cuda' | 'offline';

export type ExportFormat = 'png8' | 'jpg95' | 'exr16' | 'recipe_json';

export type RefKind = 'image' | 'fdit_kv';

export type ExpandDirection = 'left' | 'right' | 'top' | 'bottom' | 'all';

export type DroppedFileKind =
  | 'model_checkpoint'
  | 'lora_adapter'
  | 'text_encoder'
  | 'vae_checkpoint'
  | 'ref_kv_bank'
  | 'lut_cube'
  | 'image_reference'
  | 'recipe'
  | 'tokenizer'
  | 'engine_library'
  | 'unknown';

export interface LoraEntry {
  path: string;
  name: string;
  strength: number;
  folded: boolean;
}

export interface RefEntry {
  path: string;
  name: string;
  kind: RefKind;
  weight: number;
  previewUrl?: string;
}

export interface DarkroomSliders {
  texture: number;
  atmosphere: number;
  film_grade: number;
}

export interface AdvancedSettings {
  dype: boolean;
  untwist: number;
  detail_daemon: number;
  circular_pbr: boolean;
  alpha_rgba: boolean;
  vram_mode: VramMode;
  color_fix: ColorFixMode;
}

export interface FerriteRecipe {
  schema_version: number;
  model: string;
  quant: string;
  loras: LoraEntry[];
  prompt: string;
  negative_prompt: string;
  seed: number;
  width: number;
  height: number;
  steps: number;
  denoise: number;
  mode: StudioMode;
  refs: RefEntry[];
  sliders: DarkroomSliders;
  film_stock: FilmStock;
  beauty_preset: BeautyPreset;
  lut_cube: string | null;
  advanced: AdvancedSettings;
}

export interface EngineCapabilities {
  engine_mode: EngineMode;
  library_path: string | null;
  load_error: string | null;
  searched_paths: string[];
  core_dit: boolean;
  qwen3_te: boolean;
  vae_ext: boolean;
  darkroom_fx: boolean;
  lora_fold: boolean;
  nvfp4_hw_supported: boolean | null;
  resolved_core_kernels: number;
  total_core_kernels: number;
  platform_library_name: string;
}

export interface ModelDescriptor {
  id: string;
  label: string;
  license: string;
  default_quant: string;
  default_steps: number;
  arch: string;
  supports_kv_ref: boolean;
  local_path: string | null;
  registered: boolean;
}

export interface PromptCacheStats {
  entries: number;
  used_bytes: number;
  max_bytes: number;
  hits: number;
  misses: number;
  evictions: number;
  oversized_skips: number;
}

export interface DarkroomParamsDto {
  texture: number;
  atmosphere: number;
  film_grade: number;
  high_boost: number;
  mid_atten: number;
  mid_chroma_atten: number;
  grain_strength: number;
  grain_softness: number;
  bloom_strength: number;
  bloom_threshold: number;
  halation_strength: number;
  halation_threshold: number;
  film_stock_id: number;
  film_stock_label: string;
  beauty_preset: BeautyPreset;
  lut_active: boolean;
  engine_mode: EngineMode;
  elapsed_ms: number | null;
}

export interface GenerateResponse {
  id: string;
  engine_mode: EngineMode;
  prompt_cache_hit: boolean;
  elapsed_ms: number | null;
  te_elapsed_ms: number | null;
  recipe: FerriteRecipe;
  darkroom: DarkroomParamsDto;
  prompt_cache: PromptCacheStats;
  message: string;
}

export interface LoraDryRunResponse {
  ok: boolean;
  engine_mode: EngineMode;
  mapped_count: number | null;
  unmapped_count: number | null;
  message: string;
}

export interface LoraFoldResponse {
  ok: boolean;
  engine_mode: EngineMode;
  out_path: string;
  mapped_count: number | null;
  unmapped_count: number | null;
  i8_layers_folded: number | null;
  min_cos: number | null;
  elapsed_ms: number | null;
  out_size_bytes: number | null;
  message: string;
}

export interface ClassifiedFile {
  path: string;
  file_name: string;
  kind: DroppedFileKind;
  confidence: string;
  detail: string;
}

export interface HistoryShot {
  id: string;
  timestamp: string;
  recipe: FerriteRecipe;
  beforeUrl: string | null;
  afterUrl: string | null;
  sourceLabel: string;
  engineMode: EngineMode;
  elapsedMs: number | null;
  note: string;
}

export interface ResolutionPreset {
  id: string;
  label: string;
  shortLabel: string;
  width: number;
  height: number;
  hint: string;
  enableDype?: boolean;
}

export const RESOLUTION_PRESETS: ResolutionPreset[] = [
  { id: '1k-sq', label: '1:1 · 1024 × 1024', shortLabel: '1:1 1K', width: 1024, height: 1024, hint: 'Native' },
  { id: '2-3-port', label: '2:3 · 1152 × 1664', shortLabel: '2:3 Portrait', width: 1152, height: 1664, hint: 'Editorial' },
  { id: '16-9-hd', label: '16:9 · 1536 × 864', shortLabel: '16:9', width: 1536, height: 864, hint: 'Cinema' },
  { id: '2k-dype', label: '2K DyPE · 2048 × 2048', shortLabel: '2K DyPE', width: 2048, height: 2048, hint: 'DyPE LUT', enableDype: true },
  { id: '4k-print', label: '4K Print · 3840 × 2160', shortLabel: '4K Print', width: 3840, height: 2160, hint: 'Tiled' },
  { id: '8k-o1', label: '8K O(1) · 7680 × 4320', shortLabel: '8K O(1)', width: 7680, height: 4320, hint: 'Row-Strip' },
];

export const FILM_STOCKS: { id: FilmStock; label: string; note: string }[] = [
  { id: 'agx_neutral', label: 'AgX Neutral', note: 'Highlight roll-off' },
  { id: 'portra400', label: 'Portra 400', note: 'Warm portrait' },
  { id: 'vision3_250d', label: 'Vision3 250D', note: 'Daylight cinema' },
  { id: 'vision3_500t', label: 'Vision3 500T', note: 'Tungsten teal/amber' },
  { id: 'provia100f', label: 'Provia 100F', note: 'Crisp slide' },
  { id: 'trix400', label: 'Tri-X 400', note: 'Silver B&W' },
];

export const DEFAULT_MODELS: ModelDescriptor[] = [
  { id: 'klein-4b', label: 'Klein 4B · Apache-2.0', license: 'Apache-2.0', default_quant: 'nvfp4', default_steps: 4, arch: 'flux2', supports_kv_ref: true, local_path: null, registered: false },
  { id: 'klein-9b-kv', label: 'Klein 9B KV', license: 'FLUX.2 Non-Commercial', default_quant: 'nvfp4', default_steps: 4, arch: 'flux2', supports_kv_ref: true, local_path: null, registered: false },
  { id: 'flux3', label: 'FLUX.3', license: 'FLUX.3', default_quant: 'nvfp4', default_steps: 4, arch: 'flux3', supports_kv_ref: false, local_path: null, registered: false },
  { id: 'dev-32b', label: 'Dev 32B', license: 'FLUX.2 Non-Commercial', default_quant: 'w4a8', default_steps: 20, arch: 'flux2', supports_kv_ref: true, local_path: null, registered: false },
  { id: 'seedvr2-7b-sharp', label: 'SeedVR2 7B-sharp', license: 'Apache-2.0', default_quant: 'convrot_int8', default_steps: 1, arch: 'seedvr2', supports_kv_ref: false, local_path: null, registered: false },
  { id: 'minimax-h3', label: 'MiniMax H3', license: 'Community', default_quant: 'w4a8', default_steps: 6, arch: 'h3', supports_kv_ref: false, local_path: null, registered: false },
];

export function createDefaultRecipe(): FerriteRecipe {
  return {
    schema_version: 1,
    model: 'klein-4b',
    quant: 'nvfp4',
    loras: [],
    prompt: '',
    negative_prompt: '',
    seed: 42071,
    width: 1024,
    height: 1024,
    steps: 4,
    denoise: 1.0,
    mode: 'create',
    refs: [],
    sliders: { texture: 35, atmosphere: 30, film_grade: 35 },
    film_stock: 'agx_neutral',
    beauty_preset: 'editorial_beauty',
    lut_cube: null,
    advanced: {
      dype: false,
      untwist: 0.0,
      detail_daemon: -0.025,
      circular_pbr: false,
      alpha_rgba: false,
      vram_mode: 'auto',
      color_fix: 'lab',
    },
  };
}
