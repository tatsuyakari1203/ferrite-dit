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

export type OpticalPreset = 'v42_balanced' | 'v42_leica_pop' | 'v41_legacy';

export type SamplerKind =
  | 'euler'
  | 'res_2m'
  | 'res_2s'
  | 'er_sde'
  | 'grad_est'
  | 'dpmpp_2m'
  | 'heun_pp'
  | 'res_3s'
  | 'ab2';

export type SchedulerKind =
  | 'flux2'
  | 'beta57'
  | 'beta'
  | 'bong_tangent'
  | 'linear_quadratic'
  | 'kl_optimal';

export type GuidanceMode = 'standard' | 'cfg_zero_star' | 'apg' | 'fresca';

export type NoiseColorMode = 'white' | 'pink';

export type EditTaskMode = 'outpaint' | 'object_removal';

export type EditBlendMode = 'multiband' | 'poisson';

export type OutpaintPadMode = 'gray_808080' | 'harmonic' | 'mirror_blur';

export const MINIMAX_H3_MIN_PIXELS = 2048 * 2048;

export interface MattingSettings {
  defringe_mlfe: boolean;
  guided_refine: boolean;
  guided_radius: number;
  guided_eps: number;
}

export type EngineMode = 'cuda' | 'offline';

export type ExportFormat = 'png8' | 'jpg95' | 'jpg100' | 'exr16' | 'recipe_json';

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
  sampler: SamplerKind;
  scheduler: SchedulerKind;
  guidance: GuidanceMode;
  noise_color: NoiseColorMode;
  noise_color_strength: number;
  edit_task: EditTaskMode;
  edit_blend: EditBlendMode;
  outpaint_pad: OutpaintPadMode;
  matting: MattingSettings;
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
  optical_preset: OpticalPreset;
  pop_strength: number;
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
  optical_v4: boolean;
  samplers: boolean;
  edit_ops: boolean;
  alpha_matting: boolean;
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
  default_width: number;
  default_height: number;
  min_recommended_px: number | null;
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
  optical_preset: OpticalPreset;
  enable_3dpop: boolean;
  pop_strength: number;
  pop_k_b3: number;
  pop_k_b4: number;
  pop_toe_s: number;
  lut_active: boolean;
  engine_mode: EngineMode;
  elapsed_ms: number | null;
  preview_png_b64?: string | null;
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
  preview_png_b64?: string | null;
  width?: number | null;
  height?: number | null;
  sha256?: string | null;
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
  shotId?: string | null;
  assetSha256?: string | null;
  /** Wave FD-S4 — per-shot Pro Color Grade applied via Copy/Paste/Sync Grade. */
  grade?: ProColorGrade | null;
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

export const OPTICAL_PRESETS: { id: OpticalPreset; label: string; shortLabel: string; tip: string }[] = [
  {
    id: 'v42_balanced',
    label: 'V4.2 Balanced',
    shortLabel: 'Balanced',
    tip: 'Natural mid-tone depth and subtle shadow anchor with clean skin protection',
  },
  {
    id: 'v42_leica_pop',
    label: 'V4.2 Leica Pop',
    shortLabel: 'Leica Pop',
    tip: 'Richer 3D subject separation and stronger medium-format relief',
  },
  {
    id: 'v41_legacy',
    label: 'V4.1 Legacy',
    shortLabel: 'V4.1 Legacy',
    tip: 'Classic neutral V4.1 finish with 3D-Pop completely bypassed',
  },
];

export const SAMPLER_OPTIONS: {
  id: SamplerKind;
  label: string;
  tip: string;
  requiresMultiStep?: boolean;
}[] = [
  { id: 'euler', label: 'Euler', tip: 'Clean single-pass solver (best default for 4-step fast models)' },
  { id: 'res_2m', label: 'RES-2M', tip: '2nd-order multistep solver for smoother tonal curves' },
  {
    id: 'res_2s',
    label: 'RES-2S',
    tip: '2nd-order midpoint solver (2× passes/step; multi-step models only)',
    requiresMultiStep: true,
  },
  { id: 'er_sde', label: 'ER-SDE', tip: 'Stochastic 3rd-order solver for richer organic texture' },
  { id: 'grad_est', label: 'GradEst', tip: 'Gradient extrapolation solver with crisp micro-contrast' },
  { id: 'dpmpp_2m', label: 'DPM++ 2M', tip: 'Classic 2nd-order multistep baseline' },
  { id: 'res_3s', label: 'RES-3S', tip: '1-NFE/step 3rd-order exponential integrator' },
  {
    id: 'heun_pp',
    label: 'Heun++',
    tip: '2nd-order predictor-corrector solver (2× passes/step; multi-step models only)',
    requiresMultiStep: true,
  },
  { id: 'ab2', label: 'AB2 (Ideogram 4.6)', tip: '1-NFE/step damped 2nd-order Adams-Bashforth multistep' },
];

export const SCHEDULER_OPTIONS: { id: SchedulerKind; label: string }[] = [
  { id: 'flux2', label: 'FLUX.2 Auto' },
  { id: 'beta57', label: 'Beta 5/7' },
  { id: 'beta', label: 'Beta' },
  { id: 'bong_tangent', label: 'Tangent S-Curve' },
  { id: 'linear_quadratic', label: 'Linear-Quadratic' },
  { id: 'kl_optimal', label: 'KL-Optimal' },
];

export const GUIDANCE_OPTIONS: { id: GuidanceMode; label: string; tip: string }[] = [
  { id: 'standard', label: 'Standard', tip: 'Default prompt adherence' },
  { id: 'cfg_zero_star', label: 'CFG-Zero*', tip: 'Optimized negative scaling for cleaner geometry' },
  { id: 'apg', label: 'APG', tip: 'Projected guidance that prevents oversaturation at high CFG' },
  { id: 'fresca', label: 'FreSca', tip: 'Balanced structure and fine-detail frequency scaling' },
];

export const OUTPAINT_PAD_OPTIONS: { id: OutpaintPadMode; label: string; tip: string }[] = [
  { id: 'gray_808080', label: '#808080 Gray', tip: 'Neutral mid-gray fill recommended for FLUX.3 expand' },
  { id: 'harmonic', label: 'Harmonic Laplace', tip: 'Smooth inward color continuation without mirrored edges' },
  { id: 'mirror_blur', label: 'Mirror Blur', tip: 'Softly blurred reflected border' },
];

export function defaultBlendForTask(task: EditTaskMode): EditBlendMode {
  return task === 'object_removal' ? 'multiband' : 'poisson';
}

export function isDistilledFourStep(steps: number): boolean {
  return steps <= 4;
}

export function isMiniMaxH3BelowMin(recipe: Pick<FerriteRecipe, 'model' | 'width' | 'height'>): boolean {
  return recipe.model === 'minimax-h3' && recipe.width * recipe.height < MINIMAX_H3_MIN_PIXELS;
}

export const DEFAULT_MODELS: ModelDescriptor[] = [
  { id: 'klein-4b', label: 'Klein 4B · Apache-2.0', license: 'Apache-2.0', default_quant: 'nvfp4', default_steps: 4, default_width: 1024, default_height: 1024, min_recommended_px: null, arch: 'flux2', supports_kv_ref: true, local_path: null, registered: false },
  { id: 'klein-9b-kv', label: 'Klein 9B KV', license: 'FLUX.2 Non-Commercial', default_quant: 'nvfp4', default_steps: 4, default_width: 1024, default_height: 1024, min_recommended_px: null, arch: 'flux2', supports_kv_ref: true, local_path: null, registered: false },
  { id: 'flux3', label: 'FLUX.3', license: 'FLUX.3', default_quant: 'nvfp4', default_steps: 4, default_width: 1024, default_height: 1024, min_recommended_px: null, arch: 'flux3', supports_kv_ref: false, local_path: null, registered: false },
  { id: 'dev-32b', label: 'Dev 32B', license: 'FLUX.2 Non-Commercial', default_quant: 'w4a8', default_steps: 20, default_width: 1024, default_height: 1024, min_recommended_px: null, arch: 'flux2', supports_kv_ref: true, local_path: null, registered: false },
  { id: 'seedvr2-7b-sharp', label: 'SeedVR2 7B-sharp', license: 'Apache-2.0', default_quant: 'convrot_int8', default_steps: 1, default_width: 1024, default_height: 1024, min_recommended_px: null, arch: 'seedvr2', supports_kv_ref: false, local_path: null, registered: false },
  { id: 'minimax-h3', label: 'MiniMax H3 · 4 MP', license: 'Community', default_quant: 'w4a8', default_steps: 6, default_width: 2048, default_height: 2048, min_recommended_px: MINIMAX_H3_MIN_PIXELS, arch: 'h3', supports_kv_ref: false, local_path: null, registered: false },
  { id: 'qwen-image-2.1', label: 'Qwen-Image 2.1 · Apache-2.0', license: 'Apache-2.0', default_quant: 'bf16', default_steps: 20, default_width: 1024, default_height: 1024, min_recommended_px: null, arch: 'qwen21', supports_kv_ref: true, local_path: null, registered: false },
  { id: 'ideogram-4.6-dev', label: 'Ideogram 4.6 Dev · Apache-2.0', license: 'Apache-2.0', default_quant: 'int8', default_steps: 12, default_width: 1024, default_height: 1024, min_recommended_px: null, arch: 'ideogram46', supports_kv_ref: true, local_path: null, registered: false },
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
    optical_preset: 'v42_balanced',
    pop_strength: 1.0,
    lut_cube: null,
    advanced: {
      dype: false,
      untwist: 0.0,
      detail_daemon: -0.025,
      circular_pbr: false,
      alpha_rgba: false,
      vram_mode: 'auto',
      color_fix: 'lab',
      sampler: 'euler',
      scheduler: 'flux2',
      guidance: 'standard',
      noise_color: 'white',
      noise_color_strength: 0.0,
      edit_task: 'outpaint',
      edit_blend: 'poisson',
      outpaint_pad: 'gray_808080',
      matting: {
        defringe_mlfe: true,
        guided_refine: true,
        guided_radius: 10,
        guided_eps: 0.0004,
      },
    },
  };
}

// ---------------------------------------------------------------------------
// Wave 4A — unified networked `ferrite-server` `/v1/*` protocol types.
// ---------------------------------------------------------------------------

export type StudioTheme = 'dark' | 'light';

export type ServerMode = 'local' | 'remote';

export interface ServerConnectionConfig {
  mode: ServerMode;
  url: string;
  apiKey: string;
  label: string;
}

export interface VramInfo {
  free_bytes: number;
  total_bytes: number;
  used_bytes: number;
}

export interface LoadedModelsSummary {
  dit_path: string | null;
  vae_path: string | null;
  te_path: string | null;
}

export interface ShotStoreStats {
  entries: number;
  used_bytes: number;
  max_bytes: number;
}

export interface ServerHealthV1 {
  status: string;
  version: string;
  engine_mode: EngineMode;
  tokenizer_mode: string;
  auth_required: boolean;
  queue_depth: number;
  active_job_id: string | null;
  vram: VramInfo | null;
  loaded_models: LoadedModelsSummary | null;
  prompt_cache: PromptCacheStats;
  shot_store: ShotStoreStats | null;
  uptime_s: number;
}

export interface StepProgress {
  step: number;
  total_steps: number;
  sigma: number;
  stage: string;
  elapsed_ms: number;
}

export type JobKind = 'generate' | 'upscale' | 'minimax_h3' | 'lora_fold';

export type JobStatus = 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';

export interface JobRecord {
  id: string;
  kind: JobKind;
  status: JobStatus;
  created_unix_ms: number;
  started_unix_ms: number | null;
  finished_unix_ms: number | null;
  progress: StepProgress | null;
  shot_id: string | null;
  asset_sha256: string | null;
  elapsed_ms: number | null;
  result: unknown;
  error: string | null;
}

export interface JobEvent {
  job_id: string;
  event_type: 'queued' | 'progress' | 'completed' | 'failed' | 'cancelled';
  status: JobStatus;
  progress: StepProgress | null;
  shot_id: string | null;
  asset_sha256: string | null;
  elapsed_ms: number | null;
  error: string | null;
}

export interface AssetMeta {
  sha256: string;
  bytes: number;
  content_type: string;
  url: string;
}

export interface UpscaleSettings {
  target_width: number;
  target_height: number;
  color_fix: ColorFixMode;
  seed: number;
}

// ---------------------------------------------------------------------------
// Wave FD-S4 — Pro 18-Stage GPU Color Grading Darkroom protocol types.
// Field names mirror ferrite-studio-core::color_grade::ProColorGrade / RgbHistogram256 /
// AutoBalanceResult, raw_import::ImportPhotoResponse, pipeline::{AuxPaths,AuxPathsPatch},
// ScanModelsResponse and ferrite-server embedded::LocalServerInfo EXACTLY.
// ---------------------------------------------------------------------------

/** One tone-curve knot `[x, y]` with x,y in [0,1] (serde `[f32; 2]`). */
export type CurveKnot = [number, number];

export type CurveChannel = 'curve_master' | 'curve_red' | 'curve_green' | 'curve_blue';

/** Full pro darkroom grade — exact identity default via `createDefaultProGrade()`. */
export interface ProColorGrade {
  // ---- White Balance ----
  wb_enabled: boolean;
  src_kelvin: number;
  dst_kelvin: number;
  tint_duv: number;
  wb_preserve_luma: number;
  wb_opacity: number;
  // ---- Exposure & Light ----
  exposure_ev: number;
  contrast: number;
  saturation: number;
  highlight_compress: number;
  shadow_lift: number;
  dehaze_strength: number;
  clarity_strength: number;
  local_shadow_recover: number;
  local_highlight_recover: number;
  local_detail_boost: number;
  // ---- Tone Curve (Master / R / G / B) ----
  curve_enabled: boolean;
  curve_master: CurveKnot[];
  curve_red: CurveKnot[];
  curve_green: CurveKnot[];
  curve_blue: CurveKnot[];
  curve_preserve_chroma: boolean;
  curve_opacity: number;
  // ---- 8-Band OKLCh HSL Selective ----
  hsl_enabled: boolean;
  hsl_hue_shift_deg: number[];
  hsl_chroma_scale: number[];
  hsl_luma_shift: number[];
  hsl_opacity: number;
  // ---- 3-Way Color Wheels (ASC-CDL + Split Tone) ----
  wheels_enabled: boolean;
  slope: number[];
  offset: number[];
  power: number[];
  shadow_tint: [number, number];
  mid_tint: [number, number];
  high_tint: [number, number];
  split_balance: number;
  wheels_opacity: number;
  // ---- Color Match (Reference Shot) ----
  color_match_ref_shot_id: string | null;
  color_match_luma: number;
  color_match_chroma: number;
  color_match_contrast: number;
  color_match_opacity: number;
  // ---- Editorial & Crystal Grade ----
  crystal_strength: number;
  editorial_strength: number;
  // ---- Portrait, Sculpt & Optics ----
  optical_sculpt_preset: string | null;
  optical_sculpt_opacity: number;
  freq_sep_smooth: number;
  freq_sep_clarity: number;
  skin_retouch_smooth: number;
  skin_retouch_shine: number;
  skin_blotch_preset: string | null;
  skin_blotch_opacity: number;
  lens_match_preset: string | null;
  lens_match_opacity: number;
  vignette_amount: number;
  ca_red_cyan: number;
  ca_blue_yellow: number;
  halation_strength: number;
  sharpen_micro: number;
  sharpen_macro: number;
  grain_amount: number;
  grain_size_px: number;
}

/** Exact identity / no-op grade matching Rust `ProColorGrade::default()`. */
export function createDefaultProGrade(): ProColorGrade {
  return {
    wb_enabled: false,
    src_kelvin: 6500,
    dst_kelvin: 6500,
    tint_duv: 0,
    wb_preserve_luma: 1,
    wb_opacity: 1,
    exposure_ev: 0,
    contrast: 1,
    saturation: 1,
    highlight_compress: 0,
    shadow_lift: 0,
    dehaze_strength: 0,
    clarity_strength: 0,
    local_shadow_recover: 0,
    local_highlight_recover: 0,
    local_detail_boost: 0,
    curve_enabled: false,
    curve_master: [],
    curve_red: [],
    curve_green: [],
    curve_blue: [],
    curve_preserve_chroma: false,
    curve_opacity: 1,
    hsl_enabled: false,
    hsl_hue_shift_deg: [0, 0, 0, 0, 0, 0, 0, 0],
    hsl_chroma_scale: [1, 1, 1, 1, 1, 1, 1, 1],
    hsl_luma_shift: [0, 0, 0, 0, 0, 0, 0, 0],
    hsl_opacity: 1,
    wheels_enabled: false,
    slope: [1, 1, 1],
    offset: [0, 0, 0],
    power: [1, 1, 1],
    shadow_tint: [0, 0],
    mid_tint: [0, 0],
    high_tint: [0, 0],
    split_balance: 0,
    wheels_opacity: 1,
    color_match_ref_shot_id: null,
    color_match_luma: 0.8,
    color_match_chroma: 0.85,
    color_match_contrast: 0.7,
    color_match_opacity: 0,
    crystal_strength: 0,
    editorial_strength: 0,
    optical_sculpt_preset: null,
    optical_sculpt_opacity: 0,
    freq_sep_smooth: 0,
    freq_sep_clarity: 0,
    skin_retouch_smooth: 0,
    skin_retouch_shine: 0,
    skin_blotch_preset: null,
    skin_blotch_opacity: 0,
    lens_match_preset: null,
    lens_match_opacity: 0,
    vignette_amount: 0,
    ca_red_cyan: 0,
    ca_blue_yellow: 0,
    halation_strength: 0,
    sharpen_micro: 0,
    sharpen_macro: 0,
    grain_amount: 0,
    grain_size_px: 1.4,
  };
}

/** Live 256-bin per-channel + Rec.709 luma histogram with clipping statistics. */
export interface RgbHistogram256 {
  r: number[];
  g: number[];
  b: number[];
  luma: number[];
  mean_luma: number;
  clipped_black_pct: number;
  clipped_white_pct: number;
}

/** Result of the GPU Auto Balance solver (`fdit_auto_balance_solve_f32`). */
export interface AutoBalanceResult {
  wb_gain: number[];
  exposure_scale: number;
  exposure_ev_suggested: number;
  measured_p05: number;
  measured_p50: number;
  measured_p95_skin: number;
  valid_pixels: number;
  skin_pixels: number;
  elapsed_ms: number;
}

/** Metadata DTO for one successful photo / RAW import (`POST /v1/shots/import`). */
export interface ImportPhotoResponse {
  shot_id: string;
  filename: string;
  width: number;
  height: number;
  import_mode: string;
  sha256: string;
  histogram: RgbHistogram256;
}

/** One discovered model asset from the bounded directory auto-scanner. */
export interface ScannedModelAsset {
  path: string;
  kind: string;
}

/** Result of `POST /v1/models/scan` (depth <= 3, max 4096 files). */
export interface ScanModelsResponse {
  scanned_files: number;
  truncated: boolean;
  assets: ScannedModelAsset[];
  models: ModelDescriptor[];
}

/** Snapshot of registered auxiliary asset paths (`GET /v1/models/aux`). */
export interface AuxPaths {
  vae_path: string | null;
  te_path: string | null;
  seedvr2_vae_path: string | null;
  minimax_vae_path: string | null;
  zimage_vae_path: string | null;
  moge2_path: string | null;
  ben3_path: string | null;
  qwen21_te_path: string | null;
  qwen21_vae_path: string | null;
  qwen21_tokenizer_path: string | null;
  qwen21_fun_ctrl_path: string | null;
  /** Ideogram 4.6 Dev VAE checkpoint (`ideogram46_vae_bf16.safetensors`, Wave FD-W33d). */
  ideogram46_vae_path: string | null;
}

/** Partial patch applied on top of live AuxPaths (`POST /v1/models/aux`). */
export interface AuxPathsPatch {
  vae_path?: string | null;
  te_path?: string | null;
  seedvr2_vae_path?: string | null;
  minimax_vae_path?: string | null;
  zimage_vae_path?: string | null;
  moge2_path?: string | null;
  ben3_path?: string | null;
  qwen21_te_path?: string | null;
  qwen21_vae_path?: string | null;
  qwen21_tokenizer_path?: string | null;
  qwen21_fun_ctrl_path?: string | null;
  /** Ideogram 4.6 Dev VAE checkpoint override (Wave FD-W33d). */
  ideogram46_vae_path?: string | null;
}

/** Tauri embedded loopback server info (`get_local_server_info` IPC command). */
export interface LocalServerInfo {
  url: string;
  port: number;
  token: string;
  ready: boolean;
}

/** One batch-export job item (`POST /v1/batch/export`, capped at 256 items). */
export interface BatchExportItem {
  shot_id: string;
  out_path: string;
  format: ExportFormat;
  grade?: ProColorGrade;
}

export interface BatchExportResultItem {
  shot_id: string;
  out_path: string;
  format?: ExportFormat;
  ok: boolean;
  width?: number;
  height?: number;
  elapsed_ms?: number;
  error?: string;
}

export interface BatchExportResponse {
  total: number;
  succeeded: number;
  failed: number;
  results: BatchExportResultItem[];
}

/** JSON body returned by `POST /v1/darkroom/grade-json`. */
export interface DarkroomGradeJsonResponse {
  content_type: string;
  width: number;
  height: number;
  elapsed_ms: number;
  engine_mode: EngineMode;
  histogram: RgbHistogram256;
  stages_run: string[];
  image_b64: string;
}

/** The eight OKLCh HSL selective bands in hue order. */
export const HSL_BANDS: { id: number; label: string; swatch: string }[] = [
  { id: 0, label: 'Red', swatch: '#e5484d' },
  { id: 1, label: 'Orange', swatch: '#e58e4d' },
  { id: 2, label: 'Yellow', swatch: '#e5c94d' },
  { id: 3, label: 'Green', swatch: '#5dbb63' },
  { id: 4, label: 'Cyan', swatch: '#4db9e5' },
  { id: 5, label: 'Blue', swatch: '#4d7ae5' },
  { id: 6, label: 'Violet', swatch: '#8a4de5' },
  { id: 7, label: 'Magenta', swatch: '#e54dc0' },
];

/** File extension for a batch-export format. */
export function batchExportExt(format: ExportFormat): string {
  switch (format) {
    case 'png8':
      return 'png';
    case 'jpg95':
    case 'jpg100':
      return 'jpg';
    case 'exr16':
      return 'exr';
    case 'recipe_json':
      return 'json';
  }
}
