import { useEffect, useState } from 'react';
import {
  BeautyPreset,
  ColorFixMode,
  DarkroomSliders,
  defaultBlendForTask,
  EditBlendMode,
  EditTaskMode,
  EngineCapabilities,
  FerriteRecipe,
  FILM_STOCKS,
  FilmStock,
  GUIDANCE_OPTIONS,
  GuidanceMode,
  isDistilledFourStep,
  MattingSettings,
  ModelDescriptor,
  NoiseColorMode,
  OPTICAL_PRESETS,
  OpticalPreset,
  OUTPAINT_PAD_OPTIONS,
  OutpaintPadMode,
  ProColorGrade,
  SAMPLER_OPTIONS,
  SamplerKind,
  SCHEDULER_OPTIONS,
  SchedulerKind,
  VramMode,
} from '../types';
import { ModelScannerPanel } from './ModelScannerPanel';
import { ProDarkroomPanel } from './ProDarkroomPanel';

interface RightRailProps {
  recipe: FerriteRecipe;
  capabilities: EngineCapabilities;
  maskBrushRadius: number;
  maskFeather: number;
  maskErase: boolean;
  loraStatus: string | null;
  onSlidersChange: (sliders: DarkroomSliders) => void;
  onFilmStockChange: (stock: FilmStock) => void;
  onBeautyChange: (preset: BeautyPreset) => void;
  onClearLut: () => void;
  onOpenLutPicker: () => void;
  onOpenAssetPicker: () => void;
  onRemoveRef: (index: number) => void;
  onLoraStrengthChange: (index: number, strength: number) => void;
  onRemoveLora: (index: number) => void;
  onLoraDryRun: () => void;
  onLoraFold: () => void;
  onUpdateRecipe: (patch: Partial<FerriteRecipe>) => void;
  onUpdateAdvanced: (patch: Partial<FerriteRecipe['advanced']>) => void;
  onExpandRatio: (width: number, height: number) => void;
  onMaskBrushRadius: (v: number) => void;
  onMaskFeather: (v: number) => void;
  onMaskErase: (v: boolean) => void;
  onClearMask: () => void;
  /** Dedicated 4K–8K Upscale panel actions (upscale mode only). */
  onUpscale: (opts: { targetWidth: number; targetHeight: number; colorFix: ColorFixMode }) => void;
  isUpscaling?: boolean;
  /** Lifted upscale settings shared with App (source-dim scaling + primary button routing). */
  upscaleSettings: { width: number; height: number; colorFix: ColorFixMode };
  onUpscaleSettingsChange: (patch: Partial<{ width: number; height: number; colorFix: ColorFixMode }>) => void;
  /** Overlay drawer state for <= 1024px layouts. */
  drawerOpen?: boolean;
  onCloseDrawer?: () => void;
  /** Wave FD-S4 — Pro Color Grading Darkroom + model folder scanner wiring. */
  proGrade?: ProColorGrade;
  onProGradeChange?: (grade: ProColorGrade) => void;
  darkroomShotId?: string | null;
  darkroomCanRender?: boolean;
  onToast?: (msg: string) => void;
  onModelsScanned?: (models: ModelDescriptor[]) => void;
}

const EXPAND_RATIOS = [
  { label: '9:16', w: 864, h: 1536 },
  { label: '1:1', w: 1024, h: 1024 },
  { label: '16:9', w: 1536, h: 864 },
  { label: '21:9', w: 1792, h: 768 },
];

const BEAUTY_OPTIONS: { id: BeautyPreset; label: string; tip: string }[] = [
  { id: 'editorial_beauty', label: 'Editorial', tip: 'Silky clean limbs, crisp eyes & fabric' },
  { id: 'raw_macro', label: 'Raw Macro', tip: 'Unattenuated high-frequency micro-detail' },
  { id: 'neutral', label: 'Neutral', tip: 'Unbiased 3-band Oklab response' },
];

export function RightRail({
  recipe,
  capabilities,
  maskBrushRadius,
  maskFeather,
  maskErase,
  loraStatus,
  onSlidersChange,
  onFilmStockChange,
  onBeautyChange,
  onClearLut,
  onOpenLutPicker,
  onOpenAssetPicker,
  onRemoveRef,
  onLoraStrengthChange,
  onRemoveLora,
  onLoraDryRun,
  onLoraFold,
  onUpdateRecipe,
  onUpdateAdvanced,
  onExpandRatio,
  onMaskBrushRadius,
  onMaskFeather,
  onMaskErase,
  onClearMask,
  onUpscale,
  isUpscaling = false,
  upscaleSettings,
  onUpscaleSettingsChange,
  drawerOpen = false,
  onCloseDrawer,
  proGrade,
  onProGradeChange,
  darkroomShotId = null,
  darkroomCanRender = false,
  onToast,
  onModelsScanned,
}: RightRailProps) {
  const [trayOpen, setTrayOpen] = useState(false);

  // Close the mobile controls drawer with Escape.
  useEffect(() => {
    if (!drawerOpen || !onCloseDrawer) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onCloseDrawer();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [drawerOpen, onCloseDrawer]);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [mattingOpen, setMattingOpen] = useState(false);
  const [proDarkroomOpen, setProDarkroomOpen] = useState(false);
  const [modelsPathsOpen, setModelsPathsOpen] = useState(false);

  const showTrayExpanded =
    recipe.mode === 'edit_ref' || trayOpen || recipe.refs.length > 0 || recipe.loras.length > 0;
  const slidersModified =
    recipe.sliders.texture !== 35 ||
    recipe.sliders.atmosphere !== 30 ||
    recipe.sliders.film_grade !== 35;

  const isFourStepDistilled = isDistilledFourStep(recipe.steps);
  const isDetailClamped = recipe.steps <= 8;
  const isLegacyOptical = recipe.optical_preset === 'v41_legacy';
  const updateMatting = (patch: Partial<MattingSettings>) =>
    onUpdateAdvanced({ matting: { ...recipe.advanced.matting, ...patch } });

  const handleEditTaskChange = (edit_task: EditTaskMode) => {
    onUpdateAdvanced({
      edit_task,
      edit_blend: defaultBlendForTask(edit_task),
    });
  };

  const handleNoiseColorChange = (noise_color: NoiseColorMode) => {
    const nextStrength =
      noise_color === 'pink'
        ? recipe.advanced.noise_color_strength > 0
          ? recipe.advanced.noise_color_strength
          : 0.1
        : 0.0;
    onUpdateAdvanced({ noise_color, noise_color_strength: nextStrength });
  };

  return (
    <>
      {drawerOpen && onCloseDrawer && (
        <div
          className="drawer-backdrop rail-backdrop"
          onMouseDown={onCloseDrawer}
          aria-hidden="true"
        />
      )}
      <aside className={`right-rail ${drawerOpen ? 'is-open' : ''}`} aria-label="Darkroom Controls">
      {/* 1. Reference & LoRA Tray (always expanded in Edit & Ref; compact drawer otherwise) */}
      <section className="rail-section">
        <button
          type="button"
          className="rail-accordion-head"
          onClick={() => setTrayOpen((v) => !v)}
          aria-expanded={showTrayExpanded}
        >
          <span className="rail-title">
            References & LoRA
            {(recipe.refs.length > 0 || recipe.loras.length > 0) && (
              <span className="rail-count mono-num">
                {recipe.refs.length + recipe.loras.length}
              </span>
            )}
          </span>
          <span className="rail-chevron">{showTrayExpanded ? '−' : '+'}</span>
        </button>

        {showTrayExpanded && (
          <div className="rail-body">
            {recipe.refs.length === 0 && recipe.loras.length === 0 ? (
              <button type="button" className="drop-slot" onClick={onOpenAssetPicker}>
                <span>Drop photo, .fditkv, or LoRA .safetensors</span>
              </button>
            ) : (
              <>
                {recipe.refs.map((r, i) => (
                  <div key={`${r.path}-${i}`} className="asset-row">
                    {r.previewUrl ? (
                      <img src={r.previewUrl} alt={r.name} className="asset-thumb" />
                    ) : (
                      <span className="asset-badge mono-num">
                        {r.kind === 'fdit_kv' ? 'KV' : 'IMG'}
                      </span>
                    )}
                    <span className="asset-name" title={r.path}>
                      {r.name}
                    </span>
                    <button
                      type="button"
                      className="icon-remove"
                      onClick={() => onRemoveRef(i)}
                      aria-label={`Remove ${r.name}`}
                    >
                      ×
                    </button>
                  </div>
                ))}

                {recipe.loras.map((l, i) => (
                  <div key={`${l.path}-${i}`} className="lora-item">
                    <div className="asset-row">
                      <span className={`asset-badge mono-num ${l.folded ? 'is-accent' : ''}`}>
                        {l.folded ? '0ms' : 'LoRA'}
                      </span>
                      <span className="asset-name" title={l.path}>
                        {l.name}
                      </span>
                      <span className="slider-val mono-num">{l.strength.toFixed(2)}</span>
                      <button
                        type="button"
                        className="icon-remove"
                        onClick={() => onRemoveLora(i)}
                        aria-label={`Remove ${l.name}`}
                      >
                        ×
                      </button>
                    </div>
                    <input
                      type="range"
                      className="studio-slider is-compact"
                      min={0}
                      max={1.5}
                      step={0.05}
                      value={l.strength}
                      onChange={(e) => onLoraStrengthChange(i, Number(e.target.value))}
                      aria-label={`${l.name} strength`}
                    />
                  </div>
                ))}

                <div className="tray-actions">
                  <button type="button" className="btn-rail-ghost" onClick={onOpenAssetPicker}>
                    + Add
                  </button>
                  {recipe.loras.length > 0 && (
                    <>
                      <button
                        type="button"
                        className="btn-rail-ghost"
                        onClick={onLoraDryRun}
                        title="Fast header-only compatibility check (0 B VRAM)"
                      >
                        Check
                      </button>
                      <button
                        type="button"
                        className="btn-rail-accent"
                        onClick={onLoraFold}
                        title="Fold rotation into base weights for zero-overhead inference"
                      >
                        Optimize LoRA
                      </button>
                    </>
                  )}
                </div>
              </>
            )}

            {loraStatus && <div className="rail-note">{loraStatus}</div>}

            {(recipe.mode === 'edit_ref' || recipe.refs.length > 0) && (
              <div className="slider-block" style={{ marginTop: 10 }}>
                <div className="slider-head">
                  <span className="slider-label">Style Freedom</span>
                  <span className="slider-val mono-num">
                    {recipe.advanced.untwist.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  className="studio-slider"
                  min={0}
                  max={1}
                  step={0.05}
                  value={recipe.advanced.untwist}
                  onChange={(e) => onUpdateAdvanced({ untwist: Number(e.target.value) })}
                />
                <div className="slider-poles">
                  <span>Keep Layout</span>
                  <span>Free Style</span>
                </div>
              </div>
            )}
          </div>
        )}
      </section>

      {/* 2. Contextual Expand / Inpaint Bar (ONLY when Expand / Inpaint mode active) */}
      {recipe.mode === 'expand_inpaint' && (
        <section className="rail-section">
          <div className="rail-section-head">
            <span className="rail-title">Expand & Mask</span>
            <button type="button" className="link-reset" onClick={onClearMask}>
              Clear
            </button>
          </div>
          <div className="seg-group" role="radiogroup" aria-label="Edit Task">
            <button
              type="button"
              role="radio"
              aria-checked={recipe.advanced.edit_task === 'outpaint'}
              className={`seg-btn ${recipe.advanced.edit_task === 'outpaint' ? 'is-active' : ''}`}
              title="Extend frame borders (defaults to MG Poisson blending)"
              onClick={() => handleEditTaskChange('outpaint')}
            >
              Expand
            </button>
            <button
              type="button"
              role="radio"
              aria-checked={recipe.advanced.edit_task === 'object_removal'}
              className={`seg-btn ${recipe.advanced.edit_task === 'object_removal' ? 'is-active' : ''}`}
              title="Erase painted object cleanly (defaults to Multi-Band blending)"
              onClick={() => handleEditTaskChange('object_removal')}
            >
              Remove Object
            </button>
          </div>

          {recipe.advanced.edit_task === 'outpaint' && (
            <div className="ratio-row mono-num" style={{ marginTop: 8 }}>
              {EXPAND_RATIOS.map((r) => {
                const active = recipe.width === r.w && recipe.height === r.h;
                return (
                  <button
                    key={r.label}
                    type="button"
                    className={`seg-btn ${active ? 'is-active' : ''}`}
                    onClick={() => onExpandRatio(r.w, r.h)}
                  >
                    {r.label}
                  </button>
                );
              })}
            </div>
          )}

          <div className="seg-group" style={{ marginTop: 8 }}>
            <button
              type="button"
              className={`seg-btn ${!maskErase ? 'is-active' : ''}`}
              onClick={() => onMaskErase(false)}
            >
              Paint Mask
            </button>
            <button
              type="button"
              className={`seg-btn ${maskErase ? 'is-active' : ''}`}
              onClick={() => onMaskErase(true)}
            >
              Erase
            </button>
          </div>
          <SliderRow
            label="Brush Radius"
            value={maskBrushRadius}
            unit="px"
            min={8}
            max={140}
            step={2}
            onChange={onMaskBrushRadius}
          />
          <SliderRow
            label="Feather"
            value={maskFeather}
            unit="%"
            min={0}
            max={100}
            step={5}
            onChange={onMaskFeather}
          />

          <div className="rail-subgroup">
            <div className="slider-head">
              <span className="slider-label">Seam Blend</span>
              <span className="rail-sub">
                {recipe.advanced.edit_task === 'outpaint' ? 'MG Poisson rec.' : 'Multi-Band rec.'}
              </span>
            </div>
            <div className="seg-group" role="radiogroup" aria-label="Seam Blend Mode">
              <button
                type="button"
                role="radio"
                aria-checked={recipe.advanced.edit_blend === 'poisson'}
                className={`seg-btn ${recipe.advanced.edit_blend === 'poisson' ? 'is-active' : ''}`}
                title="Smooth gradient-domain illumination matching — ideal for sky & canvas expand"
                onClick={() => onUpdateAdvanced({ edit_blend: 'poisson' as EditBlendMode })}
              >
                MG Poisson
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={recipe.advanced.edit_blend === 'multiband'}
                className={`seg-btn ${recipe.advanced.edit_blend === 'multiband' ? 'is-active' : ''}`}
                title="Frequency-separated seamless pyramid — ideal for localized object removal"
                onClick={() => onUpdateAdvanced({ edit_blend: 'multiband' as EditBlendMode })}
              >
                Multi-Band
              </button>
            </div>

            {recipe.advanced.edit_task === 'outpaint' && (
              <div className="field-pair" style={{ marginTop: 8 }}>
                <span className="slider-label">Border Fill</span>
                <select
                  className="rail-select is-compact"
                  aria-label="Outpaint Border Fill"
                  value={recipe.advanced.outpaint_pad}
                  onChange={(e) =>
                    onUpdateAdvanced({ outpaint_pad: e.target.value as OutpaintPadMode })
                  }
                >
                  {OUTPAINT_PAD_OPTIONS.map((opt) => (
                    <option key={opt.id} value={opt.id} title={opt.tip}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </div>
            )}
          </div>
        </section>
      )}

      {/* 3. Darkroom — EXACT 3 Primary Sliders per Council R2 */}
      <section className="rail-section">
        <div className="rail-section-head">
          <span className="rail-title">Darkroom</span>
          <span className="rail-sub mono-num">
            {capabilities.darkroom_fx ? 'FP16 · <8ms' : 'Preview'}
            {slidersModified && (
              <button
                type="button"
                className="link-reset"
                style={{ marginLeft: 8 }}
                onClick={() => onSlidersChange({ texture: 35, atmosphere: 30, film_grade: 35 })}
              >
                Reset
              </button>
            )}
          </span>
        </div>

        <SliderRow
          label="Texture"
          hint="Oklab pores + L-only CMOS grain"
          value={recipe.sliders.texture}
          min={0}
          max={100}
          step={1}
          onChange={(v) => onSlidersChange({ ...recipe.sliders, texture: v })}
        />
        <SliderRow
          label="Atmosphere"
          hint="Linear Pro-Mist + red halation"
          value={recipe.sliders.atmosphere}
          min={0}
          max={100}
          step={1}
          onChange={(v) => onSlidersChange({ ...recipe.sliders, atmosphere: v })}
        />
        <SliderRow
          label="Film Grade"
          hint="Stock matrix + AgX roll-off"
          value={recipe.sliders.film_grade}
          min={0}
          max={100}
          step={1}
          onChange={(v) => onSlidersChange({ ...recipe.sliders, film_grade: v })}
        />
      </section>

      {/* 4. Film Stock + Custom .cube LUT */}
      <section className="rail-section">
        <div className="rail-section-head">
          <span className="rail-title">Film Stock</span>
          <button type="button" className="link-reset" onClick={onOpenLutPicker}>
            + .cube
          </button>
        </div>
        <select
          className="rail-select"
          aria-label="Film Stock"
          value={recipe.film_stock}
          onChange={(e) => onFilmStockChange(e.target.value as FilmStock)}
        >
          {FILM_STOCKS.map((s) => (
            <option key={s.id} value={s.id}>
              {s.label} — {s.note}
            </option>
          ))}
        </select>

        {recipe.lut_cube && (
          <div className="asset-row" style={{ marginTop: 8 }}>
            <span className="asset-badge is-accent mono-num">LUT</span>
            <span className="asset-name" title={recipe.lut_cube}>
              {recipe.lut_cube.split(/[/\\]/).pop()}
            </span>
            <button
              type="button"
              className="icon-remove"
              onClick={onClearLut}
              aria-label="Remove .cube LUT"
            >
              ×
            </button>
          </div>
        )}
      </section>

      {/* 5. Skin Preset */}
      <section className="rail-section">
        <div className="rail-section-head">
          <span className="rail-title">Skin Preset</span>
        </div>
        <div className="seg-group" role="radiogroup" aria-label="Skin Preset">
          {BEAUTY_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              role="radio"
              aria-checked={recipe.beauty_preset === opt.id}
              className={`seg-btn ${recipe.beauty_preset === opt.id ? 'is-active' : ''}`}
              title={opt.tip}
              onClick={() => onBeautyChange(opt.id)}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </section>

      {/* 5b. Optical Depth — V4.2 3D-Pop */}
      <section className="rail-section">
        <div className="rail-section-head">
          <span className="rail-title">3D-Pop Finish</span>
          {!isLegacyOptical && recipe.pop_strength !== 1.0 && (
            <button
              type="button"
              className="link-reset"
              onClick={() => onUpdateRecipe({ pop_strength: 1.0 })}
            >
              Reset
            </button>
          )}
        </div>
        <div className="seg-group" role="radiogroup" aria-label="Optical Finish Preset">
          {OPTICAL_PRESETS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              role="radio"
              aria-checked={recipe.optical_preset === opt.id}
              className={`seg-btn ${recipe.optical_preset === opt.id ? 'is-active' : ''}`}
              title={opt.tip}
              onClick={() => onUpdateRecipe({ optical_preset: opt.id as OpticalPreset })}
            >
              {opt.shortLabel}
            </button>
          ))}
        </div>
        {isLegacyOptical ? (
          <div className="rail-hint">Neutral V4.1 finish · 3D-Pop bypassed</div>
        ) : (
          <SliderRow
            label="3D-Pop Strength"
            hint="Mid-tone sculptural relief with gentle shadow anchor and skin protection"
            value={recipe.pop_strength}
            min={0.0}
            max={1.5}
            step={0.05}
            decimals={2}
            onChange={(v) => onUpdateRecipe({ pop_strength: v })}
          />
        )}
      </section>

      {/* 5b. Dedicated 4K–8K Upscale Panel (upscale mode only) */}
      {recipe.mode === 'upscale' && (
        <section className="rail-section">
          <span className="rail-title">4K–8K Upscale</span>
          <div className="seg-group" role="radiogroup" aria-label="Upscale preset" style={{ marginTop: 8 }}>
            {[
              { mult: 2, label: '2x' },
              { mult: 4, label: '4x' },
              { w: 3840, h: 2160, label: '4K' },
              { w: 7680, h: 4320, label: '8K' },
            ].map((p) => {
              // Scale multiplier presets from the SOURCE image dimensions, snapped to multiples of 16.
              const snap = (v: number) => Math.max(16, Math.round(v / 16) * 16);
              const pw = 'w' in p && p.w !== undefined ? snap(p.w) : snap(recipe.width * p.mult!);
              const ph = 'h' in p && p.h !== undefined ? snap(p.h) : snap(recipe.height * p.mult!);
              const active = upscaleSettings.width === pw && upscaleSettings.height === ph;
              return (
                <button
                  key={p.label}
                  type="button"
                  className={`seg-btn ${active ? 'is-active' : ''}`}
                  title={`${pw}×${ph}`}
                  onClick={() => onUpscaleSettingsChange({ width: pw, height: ph })}
                >
                  {p.label}
                </button>
              );
            })}
          </div>
          <div className="field-pair" style={{ marginTop: 8 }}>
            <span className="slider-label">Width</span>
            <input
              type="number"
              className="text-input is-compact mono-num"
              min={16}
              step={16}
              value={upscaleSettings.width}
              onChange={(e) =>
                onUpscaleSettingsChange({
                  width: Math.max(16, Math.round(Number(e.target.value) / 16) * 16),
                })
              }
              aria-label="Upscale width (multiple of 16)"
            />
          </div>
          <div className="field-pair">
            <span className="slider-label">Height</span>
            <input
              type="number"
              className="text-input is-compact mono-num"
              min={16}
              step={16}
              value={upscaleSettings.height}
              onChange={(e) =>
                onUpscaleSettingsChange({
                  height: Math.max(16, Math.round(Number(e.target.value) / 16) * 16),
                })
              }
              aria-label="Upscale height (multiple of 16)"
            />
          </div>
          <div className="field-pair">
            <span className="slider-label">Color Match</span>
            <select
              className="rail-select is-compact"
              value={upscaleSettings.colorFix}
              onChange={(e) => onUpscaleSettingsChange({ colorFix: e.target.value as ColorFixMode })}
              aria-label="Upscale color match"
            >
              <option value="wavelet">Wavelet</option>
              <option value="lab">Lab</option>
              <option value="adain">AdaIN</option>
            </select>
          </div>
          <button
            type="button"
            className="btn-accent"
            style={{ marginTop: 10, width: '100%' }}
            disabled={isUpscaling}
            onClick={() =>
              onUpscale({
                targetWidth: upscaleSettings.width,
                targetHeight: upscaleSettings.height,
                colorFix: upscaleSettings.colorFix,
              })
            }
          >
            {isUpscaling ? 'Upscaling…' : 'Upscale Current Image'}
          </button>
        </section>
      )}

      {/* 5c. Wave FD-S4 — Pro Color Grading Darkroom accordion */}
      {proGrade && onProGradeChange && (
        <section className="rail-section">
          <button
            type="button"
            className="rail-accordion-head"
            onClick={() => setProDarkroomOpen((v) => !v)}
            aria-expanded={proDarkroomOpen}
          >
            <span className="rail-title">Pro Darkroom Grade</span>
            <span className="rail-chevron">{proDarkroomOpen ? '−' : '+'}</span>
          </button>
          {proDarkroomOpen && (
            <div className="rail-body">
              <ProDarkroomPanel
                shotId={darkroomShotId}
                canRender={darkroomCanRender}
                grade={proGrade}
                onGradeChange={onProGradeChange}
                onToast={onToast ?? (() => {})}
              />
            </div>
          )}
        </section>
      )}

      {/* 5d. Wave FD-S4 — Model Folder Auto-Scanner + Aux Paths accordion */}
      {onToast && (
        <section className="rail-section">
          <button
            type="button"
            className="rail-accordion-head"
            onClick={() => setModelsPathsOpen((v) => !v)}
            aria-expanded={modelsPathsOpen}
          >
            <span className="rail-title">Models &amp; Paths</span>
            <span className="rail-chevron">{modelsPathsOpen ? '−' : '+'}</span>
          </button>
          {modelsPathsOpen && (
            <div className="rail-body">
              <ModelScannerPanel
                onToast={onToast}
                onModelsScanned={onModelsScanned ?? (() => {})}
              />
            </div>
          )}
        </section>
      )}

      {/* 6. Collapsed Advanced Accordion */}
      <section className="rail-section rail-section-last">
        <button
          type="button"
          className="rail-accordion-head"
          onClick={() => setAdvancedOpen((v) => !v)}
          aria-expanded={advancedOpen}
        >
          <span className="rail-title">Advanced</span>
          <span className="rail-chevron">{advancedOpen ? '−' : '+'}</span>
        </button>

        {advancedOpen && (
          <div className="rail-body">
            <SliderRow
              label="Steps"
              value={recipe.steps}
              min={1}
              max={50}
              step={1}
              onChange={(v) => onUpdateRecipe({ steps: v })}
            />
            <SliderRow
              label="Denoise"
              value={recipe.denoise}
              min={0.1}
              max={1.0}
              step={0.02}
              decimals={2}
              onChange={(v) => onUpdateRecipe({ denoise: v })}
            />
            <SliderRow
              label="Detail Tuning"
              hint={isDetailClamped ? 'Safe ±0.04 range on fast models' : 'Full multi-step detail range'}
              value={recipe.advanced.detail_daemon}
              min={isDetailClamped ? -0.04 : -0.12}
              max={isDetailClamped ? 0.04 : 0.12}
              step={0.005}
              decimals={3}
              onChange={(v) => onUpdateAdvanced({ detail_daemon: v })}
            />

            <div className="rail-subgroup">
              <div className="rail-sublabel">Sampling & Noise</div>
              <div className="field-pair">
                <span className="slider-label">Sampler</span>
                <select
                  className="rail-select is-compact"
                  aria-label="Sampler"
                  value={
                    isFourStepDistilled && recipe.advanced.sampler === 'res_2s'
                      ? 'euler'
                      : recipe.advanced.sampler
                  }
                  onChange={(e) => onUpdateAdvanced({ sampler: e.target.value as SamplerKind })}
                >
                  {SAMPLER_OPTIONS.map((opt) => {
                    const blocked = Boolean(opt.requiresMultiStep && isFourStepDistilled);
                    return (
                      <option key={opt.id} value={opt.id} disabled={blocked} title={opt.tip}>
                        {blocked ? `${opt.label} (>4 steps)` : opt.label}
                      </option>
                    );
                  })}
                </select>
              </div>

              <div className="field-pair">
                <span className="slider-label">Schedule</span>
                <select
                  className="rail-select is-compact"
                  aria-label="Scheduler"
                  value={recipe.advanced.scheduler}
                  onChange={(e) => onUpdateAdvanced({ scheduler: e.target.value as SchedulerKind })}
                >
                  {SCHEDULER_OPTIONS.map((opt) => (
                    <option key={opt.id} value={opt.id}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </div>

              {isFourStepDistilled ? (
                <div className="rail-hint">
                  4-step fast mode · CFG-Zero*, APG &amp; RES-2S available above 4 steps
                </div>
              ) : (
                <div className="field-pair">
                  <span className="slider-label">Guidance</span>
                  <select
                    className="rail-select is-compact"
                    aria-label="Guidance Mode"
                    value={recipe.advanced.guidance}
                    onChange={(e) => onUpdateAdvanced({ guidance: e.target.value as GuidanceMode })}
                  >
                    {GUIDANCE_OPTIONS.map((opt) => (
                      <option key={opt.id} value={opt.id} title={opt.tip}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </div>
              )}

              <div className="field-pair" style={{ marginTop: 6 }}>
                <span className="slider-label">Initial Noise</span>
                <div
                  className="seg-group seg-compact"
                  role="radiogroup"
                  aria-label="Initial Noise Spectrum"
                >
                  <button
                    type="button"
                    role="radio"
                    aria-checked={recipe.advanced.noise_color === 'white'}
                    className={`seg-btn ${recipe.advanced.noise_color === 'white' ? 'is-active' : ''}`}
                    title="Standard isotropic Gaussian noise"
                    onClick={() => handleNoiseColorChange('white')}
                  >
                    White
                  </button>
                  <button
                    type="button"
                    role="radio"
                    aria-checked={recipe.advanced.noise_color === 'pink'}
                    className={`seg-btn ${recipe.advanced.noise_color === 'pink' ? 'is-active' : ''}`}
                    title="Subtle 1/f multi-scale noise for richer broad tonal depth"
                    onClick={() => handleNoiseColorChange('pink')}
                  >
                    Pink
                  </button>
                </div>
              </div>

              {recipe.advanced.noise_color === 'pink' && (
                <SliderRow
                  label="Pink Noise Blend"
                  hint="Balanced 1/f multi-scale noise weight (0.00–0.20)"
                  value={recipe.advanced.noise_color_strength}
                  min={0.0}
                  max={0.2}
                  step={0.01}
                  decimals={2}
                  onChange={(v) => onUpdateAdvanced({ noise_color_strength: v })}
                />
              )}
            </div>

            <div className="toggle-list">
              <ToggleRow
                label="High-Res Scaling (2K+)"
                checked={recipe.advanced.dype}
                onChange={(dype) => onUpdateAdvanced({ dype })}
              />
              <ToggleRow
                label="Seamless Tile"
                checked={recipe.advanced.circular_pbr}
                onChange={(circular_pbr) => onUpdateAdvanced({ circular_pbr })}
              />
              <ToggleRow
                label="Transparent RGBA"
                checked={recipe.advanced.alpha_rgba}
                onChange={(alpha_rgba) => {
                  onUpdateAdvanced({ alpha_rgba });
                  if (alpha_rgba) setMattingOpen(false);
                }}
              />
              {recipe.advanced.alpha_rgba && (
                <div className="matting-block">
                  <button
                    type="button"
                    className="rail-accordion-head matting-head"
                    onClick={() => setMattingOpen((v) => !v)}
                    aria-expanded={mattingOpen}
                  >
                    <span className="rail-sublabel" style={{ marginBottom: 0 }}>
                      Edge Cleanup
                    </span>
                    <span className="rail-chevron">{mattingOpen ? '−' : '+'}</span>
                  </button>
                  {mattingOpen && (
                    <div className="matting-body">
                      <ToggleRow
                        label="Color Defringe"
                        hint="Removes background tint halo from hair, fur & glass (Germer MLFE v2)"
                        checked={recipe.advanced.matting.defringe_mlfe}
                        onChange={(defringe_mlfe) => updateMatting({ defringe_mlfe })}
                      />
                      <ToggleRow
                        label="Hair Edge Refine"
                        hint="Snaps soft cutout mask onto fine strands (He Guided Filter)"
                        checked={recipe.advanced.matting.guided_refine}
                        onChange={(guided_refine) => updateMatting({ guided_refine })}
                      />
                      {recipe.advanced.matting.guided_refine && (
                        <>
                          <SliderRow
                            label="Edge Radius"
                            hint="Guided filter search window in pixels (default 10 px)"
                            value={recipe.advanced.matting.guided_radius}
                            unit="px"
                            min={1}
                            max={32}
                            step={1}
                            onChange={(guided_radius) => updateMatting({ guided_radius })}
                          />
                          <SliderRow
                            label="Edge Softness"
                            hint="Guided filter epsilon — lower snaps finer hair strands"
                            value={recipe.advanced.matting.guided_eps}
                            min={0.0001}
                            max={0.005}
                            step={0.0001}
                            decimals={4}
                            onChange={(guided_eps) => updateMatting({ guided_eps })}
                          />
                        </>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>

            <div className="field-pair">
              <span className="slider-label">VRAM Mode</span>
              <select
                className="rail-select is-compact"
                value={recipe.advanced.vram_mode}
                onChange={(e) => onUpdateAdvanced({ vram_mode: e.target.value as VramMode })}
              >
                <option value="auto">Auto</option>
                <option value="resident">Resident</option>
                <option value="stream">Stream (&lt;350 MiB)</option>
              </select>
            </div>

            <div className="field-pair">
              <span className="slider-label">Upscale Color Match</span>
              <select
                className="rail-select is-compact"
                value={recipe.advanced.color_fix}
                onChange={(e) => onUpdateAdvanced({ color_fix: e.target.value as ColorFixMode })}
              >
                <option value="lab">CIELAB</option>
                <option value="wavelet">Wavelet</option>
                <option value="adain">AdaIN</option>
              </select>
            </div>
          </div>
        )}
      </section>
      </aside>
    </>
  );
}

interface SliderRowProps {
  label: string;
  hint?: string;
  value: number;
  min: number;
  max: number;
  step: number;
  decimals?: number;
  unit?: string;
  onChange: (v: number) => void;
}

function SliderRow({
  label,
  hint,
  value,
  min,
  max,
  step,
  decimals = 0,
  unit = '',
  onChange,
}: SliderRowProps) {
  const safeVal = Number.isFinite(value) ? value : min;
  const pct = Math.min(100, Math.max(0, max > min ? ((safeVal - min) / (max - min)) * 100 : 0));
  return (
    <div className="slider-block" title={hint}>
      <div className="slider-head">
        <span className="slider-label">{label}</span>
        <span className="slider-val mono-num">
          {safeVal.toFixed(decimals)}
          {unit}
        </span>
      </div>
      <input
        type="range"
        className="studio-slider"
        min={min}
        max={max}
        step={step}
        value={safeVal}
        style={{
          background: `linear-gradient(to right, var(--accent) 0%, var(--accent) ${pct.toFixed(1)}%, var(--slider-track) ${pct.toFixed(1)}%, var(--slider-track) 100%)`,
        }}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </div>
  );
}

function ToggleRow({
  label,
  hint,
  checked,
  onChange,
}: {
  label: string;
  hint?: string;
  checked: boolean;
  onChange: (v: boolean) => void;
}) {
  return (
    <label className="toggle-row" title={hint}>
      <span className="slider-label">{label}</span>
      <input
        type="checkbox"
        className="studio-switch"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
      />
    </label>
  );
}
