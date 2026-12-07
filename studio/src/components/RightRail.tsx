import { useState } from 'react';
import {
  BeautyPreset,
  ColorFixMode,
  DarkroomSliders,
  EngineCapabilities,
  FerriteRecipe,
  FILM_STOCKS,
  FilmStock,
  VramMode,
} from '../types';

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
}: RightRailProps) {
  const [trayOpen, setTrayOpen] = useState(false);
  const [advancedOpen, setAdvancedOpen] = useState(false);

  const showTrayExpanded =
    recipe.mode === 'edit_ref' || trayOpen || recipe.refs.length > 0 || recipe.loras.length > 0;
  const slidersModified =
    recipe.sliders.texture !== 35 ||
    recipe.sliders.atmosphere !== 30 ||
    recipe.sliders.film_grade !== 35;

  const isFourStepDistilled = recipe.steps <= 8;

  return (
    <aside className="right-rail" aria-label="Darkroom Controls">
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
                        title="Algebraic Regular-Hadamard FWHT-256 ConvRot fold (0 ms runtime overhead)"
                      >
                        Fold ConvRot 0ms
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
                  <span className="slider-label">Untwist RoPE</span>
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
                  <span>Structure</span>
                  <span>Style</span>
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
          <div className="ratio-row mono-num">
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
              label="Detail Daemon δ"
              hint={isFourStepDistilled ? 'Clamped ±0.04 on 4-step' : 'Full Base/Dev range'}
              value={recipe.advanced.detail_daemon}
              min={isFourStepDistilled ? -0.04 : -0.12}
              max={isFourStepDistilled ? 0.04 : 0.12}
              step={0.005}
              decimals={3}
              onChange={(v) => onUpdateAdvanced({ detail_daemon: v })}
            />

            <div className="toggle-list">
              <ToggleRow
                label="DyPE 2K LUT"
                checked={recipe.advanced.dype}
                onChange={(dype) => onUpdateAdvanced({ dype })}
              />
              <ToggleRow
                label="Circular PBR Tile"
                checked={recipe.advanced.circular_pbr}
                onChange={(circular_pbr) => onUpdateAdvanced({ circular_pbr })}
              />
              <ToggleRow
                label="RGBA Alpha Output"
                checked={recipe.advanced.alpha_rgba}
                onChange={(alpha_rgba) => onUpdateAdvanced({ alpha_rgba })}
              />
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
                <option value="stream">Stream (&lt;350 MiB TE)</option>
              </select>
            </div>

            <div className="field-pair">
              <span className="slider-label">SeedVR2 Color Fix</span>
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
  const pct = max > min ? ((value - min) / (max - min)) * 100 : 0;
  return (
    <div className="slider-block" title={hint}>
      <div className="slider-head">
        <span className="slider-label">{label}</span>
        <span className="slider-val mono-num">
          {value.toFixed(decimals)}
          {unit}
        </span>
      </div>
      <input
        type="range"
        className="studio-slider"
        min={min}
        max={max}
        step={step}
        value={value}
        style={{
          background: `linear-gradient(to right, var(--accent) 0%, var(--accent) ${pct.toFixed(1)}%, rgba(255,255,255,0.12) ${pct.toFixed(1)}%, rgba(255,255,255,0.12) 100%)`,
        }}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </div>
  );
}

function ToggleRow({
  label,
  checked,
  onChange,
}: {
  label: string;
  checked: boolean;
  onChange: (v: boolean) => void;
}) {
  return (
    <label className="toggle-row">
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
