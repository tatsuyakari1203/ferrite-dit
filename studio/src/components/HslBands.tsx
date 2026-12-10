import { useState } from 'react';
import { HSL_BANDS, ProColorGrade } from '../types';

interface HslBandsProps {
  grade: ProColorGrade;
  onChange: (patch: Partial<ProColorGrade>) => void;
}

function setAt(arr: number[], idx: number, v: number): number[] {
  const next = [...arr];
  next[idx] = v;
  return next;
}

/** 8-band OKLCh HSL selective color editor (hue shift / chroma scale / luma shift per band). */
export function HslBands({ grade, onChange }: HslBandsProps) {
  const [band, setBand] = useState(0);

  return (
    <div className="hsl-bands">
      <div className="hsl-band-tabs" role="tablist" aria-label="OKLCh hue band">
        {HSL_BANDS.map((b) => (
          <button
            key={b.id}
            type="button"
            role="tab"
            aria-selected={band === b.id}
            title={b.label}
            className={`hsl-band-tab ${band === b.id ? 'is-active' : ''}`}
            style={{ background: b.swatch }}
            onClick={() => setBand(b.id)}
          >
            <span className="hsl-band-label">{b.label}</span>
          </button>
        ))}
      </div>

      <div className="rail-sublabel mono-num">Band · {HSL_BANDS[band].label}</div>

      <div className="field-pair">
        <span className="slider-label">Hue Shift</span>
        <input
          type="range"
          className="studio-slider is-compact"
          min={-45}
          max={45}
          step={0.5}
          value={grade.hsl_hue_shift_deg[band] ?? 0}
          onChange={(e) =>
            onChange({ hsl_hue_shift_deg: setAt(grade.hsl_hue_shift_deg, band, Number(e.target.value)) })
          }
          aria-label={`${HSL_BANDS[band].label} hue shift degrees`}
        />
        <span className="slider-val mono-num">
          {(grade.hsl_hue_shift_deg[band] ?? 0).toFixed(1)}°
        </span>
      </div>

      <div className="field-pair">
        <span className="slider-label">Chroma Scale</span>
        <input
          type="range"
          className="studio-slider is-compact"
          min={0}
          max={2}
          step={0.01}
          value={grade.hsl_chroma_scale[band] ?? 1}
          onChange={(e) =>
            onChange({ hsl_chroma_scale: setAt(grade.hsl_chroma_scale, band, Number(e.target.value)) })
          }
          aria-label={`${HSL_BANDS[band].label} chroma scale`}
        />
        <span className="slider-val mono-num">{(grade.hsl_chroma_scale[band] ?? 1).toFixed(2)}</span>
      </div>

      <div className="field-pair">
        <span className="slider-label">Luma Shift</span>
        <input
          type="range"
          className="studio-slider is-compact"
          min={-0.3}
          max={0.3}
          step={0.005}
          value={grade.hsl_luma_shift[band] ?? 0}
          onChange={(e) =>
            onChange({ hsl_luma_shift: setAt(grade.hsl_luma_shift, band, Number(e.target.value)) })
          }
          aria-label={`${HSL_BANDS[band].label} luma shift`}
        />
        <span className="slider-val mono-num">{(grade.hsl_luma_shift[band] ?? 0).toFixed(3)}</span>
      </div>

      <div className="field-pair">
        <span className="slider-label">HSL Opacity</span>
        <input
          type="range"
          className="studio-slider is-compact"
          min={0}
          max={1}
          step={0.01}
          value={grade.hsl_opacity}
          onChange={(e) => onChange({ hsl_opacity: Number(e.target.value) })}
          aria-label="HSL selective opacity"
        />
        <span className="slider-val mono-num">{grade.hsl_opacity.toFixed(2)}</span>
      </div>

      <button
        type="button"
        className="link-reset"
        onClick={() =>
          onChange({
            hsl_hue_shift_deg: [0, 0, 0, 0, 0, 0, 0, 0],
            hsl_chroma_scale: [1, 1, 1, 1, 1, 1, 1, 1],
            hsl_luma_shift: [0, 0, 0, 0, 0, 0, 0, 0],
          })
        }
      >
        Reset all bands to identity
      </button>
    </div>
  );
}