import { useCallback, useRef } from 'react';
import { ProColorGrade } from '../types';

interface ColorWheelsProps {
  grade: ProColorGrade;
  onChange: (patch: Partial<ProColorGrade>) => void;
}

const CHANNEL_LABELS = ['R', 'G', 'B'] as const;
const CHANNEL_COLORS = ['#e5484d', '#5dbb63', '#4d7ae5'] as const;

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

/** One draggable split-tone tint pad (shadow / mid / highlight), values in [-1, 1]. */
function TintPad({
  label,
  value,
  onChange,
}: {
  label: string;
  value: [number, number];
  onChange: (v: [number, number]) => void;
}) {
  const ref = useRef<SVGSVGElement>(null);

  const handlePointer = useCallback(
    (e: React.PointerEvent<SVGSVGElement>) => {
      const rect = ref.current?.getBoundingClientRect();
      if (!rect || rect.width === 0) return;
      const x = clamp(((e.clientX - rect.left) / rect.width) * 2 - 1, -1, 1);
      const y = clamp(1 - ((e.clientY - rect.top) / rect.height) * 2, -1, 1);
      onChange([Number(x.toFixed(3)), Number(y.toFixed(3))]);
    },
    [onChange],
  );

  return (
    <div className="wheel-pad-wrap">
      <span className="slider-label">{label}</span>
      <svg
        ref={ref}
        viewBox="-50 -50 100 100"
        className="wheel-pad"
        onPointerDown={(e) => {
          (e.target as Element).setPointerCapture?.(e.pointerId);
          handlePointer(e);
        }}
        onPointerMove={(e) => {
          if (e.buttons & 1) handlePointer(e);
        }}
        aria-label={`${label} tint pad`}
      >
        <circle cx={0} cy={0} r={46} className="wheel-ring" />
        <circle cx={0} cy={0} r={23} className="wheel-ring" />
        <line x1={-46} y1={0} x2={46} y2={0} className="wheel-axis" />
        <line x1={0} y1={-46} x2={0} y2={46} className="wheel-axis" />
        <circle cx={value[0] * 46} cy={-value[1] * 46} r={7} className="wheel-handle" />
      </svg>
      <span className="slider-val mono-num">
        {value[0].toFixed(2)} / {value[1].toFixed(2)}
      </span>
    </div>
  );
}

/** One ASC-CDL stage row (Slope / Offset / Power) with per-channel R/G/B sliders. */
function CdlRow({
  label,
  hint,
  values,
  min,
  max,
  step,
  onChange,
}: {
  label: string;
  hint: string;
  values: number[];
  min: number;
  max: number;
  step: number;
  onChange: (next: number[]) => void;
}) {
  return (
    <div className="cdl-row" title={hint}>
      <span className="slider-label">{label}</span>
      {CHANNEL_LABELS.map((ch, i) => (
        <label key={ch} className="cdl-channel">
          <span className="cdl-ch-label mono-num" style={{ color: CHANNEL_COLORS[i] }}>
            {ch}
          </span>
          <input
            type="range"
            className="studio-slider is-compact"
            min={min}
            max={max}
            step={step}
            value={values[i] ?? (min + max) / 2}
            onChange={(e) => {
              const next = [...values];
              next[i] = Number(e.target.value);
              onChange(next);
            }}
            aria-label={`${label} ${ch}`}
          />
          <span className="slider-val mono-num">{(values[i] ?? 0).toFixed(2)}</span>
        </label>
      ))}
    </div>
  );
}

/** 3-way Color Wheels: split-tone tint pads + full ASC-CDL slope / offset / power per RGB. */
export function ColorWheels({ grade, onChange }: ColorWheelsProps) {
  return (
    <div className="color-wheels">
      <div className="wheel-pads">
        <TintPad label="Shadows" value={grade.shadow_tint} onChange={(v) => onChange({ shadow_tint: v })} />
        <TintPad label="Mids" value={grade.mid_tint} onChange={(v) => onChange({ mid_tint: v })} />
        <TintPad label="Highlights" value={grade.high_tint} onChange={(v) => onChange({ high_tint: v })} />
      </div>

      <CdlRow
        label="Gain · Slope"
        hint="Per-channel ASC-CDL gain multiplier (0.20–4.00)"
        values={grade.slope}
        min={0.2}
        max={4.0}
        step={0.01}
        onChange={(slope) => onChange({ slope })}
      />
      <CdlRow
        label="Lift · Offset"
        hint="Per-channel additive black lift (−0.50–0.50)"
        values={grade.offset}
        min={-0.5}
        max={0.5}
        step={0.005}
        onChange={(offset) => onChange({ offset })}
      />
      <CdlRow
        label="Gamma · Power"
        hint="Per-channel ASC-CDL gamma power (0.20–4.00)"
        values={grade.power}
        min={0.2}
        max={4.0}
        step={0.01}
        onChange={(power) => onChange({ power })}
      />

      <div className="field-pair">
        <span className="slider-label">Split Balance</span>
        <input
          type="range"
          className="studio-slider is-compact"
          min={-1}
          max={1}
          step={0.01}
          value={grade.split_balance}
          onChange={(e) => onChange({ split_balance: Number(e.target.value) })}
          aria-label="Split tone balance"
        />
        <span className="slider-val mono-num">{grade.split_balance.toFixed(2)}</span>
      </div>

      <div className="field-pair">
        <span className="slider-label">Wheels Opacity</span>
        <input
          type="range"
          className="studio-slider is-compact"
          min={0}
          max={1}
          step={0.01}
          value={grade.wheels_opacity}
          onChange={(e) => onChange({ wheels_opacity: Number(e.target.value) })}
          aria-label="Color wheels opacity"
        />
        <span className="slider-val mono-num">{grade.wheels_opacity.toFixed(2)}</span>
      </div>

      <button
        type="button"
        className="link-reset"
        onClick={() =>
          onChange({ slope: [1, 1, 1], offset: [0, 0, 0], power: [1, 1, 1] })
        }
      >
        Reset CDL to identity
      </button>
    </div>
  );
}