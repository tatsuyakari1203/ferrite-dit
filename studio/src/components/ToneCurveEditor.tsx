import { useCallback, useRef, useState } from 'react';
import { CurveChannel, CurveKnot, ProColorGrade } from '../types';

interface ToneCurveEditorProps {
  grade: ProColorGrade;
  onChange: (channel: CurveChannel, knots: CurveKnot[]) => void;
}

const CHANNELS: { id: CurveChannel; label: string; color: string }[] = [
  { id: 'curve_master', label: 'Master', color: 'var(--accent)' },
  { id: 'curve_red', label: 'R', color: '#e5484d' },
  { id: 'curve_green', label: 'G', color: '#5dbb63' },
  { id: 'curve_blue', label: 'B', color: '#4d7ae5' },
];

const SIZE = 208; // SVG user units (square unit grid).
const MAX_KNOTS = 16; // FDIT_TONE_CURVE_MAX_KNOTS contract cap.

const IDENTITY: CurveKnot[] = [
  [0, 0],
  [1, 1],
];

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

/** Interactive per-channel tone-curve editor (drag knots, click to add, double-click to remove). */
export function ToneCurveEditor({ grade, onChange }: ToneCurveEditorProps) {
  const [channel, setChannel] = useState<CurveChannel>('curve_master');
  const [dragIdx, setDragIdx] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);

  const knots = grade[channel].length >= 2 ? grade[channel] : IDENTITY;

  const toUnit = useCallback((e: { clientX: number; clientY: number }): [number, number] => {
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect || rect.width === 0 || rect.height === 0) return [0.5, 0.5];
    const x = clamp((e.clientX - rect.left) / rect.width, 0, 1);
    const y = clamp(1 - (e.clientY - rect.top) / rect.height, 0, 1);
    return [x, y];
  }, []);

  const commit = useCallback(
    (next: CurveKnot[]) => {
      // Enforce the C ABI contract: strictly increasing x with endpoints exactly {0, 1}.
      const sorted = [...next].sort((a, b) => a[0] - b[0]);
      const fixed: CurveKnot[] = sorted.map((k, i) => {
        if (i === 0) return [0, clamp(k[1], 0, 1)];
        if (i === sorted.length - 1) return [1, clamp(k[1], 0, 1)];
        return [k[0], clamp(k[1], 0, 1)];
      });
      for (let i = 1; i < fixed.length; i++) {
        if (fixed[i][0] <= fixed[i - 1][0]) fixed[i][0] = fixed[i - 1][0] + 0.002;
      }
      onChange(channel, fixed);
    },
    [channel, onChange],
  );

  const handlePointerMove = useCallback(
    (e: React.PointerEvent<SVGSVGElement>) => {
      if (dragIdx === null) return;
      const [x, y] = toUnit(e);
      const next: CurveKnot[] = knots.map((k, i) => (i === dragIdx ? [x, y] : k));
      commit(next);
    },
    [dragIdx, knots, toUnit, commit],
  );

  const handleAddKnot = useCallback(
    (e: React.MouseEvent<SVGSVGElement>) => {
      if (knots.length >= MAX_KNOTS) return;
      const [x, y] = toUnit(e);
      if (x <= 0.005 || x >= 0.995) return; // endpoints are fixed anchors.
      commit([...knots, [x, y]]);
    },
    [knots, toUnit, commit],
  );

  const handleRemoveKnot = useCallback(
    (idx: number) => {
      if (idx === 0 || idx === knots.length - 1) return; // keep both endpoints.
      if (knots.length <= 2) return;
      commit(knots.filter((_, i) => i !== idx));
    },
    [knots, commit],
  );

  const pathD = knots
    .map((k, i) => `${i === 0 ? 'M' : 'L'}${(k[0] * SIZE).toFixed(2)},${((1 - k[1]) * SIZE).toFixed(2)}`)
    .join(' ');

  const activeColor = CHANNELS.find((c) => c.id === channel)?.color ?? 'var(--accent)';

  return (
    <div className="tone-curve-editor">
      <div className="seg-group seg-compact" role="tablist" aria-label="Tone curve channel">
        {CHANNELS.map((c) => (
          <button
            key={c.id}
            type="button"
            role="tab"
            aria-selected={channel === c.id}
            className={`seg-btn ${channel === c.id ? 'is-active' : ''}`}
            onClick={() => setChannel(c.id)}
          >
            {c.label}
          </button>
        ))}
        <button
          type="button"
          className="link-reset"
          style={{ marginLeft: 'auto' }}
          onClick={() => onChange(channel, [])}
          title="Reset this channel curve to identity"
        >
          Reset
        </button>
      </div>
      <svg
        ref={svgRef}
        viewBox={`0 0 ${SIZE} ${SIZE}`}
        className="tone-curve-svg"
        onPointerMove={handlePointerMove}
        onPointerUp={() => setDragIdx(null)}
        onPointerLeave={() => setDragIdx(null)}
        onClick={handleAddKnot}
        aria-label={`${channel} tone curve`}
      >
        {[0.25, 0.5, 0.75].map((g) => (
          <g key={g}>
            <line x1={g * SIZE} y1={0} x2={g * SIZE} y2={SIZE} className="curve-grid" />
            <line x1={0} y1={g * SIZE} x2={SIZE} y2={g * SIZE} className="curve-grid" />
          </g>
        ))}
        <line x1={0} y1={SIZE} x2={SIZE} y2={0} className="curve-identity" />
        <path d={pathD} fill="none" stroke={activeColor} strokeWidth={2} strokeLinejoin="round" />
        {knots.map((k, i) => (
          <circle
            key={`${channel}-${i}`}
            cx={k[0] * SIZE}
            cy={(1 - k[1]) * SIZE}
            r={i === dragIdx ? 7 : 5.5}
            className="curve-knot"
            fill={activeColor}
            onPointerDown={(e) => {
              e.stopPropagation();
              (e.target as Element).setPointerCapture?.(e.pointerId);
              setDragIdx(i);
            }}
            onDoubleClick={(e) => {
              e.stopPropagation();
              handleRemoveKnot(i);
            }}
          >
            <title>{`x ${k[0].toFixed(3)} · y ${k[1].toFixed(3)} — drag to move, double-click to remove`}</title>
          </circle>
        ))}
      </svg>
      <div className="rail-hint mono-num">
        {knots.length}/{MAX_KNOTS} knots · click curve to add · double-click knot to remove
      </div>
    </div>
  );
}