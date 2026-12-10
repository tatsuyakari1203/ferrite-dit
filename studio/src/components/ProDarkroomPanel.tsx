import { useCallback, useEffect, useRef, useState } from 'react';
import {
  autoBalanceApi,
  darkroomGradeJsonApi,
  fetchShotHistogramApi,
} from '../api';
import { createDefaultProGrade, ProColorGrade, RgbHistogram256 } from '../types';
import { ColorWheels } from './ColorWheels';
import { HistogramView } from './HistogramView';
import { HslBands } from './HslBands';
import { ToneCurveEditor } from './ToneCurveEditor';

interface ProDarkroomPanelProps {
  /** Server-side stored shot id for the active image (null when nothing is gradeable). */
  shotId: string | null;
  /** True when a ferrite-server (embedded loopback or remote) is reachable. */
  canRender: boolean;
  grade: ProColorGrade;
  onGradeChange: (grade: ProColorGrade) => void;
  onToast: (msg: string) => void;
}

interface GradeTelemetry {
  elapsedMs: number;
  engineMode: string;
  stagesRun: string[];
}

function base64ToBlob(b64: string, contentType: string): Blob {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Blob([bytes], { type: contentType });
}

/** Complete Pro 18-Stage GPU Color Grading Darkroom panel. */
export function ProDarkroomPanel({ shotId, canRender, grade, onGradeChange, onToast }: ProDarkroomPanelProps) {
  const [histogram, setHistogram] = useState<RgbHistogram256 | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [telemetry, setTelemetry] = useState<GradeTelemetry | null>(null);
  const [rendering, setRendering] = useState(false);
  const [balancing, setBalancing] = useState(false);
  const previewUrlRef = useRef<string | null>(null);

  const patch = useCallback(
    (p: Partial<ProColorGrade>) => onGradeChange({ ...grade, ...p }),
    [grade, onGradeChange],
  );

  // Live histogram of the active stored shot.
  useEffect(() => {
    if (!shotId || !canRender) {
      setHistogram(null);
      return;
    }
    let cancelled = false;
    void fetchShotHistogramApi(shotId)
      .then((h) => {
        if (!cancelled) setHistogram(h);
      })
      .catch(() => {
        if (!cancelled) setHistogram(null);
      });
    return () => {
      cancelled = true;
    };
  }, [shotId, canRender]);

  // Debounced full Pro Color Grade render → live preview + telemetry + histogram refresh.
  useEffect(() => {
    if (!shotId || !canRender) {
      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current);
        previewUrlRef.current = null;
      }
      setPreviewUrl(null);
      setTelemetry(null);
      return;
    }
    const ctrl = new AbortController();
    let cancelled = false;
    setRendering(true);
    const id = window.setTimeout(() => {
      darkroomGradeJsonApi(shotId, grade)
        .then((res) => {
          if (cancelled || ctrl.signal.aborted) return;
          const blob = base64ToBlob(res.image_b64, res.content_type);
          const url = URL.createObjectURL(blob);
          if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
          previewUrlRef.current = url;
          setPreviewUrl(url);
          setTelemetry({
            elapsedMs: res.elapsed_ms,
            engineMode: res.engine_mode,
            stagesRun: res.stages_run,
          });
          if (res.histogram) setHistogram(res.histogram);
        })
        .catch(() => {
          if (!cancelled) setTelemetry(null);
        })
        .finally(() => {
          if (!cancelled) setRendering(false);
        });
    }, 160);
    return () => {
      cancelled = true;
      window.clearTimeout(id);
      ctrl.abort();
    };
  }, [shotId, canRender, grade]);

  useEffect(
    () => () => {
      if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
    },
    [],
  );

  const handleAutoBalance = useCallback(async () => {
    if (!shotId) {
      onToast('Auto Balance requires an active server shot.');
      return;
    }
    setBalancing(true);
    try {
      const res = await autoBalanceApi(shotId);
      const ev = Math.min(8, Math.max(-8, res.exposure_ev_suggested));
      onGradeChange({ ...grade, exposure_ev: Number(ev.toFixed(3)) });
      onToast(
        `Auto Balance · EV ${res.exposure_ev_suggested.toFixed(2)} · WB gain ${res.wb_gain
          .map((g) => g.toFixed(3))
          .join('/')} · p50 ${res.measured_p50.toFixed(3)} (${res.elapsed_ms.toFixed(1)} ms)`,
      );
    } catch (err) {
      onToast(`Auto Balance failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setBalancing(false);
    }
  }, [shotId, grade, onGradeChange, onToast]);

  return (
    <div className="pro-darkroom-panel">
      <HistogramView histogram={histogram} />

      {previewUrl && (
        <img src={previewUrl} alt="Pro color grade preview" className="pro-grade-preview" />
      )}

      <div className="pro-grade-telemetry mono-num">
        {rendering ? (
          <span>Grading…</span>
        ) : telemetry ? (
          <>
            <span>{telemetry.elapsedMs.toFixed(1)} ms</span>
            <span>{telemetry.engineMode}</span>
            <span title={telemetry.stagesRun.join(', ')}>{telemetry.stagesRun.length} stages</span>
          </>
        ) : (
          <span>{canRender && shotId ? 'Awaiting render…' : 'Connect a server shot to grade.'}</span>
        )}
      </div>

      <div className="rail-actions-row">
        <button type="button" className="btn-rail-ghost" disabled={balancing} onClick={() => void handleAutoBalance()}>
          {balancing ? 'Balancing…' : 'Auto Balance'}
        </button>
        <button type="button" className="btn-rail-ghost" onClick={() => onGradeChange(createDefaultProGrade())}>
          Reset Grade
        </button>
      </div>

      {/* White Balance */}
      <div className="rail-subgroup">
        <div className="rail-sublabel">White Balance</div>
        <label className="toggle-row">
          <span className="slider-label">WB Enabled</span>
          <input type="checkbox" className="studio-switch" checked={grade.wb_enabled} onChange={(e) => patch({ wb_enabled: e.target.checked })} />
        </label>
        <div className="field-pair">
          <span className="slider-label">Src Kelvin</span>
          <input type="range" className="studio-slider is-compact" min={2000} max={25000} step={10} value={grade.src_kelvin} onChange={(e) => patch({ src_kelvin: Number(e.target.value) })} aria-label="Source kelvin" />
          <span className="slider-val mono-num">{grade.src_kelvin.toFixed(0)}K</span>
        </div>
        <div className="field-pair">
          <span className="slider-label">Dst Kelvin</span>
          <input type="range" className="studio-slider is-compact" min={2000} max={25000} step={10} value={grade.dst_kelvin} onChange={(e) => patch({ dst_kelvin: Number(e.target.value) })} aria-label="Target kelvin" />
          <span className="slider-val mono-num">{grade.dst_kelvin.toFixed(0)}K</span>
        </div>
        <div className="field-pair">
          <span className="slider-label">Tint Duv</span>
          <input type="range" className="studio-slider is-compact" min={-0.05} max={0.05} step={0.001} value={grade.tint_duv} onChange={(e) => patch({ tint_duv: Number(e.target.value) })} aria-label="Tint duv" />
          <span className="slider-val mono-num">{grade.tint_duv.toFixed(3)}</span>
        </div>
      </div>

      {/* Exposure & Light */}
      <div className="rail-subgroup">
        <div className="rail-sublabel">Exposure &amp; Light</div>
        {(
          [
            ['Exposure EV', 'exposure_ev', -8, 8, 0.01, 2],
            ['Contrast', 'contrast', 0.25, 2.5, 0.01, 2],
            ['Saturation', 'saturation', 0, 2.5, 0.01, 2],
            ['Highlight Compress', 'highlight_compress', 0, 1, 0.01, 2],
            ['Shadow Lift', 'shadow_lift', -0.5, 0.5, 0.005, 3],
            ['Dehaze', 'dehaze_strength', -1, 1, 0.01, 2],
            ['Clarity', 'clarity_strength', 0, 1, 0.01, 2],
            ['Local Shadow Recover', 'local_shadow_recover', 0, 1, 0.01, 2],
            ['Local Highlight Recover', 'local_highlight_recover', 0, 1, 0.01, 2],
            ['Local Detail Boost', 'local_detail_boost', 0, 1, 0.01, 2],
          ] as [string, keyof ProColorGrade, number, number, number, number][]
        ).map(([label, key, min, max, step, dec]) => (
          <div className="field-pair" key={key}>
            <span className="slider-label">{label}</span>
            <input
              type="range"
              className="studio-slider is-compact"
              min={min}
              max={max}
              step={step}
              value={grade[key] as number}
              onChange={(e) => patch({ [key]: Number(e.target.value) } as Partial<ProColorGrade>)}
              aria-label={label}
            />
            <span className="slider-val mono-num">{(grade[key] as number).toFixed(dec)}</span>
          </div>
        ))}
      </div>

      {/* Tone Curve */}
      <div className="rail-subgroup">
        <div className="rail-sublabel">Tone Curve</div>
        <label className="toggle-row">
          <span className="slider-label">Curve Enabled</span>
          <input type="checkbox" className="studio-switch" checked={grade.curve_enabled} onChange={(e) => patch({ curve_enabled: e.target.checked })} />
        </label>
        <ToneCurveEditor grade={grade} onChange={(channel, knots) => patch({ [channel]: knots } as Partial<ProColorGrade>)} />
        <div className="field-pair">
          <span className="slider-label">Curve Opacity</span>
          <input type="range" className="studio-slider is-compact" min={0} max={1} step={0.01} value={grade.curve_opacity} onChange={(e) => patch({ curve_opacity: Number(e.target.value) })} aria-label="Curve opacity" />
          <span className="slider-val mono-num">{grade.curve_opacity.toFixed(2)}</span>
        </div>
        <label className="toggle-row">
          <span className="slider-label">Preserve Chroma</span>
          <input type="checkbox" className="studio-switch" checked={grade.curve_preserve_chroma} onChange={(e) => patch({ curve_preserve_chroma: e.target.checked })} />
        </label>
      </div>

      {/* 8-Band OKLCh HSL */}
      <div className="rail-subgroup">
        <div className="rail-sublabel">8-Band OKLCh HSL</div>
        <label className="toggle-row">
          <span className="slider-label">HSL Enabled</span>
          <input type="checkbox" className="studio-switch" checked={grade.hsl_enabled} onChange={(e) => patch({ hsl_enabled: e.target.checked })} />
        </label>
        <HslBands grade={grade} onChange={patch} />
      </div>

      {/* 3-Way Color Wheels */}
      <div className="rail-subgroup">
        <div className="rail-sublabel">3-Way Color Wheels</div>
        <label className="toggle-row">
          <span className="slider-label">Wheels Enabled</span>
          <input type="checkbox" className="studio-switch" checked={grade.wheels_enabled} onChange={(e) => patch({ wheels_enabled: e.target.checked })} />
        </label>
        <ColorWheels grade={grade} onChange={patch} />
      </div>

      {/* Editorial & Optics finish */}
      <div className="rail-subgroup">
        <div className="rail-sublabel">Editorial &amp; Optics Finish</div>
        {(
          [
            ['Crystal', 'crystal_strength', 0, 2, 0.01, 2],
            ['Editorial', 'editorial_strength', 0, 1, 0.01, 2],
            ['Vignette', 'vignette_amount', -1, 1, 0.01, 2],
            ['CA Red/Cyan', 'ca_red_cyan', -1, 1, 0.01, 2],
            ['CA Blue/Yellow', 'ca_blue_yellow', -1, 1, 0.01, 2],
            ['Halation', 'halation_strength', 0, 1, 0.01, 2],
            ['Sharpen Micro', 'sharpen_micro', 0, 3, 0.01, 2],
            ['Sharpen Macro', 'sharpen_macro', 0, 2, 0.01, 2],
            ['Grain Amount', 'grain_amount', 0, 2, 0.01, 2],
            ['Grain Size', 'grain_size_px', 0.5, 5, 0.05, 2],
          ] as [string, keyof ProColorGrade, number, number, number, number][]
        ).map(([label, key, min, max, step, dec]) => (
          <div className="field-pair" key={key}>
            <span className="slider-label">{label}</span>
            <input
              type="range"
              className="studio-slider is-compact"
              min={min}
              max={max}
              step={step}
              value={grade[key] as number}
              onChange={(e) => patch({ [key]: Number(e.target.value) } as Partial<ProColorGrade>)}
              aria-label={label}
            />
            <span className="slider-val mono-num">{(grade[key] as number).toFixed(dec)}</span>
          </div>
        ))}
      </div>
    </div>
  );
}