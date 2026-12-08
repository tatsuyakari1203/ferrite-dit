import { forwardRef, useCallback, useEffect, useImperativeHandle, useRef, useState } from 'react';
import { buildDarkroomCssFilter } from '../darkroomCanvas';
import {
  EngineMode,
  FerriteRecipe,
  FILM_STOCKS,
  isMiniMaxH3BelowMin,
  OPTICAL_PRESETS,
} from '../types';

interface DarkroomCanvasProps {
  recipe: FerriteRecipe;
  beforeUrl: string | null;
  afterUrl: string | null;
  sourceLabel: string | null;
  engineMode: EngineMode;
  lastElapsedMs: number | null;
  statusMessage: string | null;
  isShooting: boolean;
  maskBrushRadius: number;
  maskFeather: number;
  maskErase: boolean;
  maskClearSignal: number;
  /** True when the after layer is a server GPU-graded blob (CSS filter must stay off). */
  isGpuGraded?: boolean;
  /** Server-rendered GPU Darkroom preview URL (takes precedence over afterUrl). */
  gpuGradedUrl?: string | null;
  /** Real `X-Darkroom-Ms` from the server render (null for offline CSS preview). */
  darkroomMs?: number | null;
  onOpenFilePicker: () => void;
}

export interface DarkroomCanvasHandle {
  exportMaskPngBlob(): Promise<Blob | null>;
  hasMask(): boolean;
}

export const DarkroomCanvas = forwardRef<DarkroomCanvasHandle, DarkroomCanvasProps>(
  function DarkroomCanvas(
    {
      recipe,
      beforeUrl,
      afterUrl,
      sourceLabel,
      engineMode,
      lastElapsedMs,
      statusMessage,
      isShooting,
      maskBrushRadius,
      maskFeather,
      maskErase,
      maskClearSignal,
      isGpuGraded = false,
      gpuGradedUrl = null,
      darkroomMs = null,
      onOpenFilePicker,
    },
    ref,
  ) {
  const [splitPct, setSplitPct] = useState(50);
  const [splitEnabled, setSplitEnabled] = useState(true);
  const [zoomOneToOne, setZoomOneToOne] = useState(false);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [showGrid, setShowGrid] = useState(false);
  const [showHud, setShowHud] = useState(true);
  const [draggingSplit, setDraggingSplit] = useState(false);
  const [panning, setPanning] = useState(false);
  const [painting, setPainting] = useState(false);
  const panOrigin = useRef({ x: 0, y: 0, px: 0, py: 0 });
  const frameRef = useRef<HTMLDivElement>(null);
  const maskCanvasRef = useRef<HTMLCanvasElement>(null);

  const hasImage = Boolean(beforeUrl || afterUrl);
  const baseSrc = beforeUrl ?? afterUrl;
  // GPU-graded server blob wins when present; otherwise fall back to local layers.
  const gradedSrc = gpuGradedUrl ?? (afterUrl ?? beforeUrl);
  const inpaintActive = recipe.mode === 'expand_inpaint' && hasImage;
  const maskPainted = useRef(false);

  const fx = buildDarkroomCssFilter(
    recipe.sliders,
    recipe.film_stock,
    recipe.beauty_preset,
    recipe.optical_preset,
    recipe.pop_strength,
  );
  const stockLabel = FILM_STOCKS.find((s) => s.id === recipe.film_stock)?.label ?? recipe.film_stock;
  const opticalLabel =
    OPTICAL_PRESETS.find((o) => o.id === recipe.optical_preset)?.label ?? recipe.optical_preset;
  const h3BelowMin = isMiniMaxH3BelowMin(recipe);

  // Clear mask when signaled from RightRail contextual bar or when the source image changes.
  useEffect(() => {
    const cvs = maskCanvasRef.current;
    if (!cvs) return;
    const ctx = cvs.getContext('2d');
    if (ctx) ctx.clearRect(0, 0, cvs.width, cvs.height);
    maskPainted.current = false;
  }, [maskClearSignal, baseSrc]);

  // Reset pan when leaving 1:1 zoom.
  useEffect(() => {
    if (!zoomOneToOne) setPan({ x: 0, y: 0 });
  }, [zoomOneToOne]);

  // Keyboard shortcuts (`G` grid, `I` EXIF HUD, `Z` 1:1 zoom, `\` toggle split wipe).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'TEXTAREA' || tag === 'INPUT' || tag === 'SELECT') return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === 'g' || e.key === 'G') setShowGrid((v) => !v);
      else if (e.key === 'i' || e.key === 'I') setShowHud((v) => !v);
      else if (e.key === 'z' || e.key === 'Z') setZoomOneToOne((v) => !v);
      else if (e.key === '\\') setSplitEnabled((v) => !v);
      else if (e.key === 'ArrowLeft' && splitEnabled && hasImage) {
        setSplitPct((v) => Math.max(0, v - (e.shiftKey ? 10 : 2)));
      } else if (e.key === 'ArrowRight' && splitEnabled && hasImage) {
        setSplitPct((v) => Math.min(100, v + (e.shiftKey ? 10 : 2)));
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [splitEnabled, hasImage]);

  const updateSplitFromClientX = useCallback((clientX: number) => {
    const el = frameRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplitPct(Math.min(100, Math.max(0, pct)));
  }, []);

  useEffect(() => {
    if (!draggingSplit) return;
    const onMove = (e: PointerEvent) => updateSplitFromClientX(e.clientX);
    const onUp = () => setDraggingSplit(false);
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    return () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };
  }, [draggingSplit, updateSplitFromClientX]);

  useEffect(() => {
    if (!panning) return;
    const onMove = (e: PointerEvent) => {
      setPan({
        x: panOrigin.current.px + (e.clientX - panOrigin.current.x),
        y: panOrigin.current.py + (e.clientY - panOrigin.current.y),
      });
    };
    const onUp = () => setPanning(false);
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    return () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };
  }, [panning]);

  const paintAt = useCallback(
    (clientX: number, clientY: number) => {
      const cvs = maskCanvasRef.current;
      if (!cvs) return;
      const rect = cvs.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const x = ((clientX - rect.left) / rect.width) * cvs.width;
      const y = ((clientY - rect.top) / rect.height) * cvs.height;
      const ctx = cvs.getContext('2d');
      if (!ctx) return;
      const r = Math.max(4, maskBrushRadius * (cvs.width / rect.width));
      const innerR = r * Math.max(0, 1 - maskFeather / 100);
      ctx.save();
      ctx.globalCompositeOperation = maskErase ? 'destination-out' : 'source-over';
      const grad = ctx.createRadialGradient(x, y, innerR, x, y, r);
      grad.addColorStop(0, maskErase ? 'rgba(0,0,0,1)' : 'rgba(229, 169, 82, 0.52)');
      grad.addColorStop(1, maskErase ? 'rgba(0,0,0,0)' : 'rgba(229, 169, 82, 0)');
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
      maskPainted.current = true;
    },
    [maskBrushRadius, maskFeather, maskErase],
  );

  useImperativeHandle(
    ref,
    () => ({
      hasMask: () => maskPainted.current,
      exportMaskPngBlob: async () => {
        const cvs = maskCanvasRef.current;
        if (!cvs || !maskPainted.current) return null;
        const ctx = cvs.getContext('2d');
        if (!ctx) return null;
        const src = ctx.getImageData(0, 0, cvs.width, cvs.height);
        const out = document.createElement('canvas');
        out.width = cvs.width;
        out.height = cvs.height;
        const octx = out.getContext('2d');
        if (!octx) return null;
        const img = octx.createImageData(cvs.width, cvs.height);
        for (let i = 0; i < src.data.length; i += 4) {
          const painted = src.data[i + 3] > 0;
          img.data[i] = painted ? 255 : 0;
          img.data[i + 1] = painted ? 255 : 0;
          img.data[i + 2] = painted ? 255 : 0;
          img.data[i + 3] = 255;
        }
        octx.putImageData(img, 0, 0);
        return await new Promise<Blob | null>((resolve) =>
          out.toBlob((b) => resolve(b), 'image/png'),
        );
      },
    }),
    [],
  );

  return (
    <section className="canvas-stage" aria-label="Darkroom Viewer">
      {/* Subtle floating viewer toolbar (top-left) */}
      <div className="canvas-tools">
        <button
          type="button"
          className={`tool-chip ${splitEnabled ? 'is-on' : ''}`}
          disabled={!hasImage}
          onClick={() => setSplitEnabled((v) => !v)}
          title="Before / After split wipe (\)"
        >
          Split
        </button>
        <button
          type="button"
          className={`tool-chip mono-num ${zoomOneToOne ? 'is-on' : ''}`}
          disabled={!hasImage}
          onClick={() => setZoomOneToOne((v) => !v)}
          title="Toggle 1:1 native zoom & pan (Z)"
        >
          {zoomOneToOne ? '1:1' : 'Fit'}
        </button>
        <button
          type="button"
          className={`tool-chip ${showGrid ? 'is-on' : ''}`}
          onClick={() => setShowGrid((v) => !v)}
          title="Rule-of-thirds composition grid (G)"
        >
          Grid
        </button>
        <button
          type="button"
          className={`tool-chip ${showHud ? 'is-on' : ''}`}
          onClick={() => setShowHud((v) => !v)}
          title="Recipe / EXIF overlay (I)"
        >
          EXIF
        </button>
      </div>

      {/* Main viewport */}
      {!hasImage ? (
        <div
          className="empty-darkroom"
          style={{
            aspectRatio: `${recipe.width} / ${recipe.height}`,
          }}
        >
          {showGrid && <GridOverlay />}
          <div className="empty-reticle">
            <svg width="36" height="36" viewBox="-34 -34 68 68" opacity="0.55" aria-hidden="true">
              <polygon
                points="0,-29 25.1,-14.5 25.1,14.5 0,29 -25.1,14.5 -25.1,-14.5"
                fill="none"
                stroke="#E5A952"
                strokeWidth="1.8"
              />
              <line x1="-10" y1="0" x2="10" y2="0" stroke="rgba(255,255,255,0.45)" strokeWidth="1" />
              <line x1="0" y1="-10" x2="0" y2="10" stroke="rgba(255,255,255,0.45)" strokeWidth="1" />
            </svg>
            <div className="empty-title">Darkroom Ready</div>
            <p className="empty-sub">
              {engineMode === 'cuda'
                ? 'Write a prompt below and press Enter to shoot, or drop a photograph / .ferrite.json anywhere.'
                : 'Drop a photograph to test live Before/After Darkroom grading, or drop ferrite_dit.dll + a .safetensors checkpoint to shoot locally.'}
            </p>
            <div className="empty-actions">
              <button type="button" className="btn-ghost" onClick={onOpenFilePicker}>
                Load Image / File…
              </button>
            </div>
            <div className="empty-hints mono-num">
              <span>{recipe.width}×{recipe.height}</span>
              <span>·</span>
              <span>.safetensors</span>
              <span>·</span>
              <span>.fditkv</span>
              <span>·</span>
              <span>.cube</span>
              <span>·</span>
              <span>.ferrite.json</span>
            </div>
          </div>
        </div>
      ) : (
        <div
          ref={frameRef}
          className={`viewer-frame ${zoomOneToOne ? 'is-zoomed' : ''} ${panning ? 'is-panning' : ''}`}
          onDoubleClick={() => setZoomOneToOne((v) => !v)}
          onPointerDown={(e) => {
            if (!zoomOneToOne || inpaintActive || draggingSplit) return;
            setPanning(true);
            panOrigin.current = { x: e.clientX, y: e.clientY, px: pan.x, py: pan.y };
          }}
        >
          <div
            className="viewer-layer-stack"
            style={{
              transform: zoomOneToOne
                ? `translate(${pan.x}px, ${pan.y}px) scale(2)`
                : undefined,
            }}
          >
            {/* BEFORE (raw linear/source negative) */}
            {baseSrc && (
              <img
                src={baseSrc}
                alt="Before Darkroom Post-FX"
                className="viewer-img"
                draggable={false}
              />
            )}

            {/* AFTER (Darkroom graded layer, clipped smoothly by splitPct) */}
            {gradedSrc && (
              <div
                className="viewer-after-wrap"
                style={{
                  clipPath: splitEnabled
                    ? `inset(0 0 0 ${splitPct.toFixed(2)}%)`
                    : 'inset(0 0 0 0)',
                }}
              >
                <img
                  src={gradedSrc}
                  alt="After Darkroom Post-FX"
                  className="viewer-img"
                  style={{ filter: isGpuGraded ? 'none' : fx.filter }}
                  draggable={false}
                />
                {!isGpuGraded && fx.tintColor !== 'transparent' && (
                  <div
                    className="fx-overlay"
                    style={{ background: fx.tintColor, mixBlendMode: 'soft-light' }}
                  />
                )}
                {!isGpuGraded && fx.halationOpacity > 0.005 && (
                  <div
                    className="fx-overlay fx-halation"
                    style={{ opacity: fx.halationOpacity }}
                  />
                )}
                {!isGpuGraded && fx.grainOpacity > 0.005 && (
                  <div
                    className="fx-overlay fx-grain"
                    style={{ opacity: fx.grainOpacity }}
                  />
                )}
              </div>
            )}

            {/* HTML5 Mask Painting Overlay (only active in Expand / Inpaint mode) */}
            {inpaintActive && (
              <canvas
                ref={maskCanvasRef}
                width={1024}
                height={1024}
                className="mask-canvas"
                onPointerDown={(e) => {
                  e.stopPropagation();
                  e.currentTarget.setPointerCapture(e.pointerId);
                  setPainting(true);
                  paintAt(e.clientX, e.clientY);
                }}
                onPointerMove={(e) => {
                  if (!painting) return;
                  paintAt(e.clientX, e.clientY);
                }}
                onPointerUp={() => setPainting(false)}
                onPointerCancel={() => setPainting(false)}
              />
            )}
          </div>

          {showGrid && <GridOverlay />}

          {splitEnabled && (
            <>
              <span className="wipe-tag wipe-before">RAW</span>
              <span className="wipe-tag wipe-after">{stockLabel}</span>
              <div
                className="wipe-divider"
                style={{ left: `${splitPct}%` }}
                role="slider"
                aria-label="Before and After split position"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={Math.round(splitPct)}
                tabIndex={0}
                onPointerDown={(e) => {
                  e.stopPropagation();
                  setDraggingSplit(true);
                  updateSplitFromClientX(e.clientX);
                }}
              >
                <div className="wipe-handle" aria-hidden="true">
                  <svg width="14" height="14" viewBox="0 0 14 14">
                    <path
                      d="M4.5 4L1.5 7L4.5 10M9.5 4L12.5 7L9.5 10"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="1.4"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                </div>
              </div>
            </>
          )}
        </div>
      )}

      {/* Subtle EXIF / Recipe HUD (top-right) */}
      {showHud && (
        <div className="exif-hud mono-num">
          <div>
            {recipe.width}×{recipe.height}
            {h3BelowMin ? ' (<4 MP soft)' : ''} · {recipe.steps}st · {recipe.quant.toUpperCase()}
          </div>
          <div>
            seed {recipe.seed} · {stockLabel} · {opticalLabel}
            {recipe.lut_cube ? ' + .cube' : ''}
          </div>
          <div>
            {lastElapsedMs !== null
              ? `${(lastElapsedMs / 1000).toFixed(3)} s CUDA`
              : engineMode === 'cuda'
                ? 'CUDA idle'
                : 'offline preview'}
            {sourceLabel ? ` · ${sourceLabel}` : ''}
          </div>
          {darkroomMs !== null && (
            <div>Darkroom {Math.round(darkroomMs)} ms</div>
          )}
        </div>
      )}

      {/* Honest status banner (only when reporting a backend response or busy state) */}
      {(isShooting || statusMessage) && (
        <div className={`status-toast ${isShooting ? 'is-busy' : ''}`} role="status">
          {isShooting ? 'Running pipeline…' : statusMessage}
        </div>
      )}
    </section>
  );
});

function GridOverlay() {
  return (
    <div className="thirds-grid" aria-hidden="true">
      <div className="thirds-v" style={{ left: '33.333%' }} />
      <div className="thirds-v" style={{ left: '66.666%' }} />
      <div className="thirds-h" style={{ top: '33.333%' }} />
      <div className="thirds-h" style={{ top: '66.666%' }} />
    </div>
  );
}
