import { useMemo } from 'react';
import { RgbHistogram256 } from '../types';

interface HistogramViewProps {
  histogram: RgbHistogram256 | null;
}

const W = 256;
const H = 72;

/** Log-scaled polyline points for one 256-bin channel over the shared viewBox. */
function channelPath(bins: number[], maxLog: number): string {
  let d = `M0,${H}`;
  for (let i = 0; i < bins.length && i < W; i++) {
    const v = bins[i];
    const y = v > 0 ? H - (Math.log1p(v) / maxLog) * (H - 2) : H;
    d += ` L${i},${y.toFixed(2)}`;
  }
  d += ` L${W - 1},${H} Z`;
  return d;
}

/** Live 256-bin RGB + Rec.709 luma histogram with clipping statistics readout. */
export function HistogramView({ histogram }: HistogramViewProps) {
  const paths = useMemo(() => {
    if (!histogram) return null;
    const peak = Math.max(1, ...histogram.r, ...histogram.g, ...histogram.b, ...histogram.luma);
    const maxLog = Math.log1p(peak);
    return {
      r: channelPath(histogram.r, maxLog),
      g: channelPath(histogram.g, maxLog),
      b: channelPath(histogram.b, maxLog),
      luma: channelPath(histogram.luma, maxLog),
    };
  }, [histogram]);

  if (!histogram || !paths) {
    return (
      <div className="histogram-view is-empty mono-num">
        <span>No histogram — import or generate a shot first.</span>
      </div>
    );
  }

  return (
    <div className="histogram-view" aria-label="Live 256-bin RGB histogram">
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="histogram-svg">
        {[64, 128, 192].map((x) => (
          <line key={x} x1={x} y1={0} x2={x} y2={H} className="histogram-grid" />
        ))}
        <path d={paths.luma} className="histogram-luma" />
        <path d={paths.r} className="histogram-r" />
        <path d={paths.g} className="histogram-g" />
        <path d={paths.b} className="histogram-b" />
      </svg>
      <div className="histogram-stats mono-num">
        <span>μL {(histogram.mean_luma ?? 0).toFixed(1)}</span>
        <span className={histogram.clipped_black_pct > 0 ? 'is-warn' : ''}>
          BLK {histogram.clipped_black_pct.toFixed(2)}%
        </span>
        <span className={histogram.clipped_white_pct > 0 ? 'is-warn' : ''}>
          WHT {histogram.clipped_white_pct.toFixed(2)}%
        </span>
      </div>
    </div>
  );
}