import { ExportFormat, HistoryShot, ProColorGrade } from '../types';

interface FilmstripProps {
  shots: HistoryShot[];
  activeId: string | null;
  onSelect: (shot: HistoryShot) => void;
  onPinAsRef: (shot: HistoryShot) => void;
  /** Wave FD-S4 — grade clipboard + Copy / Paste / Sync Grade / Batch Export actions. */
  gradeClipboard: ProColorGrade | null;
  onCopyGrade: () => void;
  onPasteGrade: (shot: HistoryShot) => void;
  onSyncGradeAll: () => void;
  onBatchExport: (format: ExportFormat) => void;
  batchExporting?: boolean;
}

const BATCH_FORMATS: { id: ExportFormat; label: string }[] = [
  { id: 'jpg100', label: 'Jpg100' },
  { id: 'png8', label: 'Png8' },
  { id: 'jpg95', label: 'Jpg95' },
];

export function Filmstrip({
  shots,
  activeId,
  onSelect,
  onPinAsRef,
  gradeClipboard,
  onCopyGrade,
  onPasteGrade,
  onSyncGradeAll,
  onBatchExport,
  batchExporting = false,
}: FilmstripProps) {
  const slots = Array.from({ length: 4 }, (_, i) => shots[i] ?? null);

  return (
    <div className="filmstrip-wrap">
      <div className="filmstrip-toolbar mono-num" aria-label="Filmstrip grade tools">
        <button type="button" className="btn-rail-ghost is-compact" onClick={onCopyGrade} title="Copy the active shot's Pro Color Grade to the clipboard">
          Copy Grade
        </button>
        <button
          type="button"
          className="btn-rail-ghost is-compact"
          disabled={!gradeClipboard}
          onClick={() => {
            const target = shots.find((s) => s.id === activeId) ?? shots[0];
            if (target) onPasteGrade(target);
          }}
          title="Paste the copied grade onto the active shot"
        >
          Paste Grade
        </button>
        <button
          type="button"
          className="btn-rail-ghost is-compact"
          disabled={!gradeClipboard || shots.filter((s) => s.shotId).length === 0}
          onClick={onSyncGradeAll}
          title="Sync the copied grade across every server-backed shot"
        >
          Sync Grade All
        </button>
        <span className="filmstrip-sep" aria-hidden="true" />
        {BATCH_FORMATS.map((f) => (
          <button
            key={f.id}
            type="button"
            className="btn-rail-ghost is-compact"
            disabled={batchExporting || shots.filter((s) => s.shotId).length === 0}
            onClick={() => onBatchExport(f.id)}
            title={`Batch export every server-backed shot as ${f.label}`}
          >
            {batchExporting ? 'Exporting…' : f.label}
          </button>
        ))}
      </div>

      <div className="filmstrip" aria-label="History Filmstrip (4-up)">
        {slots.map((shot, idx) =>
          shot ? (
            <div
              key={shot.id}
              className={`film-cell ${shot.id === activeId ? 'is-active' : ''}`}
              role="button"
              tabIndex={0}
              onClick={() => onSelect(shot)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  onSelect(shot);
                }
              }}
              title={`${shot.sourceLabel} · seed ${shot.recipe.seed} (${shot.recipe.width}×${shot.recipe.height})`}
            >
              {shot.afterUrl || shot.beforeUrl ? (
                <img
                  src={shot.afterUrl ?? shot.beforeUrl ?? ''}
                  alt={shot.sourceLabel}
                  className="film-thumb"
                  draggable={false}
                />
              ) : (
                <div className="film-placeholder mono-num">
                  <span>{shot.engineMode === 'offline' ? 'RECIPE' : 'SHOT'}</span>
                  <span className="film-seed">#{shot.recipe.seed % 10000}</span>
                </div>
              )}
              <div className="film-meta mono-num">
                <span className="film-tag">{shot.recipe.seed % 100000}</span>
                {shot.grade && (
                  <span className="film-grade-badge" title="Pro Color Grade attached — paste/sync available">
                    GRD
                  </span>
                )}
                {(shot.afterUrl || shot.beforeUrl) && (
                  <button
                    type="button"
                    className="film-pin"
                    title="Pin as Reference in Edit & Ref"
                    onClick={(e) => {
                      e.stopPropagation();
                      onPinAsRef(shot);
                    }}
                  >
                    Ref+
                  </button>
                )}
              </div>
            </div>
          ) : (
            <div key={`empty-${idx}`} className="film-cell is-empty mono-num">
              <span>0{idx + 1}</span>
            </div>
          ),
        )}
      </div>
    </div>
  );
}