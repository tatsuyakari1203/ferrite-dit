import { HistoryShot } from '../types';

interface FilmstripProps {
  shots: HistoryShot[];
  activeId: string | null;
  onSelect: (shot: HistoryShot) => void;
  onPinAsRef: (shot: HistoryShot) => void;
}

export function Filmstrip({ shots, activeId, onSelect, onPinAsRef }: FilmstripProps) {
  const slots = Array.from({ length: 4 }, (_, i) => shots[i] ?? null);

  return (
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
  );
}
