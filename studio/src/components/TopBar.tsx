import { useEffect, useRef, useState } from 'react';
import {
  EngineCapabilities,
  ExportFormat,
  FerriteRecipe,
  isMiniMaxH3BelowMin,
  ModelDescriptor,
  RESOLUTION_PRESETS,
  StudioMode,
  StudioTheme,
} from '../types';

interface TopBarProps {
  recipe: FerriteRecipe;
  models: ModelDescriptor[];
  capabilities: EngineCapabilities;
  hasImage: boolean;
  theme: StudioTheme;
  serverLabel: string;
  vramSummary: string | null;
  queueCount: number;
  queueStepBadge: string | null;
  onModeChange: (mode: StudioMode) => void;
  onModelChange: (modelId: string) => void;
  onResolutionChange: (width: number, height: number, enableDype?: boolean) => void;
  onExport: (format: ExportFormat) => void;
  onImportRecipeClick: () => void;
  onToggleTheme: () => void;
  onOpenServerModal: () => void;
  onOpenQueue: () => void;
  onToggleControls: () => void;
}

const MODES: { id: StudioMode; label: string }[] = [
  { id: 'create', label: 'Create' },
  { id: 'edit_ref', label: 'Edit & Ref' },
  { id: 'expand_inpaint', label: 'Expand / Inpaint' },
  { id: 'upscale', label: '4K–8K Upscale' },
];

/** Zero-jargon display labels for resolution presets (types.ts stays frozen). */
function resLabel(p: { id: string; shortLabel: string }): string {
  if (p.id === '2k-dype') return '2K Ultra';
  if (p.id === '8k-o1') return '8K Studio';
  return p.shortLabel;
}

export function TopBar({
  recipe,
  models,
  capabilities,
  hasImage,
  theme,
  serverLabel,
  vramSummary,
  queueCount,
  queueStepBadge,
  onModeChange,
  onModelChange,
  onResolutionChange,
  onExport,
  onImportRecipeClick,
  onToggleTheme,
  onOpenServerModal,
  onOpenQueue,
  onToggleControls,
}: TopBarProps) {
  const [exportOpen, setExportOpen] = useState(false);
  const exportRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onDown = (e: MouseEvent) => {
      if (exportRef.current && !exportRef.current.contains(e.target as Node)) {
        setExportOpen(false);
      }
    };
    window.addEventListener('mousedown', onDown);
    return () => window.removeEventListener('mousedown', onDown);
  }, []);

  const currentResKey =
    RESOLUTION_PRESETS.find((p) => p.width === recipe.width && p.height === recipe.height)?.id ??
    'custom';

  const h3BelowMin = isMiniMaxH3BelowMin(recipe);
  const online = capabilities.engine_mode === 'cuda';

  return (
    <header className="topbar">
      <div className="topbar-left">
        <div className="brand" title="Ferrite Studio — Professional CUDA Darkroom">
          <svg width="24" height="24" viewBox="-34 -34 68 68" aria-hidden="true">
            <polygon
              points="0,-29 25.1,-14.5 25.1,14.5 0,29 -25.1,14.5 -25.1,-14.5"
              fill="#11161F"
              stroke="#E5A952"
              strokeWidth="2.8"
              strokeLinejoin="round"
            />
            <polygon points="0,-17.5 15.2,-8.75 0,0 -15.2,-8.75" fill="#FDBA74" opacity="0.95" />
            <polygon points="-15.2,-8.75 0,0 0,17.5 -15.2,8.75" fill="#E5A952" opacity="0.86" />
            <polygon points="15.2,-8.75 15.2,8.75 0,17.5 0,0" fill="#38BDF8" opacity="0.88" />
            <line x1="0" y1="-17.5" x2="0" y2="17.5" stroke="#0D1117" strokeWidth="1.6" />
            <circle cx="0" cy="0" r="2.6" fill="#F0F6FC" />
          </svg>
          <span className="brand-word">
            Ferrite<span className="brand-sub">Studio</span>
          </span>
        </div>

        <span className="topbar-sep" aria-hidden="true" />

        <nav className="mode-pills" aria-label="Studio Mode">
          {MODES.map((m) => (
            <button
              key={m.id}
              type="button"
              className={`mode-pill ${recipe.mode === m.id ? 'is-active' : ''}`}
              onClick={() => onModeChange(m.id)}
            >
              {m.label}
            </button>
          ))}
        </nav>
      </div>

      <div className="topbar-right">
        <label className="topbar-select-wrap topbar-hide-sm" title="Active model">
          <select
            className="topbar-select"
            aria-label="Model"
            value={recipe.model}
            onChange={(e) => onModelChange(e.target.value)}
          >
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.registered ? `● ${m.label}` : m.label}
              </option>
            ))}
          </select>
        </label>

        <label className="topbar-select-wrap" title="Output resolution">
          <select
            className="topbar-select mono-num"
            aria-label="Resolution"
            value={currentResKey}
            onChange={(e) => {
              const found = RESOLUTION_PRESETS.find((p) => p.id === e.target.value);
              if (found) {
                const isFlux3Native =
                  (recipe.model === 'flux3' || recipe.model.includes('flux3')) &&
                  Math.max(found.width, found.height) <= 2560;
                const useDype =
                  recipe.model === 'minimax-h3' || isFlux3Native ? false : found.enableDype;
                onResolutionChange(found.width, found.height, useDype);
              }
            }}
          >
            {RESOLUTION_PRESETS.map((p) => (
              <option key={p.id} value={p.id}>
                {resLabel(p)} · {p.width}×{p.height}
              </option>
            ))}
            {currentResKey === 'custom' && (
              <option value="custom">Custom ({recipe.width}×{recipe.height})</option>
            )}
          </select>
        </label>

        {h3BelowMin && (
          <button
            type="button"
            className="res-warn-pill mono-num topbar-hide-sm"
            onClick={() => onResolutionChange(2048, 2048, false)}
            title="This model is calibrated for 2048×2048 or larger. Click to reset."
            aria-label="Resolution below recommended minimum; click to reset to 2048 by 2048"
          >
            &lt;4 MP · Soft
          </button>
        )}

        <button
          type="button"
          className={`server-pill ${online ? 'is-online' : 'is-offline'}`}
          onClick={onOpenServerModal}
          title="Server & Engine settings"
        >
          <span className="status-dot" />
          <span className="server-pill-label">{serverLabel}</span>
          {online && vramSummary && (
            <span className="server-pill-vram mono-num">{vramSummary}</span>
          )}
        </button>

        <button
          type="button"
          className="queue-btn"
          onClick={onOpenQueue}
          title="Job queue"
          aria-label={`Job queue${queueCount > 0 ? `, ${queueCount} active` : ''}`}
        >
          <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true">
            <path
              d="M2 4h12M2 8h12M2 12h8"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.6"
              strokeLinecap="round"
            />
          </svg>
          <span className="queue-btn-label topbar-hide-sm">Queue</span>
          {queueCount > 0 && <span className="queue-badge mono-num">{queueCount}</span>}
          {queueStepBadge && <span className="queue-step mono-num">{queueStepBadge}</span>}
        </button>

        <button
          type="button"
          className="icon-toggle"
          onClick={onToggleTheme}
          title={theme === 'dark' ? 'Switch to Light theme' : 'Switch to Dark theme'}
          aria-label="Toggle theme"
        >
          {theme === 'dark' ? (
            <svg width="15" height="15" viewBox="0 0 16 16" aria-hidden="true">
              <circle cx="8" cy="8" r="3.2" fill="currentColor" />
              <g stroke="currentColor" strokeWidth="1.4" strokeLinecap="round">
                <path d="M8 1.2v1.8M8 13v1.8M1.2 8h1.8M13 8h1.8M3.2 3.2l1.3 1.3M11.5 11.5l1.3 1.3M12.8 3.2l-1.3 1.3M4.5 11.5l-1.3 1.3" />
              </g>
            </svg>
          ) : (
            <svg width="15" height="15" viewBox="0 0 16 16" aria-hidden="true">
              <path
                d="M13.5 9.5A6 6 0 0 1 6.5 2.5a6 6 0 1 0 7 7z"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.5"
                strokeLinejoin="round"
              />
            </svg>
          )}
        </button>

        <button
          type="button"
          className="icon-toggle controls-toggle"
          onClick={onToggleControls}
          title="Show / hide controls panel"
          aria-label="Toggle controls panel"
        >
          <svg width="15" height="15" viewBox="0 0 16 16" aria-hidden="true">
            <path
              d="M2 4.5h12M2 8h12M2 11.5h7"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.6"
              strokeLinecap="round"
            />
          </svg>
        </button>

        <div className="popover-anchor" ref={exportRef}>
          <button
            type="button"
            className="btn-export"
            onClick={() => setExportOpen((v) => !v)}
            aria-expanded={exportOpen}
          >
            Export
            <svg width="11" height="11" viewBox="0 0 12 12" aria-hidden="true">
              <path
                d="M3 4.5L6 7.5L9 4.5"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.5"
                strokeLinecap="round"
              />
            </svg>
          </button>

          {exportOpen && (
            <div className="popover export-popover" role="menu">
              <button
                type="button"
                className="popover-item"
                disabled={!hasImage}
                onClick={() => {
                  setExportOpen(false);
                  onExport('png8');
                }}
              >
                <span>PNG 8-bit</span>
                <span className="popover-meta">Lossless sRGB</span>
              </button>
              <button
                type="button"
                className="popover-item"
                disabled={!hasImage}
                onClick={() => {
                  setExportOpen(false);
                  onExport('jpg95');
                }}
              >
                <span>JPEG 95%</span>
                <span className="popover-meta">High-quality photo</span>
              </button>
              <button
                type="button"
                className="popover-item"
                disabled={!hasImage}
                onClick={() => {
                  setExportOpen(false);
                  onExport('jpg100');
                }}
              >
                <span>JPEG 100%</span>
                <span className="popover-meta">Maximum-quality photo</span>
              </button>
              <button
                type="button"
                className="popover-item"
                disabled={!hasImage}
                onClick={() => {
                  setExportOpen(false);
                  onExport('exr16');
                }}
              >
                <span>16-bit EXR</span>
                <span className="popover-meta">
                  {online && capabilities.darkroom_fx ? 'Linear HALF' : 'Requires GPU engine'}
                </span>
              </button>
              <div className="popover-divider" />
              <button
                type="button"
                className="popover-item"
                onClick={() => {
                  setExportOpen(false);
                  onExport('recipe_json');
                }}
              >
                <span>Save Recipe JSON</span>
                <span className="popover-meta">Camera recipe</span>
              </button>
              <button
                type="button"
                className="popover-item"
                onClick={() => {
                  setExportOpen(false);
                  onImportRecipeClick();
                }}
              >
                <span>Import Recipe…</span>
                <span className="popover-meta">Restore shot</span>
              </button>
            </div>
          )}
        </div>
      </div>
    </header>
  );
}
