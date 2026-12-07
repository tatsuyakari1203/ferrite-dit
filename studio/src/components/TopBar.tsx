import { useEffect, useRef, useState } from 'react';
import {
  EngineCapabilities,
  ExportFormat,
  FerriteRecipe,
  isMiniMaxH3BelowMin,
  ModelDescriptor,
  RESOLUTION_PRESETS,
  StudioMode,
} from '../types';

interface TopBarProps {
  recipe: FerriteRecipe;
  models: ModelDescriptor[];
  capabilities: EngineCapabilities;
  hasImage: boolean;
  onModeChange: (mode: StudioMode) => void;
  onModelChange: (modelId: string) => void;
  onResolutionChange: (width: number, height: number, enableDype?: boolean) => void;
  onExport: (format: ExportFormat) => void;
  onImportRecipeClick: () => void;
}

const MODES: { id: StudioMode; label: string }[] = [
  { id: 'create', label: 'Create' },
  { id: 'edit_ref', label: 'Edit & Ref' },
  { id: 'expand_inpaint', label: 'Expand / Inpaint' },
  { id: 'upscale', label: '4K–8K Upscale' },
];

export function TopBar({
  recipe,
  models,
  capabilities,
  hasImage,
  onModeChange,
  onModelChange,
  onResolutionChange,
  onExport,
  onImportRecipeClick,
}: TopBarProps) {
  const [exportOpen, setExportOpen] = useState(false);
  const [engineOpen, setEngineOpen] = useState(false);
  const exportRef = useRef<HTMLDivElement>(null);
  const engineRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onDown = (e: MouseEvent) => {
      if (exportRef.current && !exportRef.current.contains(e.target as Node)) {
        setExportOpen(false);
      }
      if (engineRef.current && !engineRef.current.contains(e.target as Node)) {
        setEngineOpen(false);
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
        <div className="brand" title="Ferrite Studio — Standalone Local CUDA Darkroom">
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
        <label className="topbar-select-wrap" title="Active generative / restoration model">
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

        <label className="topbar-select-wrap" title="Output resolution and aspect ratio">
          <select
            className="topbar-select mono-num"
            aria-label="Resolution"
            value={currentResKey}
            onChange={(e) => {
              const found = RESOLUTION_PRESETS.find((p) => p.id === e.target.value);
              if (found) {
                const useDype = recipe.model === 'minimax-h3' ? false : found.enableDype;
                onResolutionChange(found.width, found.height, useDype);
              }
            }}
          >
            {RESOLUTION_PRESETS.map((p) => (
              <option key={p.id} value={p.id}>
                {recipe.model === 'minimax-h3' && p.id === '2k-dype'
                  ? `4 MP Native (${p.width}×${p.height})`
                  : `${p.shortLabel} (${p.width}×${p.height})`}
              </option>
            ))}
            {currentResKey === 'custom' && (
              <option value="custom">
                Custom ({recipe.width}×{recipe.height})
              </option>
            )}
          </select>
        </label>

        {h3BelowMin && (
          <button
            type="button"
            className="res-warn-pill mono-num"
            onClick={() => onResolutionChange(2048, 2048, false)}
            title="MiniMax H3 is calibrated for 2048×2048 (4 MP) or larger. Below 4 MP (e.g. 1 MP) detail appears soft — click to switch to 2048×2048."
            aria-label="Resolution below MiniMax H3 4 MP recommended minimum; click to reset to 2048 by 2048"
          >
            &lt;4 MP · Soft
          </button>
        )}

        <div className="popover-anchor" ref={engineRef}>
          <button
            type="button"
            className={`engine-pill ${online ? 'is-online' : 'is-offline'}`}
            onClick={() => setEngineOpen((v) => !v)}
            title={
              online
                ? `Loaded: ${capabilities.library_path ?? capabilities.platform_library_name}`
                : `Engine offline — drop or attach ${capabilities.platform_library_name}`
            }
          >
            <span className="status-dot" />
            <span>{online ? 'CUDA Ready' : 'Engine Offline'}</span>
          </button>

          {engineOpen && (
            <div className="popover engine-popover" role="dialog" aria-label="Engine Status">
              <div className="popover-heading">
                {online ? 'Native CUDA Engine' : 'Engine Offline — Attach Runtime'}
              </div>
              <p className="popover-note">
                {online
                  ? capabilities.library_path
                  : `Drop ${capabilities.platform_library_name} onto this window, place it next to the executable, or set FERRITE_DIT_LIB.`}
              </p>
              <div className="cap-grid mono-num">
                <CapRow label="Core DiT + VAE" ok={capabilities.core_dit} />
                <CapRow label="Qwen3 Text Encoder" ok={capabilities.qwen3_te} />
                <CapRow label="Tiled VAE / 8K" ok={capabilities.vae_ext} />
                <CapRow label="Darkroom FX / EXR" ok={capabilities.darkroom_fx} />
                <CapRow label="Optical V4.2 / Despike" ok={capabilities.optical_v4} />
                <CapRow label="Samplers & Guidance" ok={capabilities.samplers} />
                <CapRow label="Seamless Edit Ops" ok={capabilities.edit_ops} />
                <CapRow label="Alpha & Edge Defringe" ok={capabilities.alpha_matting} />
                <CapRow label="LoRA ConvRot Fold" ok={capabilities.lora_fold} />
                <CapRow
                  label="Blackwell NVFP4 HW"
                  ok={capabilities.nvfp4_hw_supported === true}
                  na={capabilities.nvfp4_hw_supported === null}
                />
              </div>
              <div className="popover-foot mono-num">
                Kernels {capabilities.resolved_core_kernels}/{capabilities.total_core_kernels} · Zero
                Python
              </div>
            </div>
          )}
        </div>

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
                <span>JPG 95%</span>
                <span className="popover-meta">Editorial web</span>
              </button>
              <button
                type="button"
                className="popover-item"
                disabled={!online || !capabilities.darkroom_fx}
                onClick={() => {
                  setExportOpen(false);
                  onExport('exr16');
                }}
              >
                <span>16-bit OpenEXR</span>
                <span className="popover-meta">
                  {online && capabilities.darkroom_fx ? 'Linear HALF' : 'Requires DLL'}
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
                <span>Save .ferrite.json</span>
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
                <span>Import .ferrite.json…</span>
                <span className="popover-meta">Restore shot</span>
              </button>
            </div>
          )}
        </div>
      </div>
    </header>
  );
}

function CapRow({ label, ok, na }: { label: string; ok: boolean; na?: boolean }) {
  return (
    <div className="cap-row">
      <span>{label}</span>
      <span className={na ? 'cap-na' : ok ? 'cap-ok' : 'cap-off'}>
        {na ? '—' : ok ? 'READY' : 'OFFLINE'}
      </span>
    </div>
  );
}
