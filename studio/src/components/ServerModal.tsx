import { useEffect, useState } from 'react';
import {
  testServerConnection,
  unloadModelsApi,
  setActiveServerConfig,
  getActiveServerConfig,
} from '../api';
import { formatGb, formatVramSummary } from '../serverStore';
import { EngineCapabilities, ServerConnectionConfig, ServerHealthV1 } from '../types';

interface ServerModalProps {
  open: boolean;
  onClose: () => void;
  health: ServerHealthV1 | null;
  capabilities: EngineCapabilities;
  onConnected: () => void;
  onFreeVram: () => void;
}

const CAPABILITY_ROWS: { key: keyof EngineCapabilities; label: string }[] = [
  { key: 'core_dit', label: 'Image Generator' },
  { key: 'qwen3_te', label: 'Prompt Encoder' },
  { key: 'vae_ext', label: 'High-Res Decoder' },
  { key: 'darkroom_fx', label: 'Darkroom Color' },
  { key: 'optical_v4', label: 'Depth & Tone' },
  { key: 'samplers', label: 'Samplers' },
  { key: 'edit_ops', label: 'Inpaint & Erase' },
  { key: 'alpha_matting', label: 'Background Cutout' },
  { key: 'lora_fold', label: 'LoRA Optimizer' },
];

function draftFromActive(): ServerConnectionConfig {
  const active = getActiveServerConfig();
  return { ...active };
}

export function ServerModal({
  open,
  onClose,
  health,
  capabilities,
  onConnected,
  onFreeVram,
}: ServerModalProps) {
  const [draft, setDraft] = useState<ServerConnectionConfig>(draftFromActive);
  const [showKey, setShowKey] = useState(false);
  const [testing, setTesting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [freeing, setFreeing] = useState(false);

  // Re-sync the draft whenever the modal opens (or the active config changes).
  useEffect(() => {
    if (open) {
      setDraft(draftFromActive());
      setError(null);
      setShowKey(false);
    }
  }, [open]);

  // Escape closes the dialog.
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  const online = capabilities.engine_mode === 'cuda';
  const vram = health?.vram ?? null;
  const vramPct =
    vram && vram.total_bytes > 0
      ? Math.min(100, Math.max(0, (vram.used_bytes / vram.total_bytes) * 100))
      : 0;

  const handleTestAndConnect = async () => {
    setTesting(true);
    setError(null);
    try {
      const result = await testServerConnection(draft);
      if (!result.ok) {
        setError(result.error ?? 'Could not reach the server.');
        return;
      }
      // Persist + activate the validated config, then refresh everything downstream.
      setActiveServerConfig(draft);
      onConnected();
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setTesting(false);
    }
  };

  const handleFreeVram = async () => {
    setFreeing(true);
    try {
      await unloadModelsApi();
      onFreeVram();
    } finally {
      setFreeing(false);
    }
  };

  return (
    <div className="modal-backdrop" onMouseDown={onClose}>
      <div
        className="server-modal"
        role="dialog"
        aria-modal="true"
        aria-label="Server & Engine"
        onMouseDown={(e) => e.stopPropagation()}
      >
        <div className="modal-head">
          <span className="modal-title">Server &amp; Engine</span>
          <button type="button" className="icon-close" onClick={onClose} aria-label="Close">
            ×
          </button>
        </div>

        <div className="modal-body">
          <div className="seg-group" role="radiogroup" aria-label="Server mode">
            <button
              type="button"
              role="radio"
              aria-checked={draft.mode === 'local'}
              className={`seg-btn ${draft.mode === 'local' ? 'is-active' : ''}`}
              onClick={() => setDraft((d) => ({ ...d, mode: 'local', label: 'Local Studio' }))}
            >
              Local
            </button>
            <button
              type="button"
              role="radio"
              aria-checked={draft.mode === 'remote'}
              className={`seg-btn ${draft.mode === 'remote' ? 'is-active' : ''}`}
              onClick={() => setDraft((d) => ({ ...d, mode: 'remote' }))}
            >
              Remote
            </button>
          </div>

          <label className="field-row">
            <span className="field-label">Server URL</span>
            <input
              type="text"
              className="text-input mono-num"
              value={draft.url}
              spellCheck={false}
              onChange={(e) => setDraft((d) => ({ ...d, url: e.target.value }))}
              placeholder="http://127.0.0.1:7865"
            />
          </label>

          <label className="field-row">
            <span className="field-label">API Key (optional)</span>
            <div className="key-row">
              <input
                type={showKey ? 'text' : 'password'}
                className="text-input"
                value={draft.apiKey}
                onChange={(e) => setDraft((d) => ({ ...d, apiKey: e.target.value }))}
                placeholder="Bearer token"
              />
              <button
                type="button"
                className="btn-rail-ghost"
                onClick={() => setShowKey((v) => !v)}
              >
                {showKey ? 'Hide' : 'Show'}
              </button>
            </div>
          </label>

          {error && <div className="modal-error" role="alert">{error}</div>}

          <button
            type="button"
            className="btn-accent modal-connect"
            disabled={testing}
            onClick={() => void handleTestAndConnect()}
          >
            {testing ? 'Testing…' : 'Test & Connect'}
          </button>

          <div className="modal-divider" />

          <div className="vram-block">
            <div className="vram-head">
              <span className="field-label">GPU VRAM</span>
              <span className="mono-num vram-summary">
                {online ? formatVramSummary(vram) : 'Offline'}
              </span>
            </div>
            <div className="vram-bar" aria-hidden="true">
              <div className="vram-fill" style={{ width: `${vramPct.toFixed(1)}%` }} />
            </div>
            {vram && (
              <div className="vram-meta mono-num">
                {formatGb(vram.used_bytes)} used · {formatGb(vram.total_bytes)} total ·{' '}
                {formatGb(vram.free_bytes)} free
              </div>
            )}
            <button
              type="button"
              className="btn-rail-ghost"
              disabled={!online || freeing}
              onClick={() => void handleFreeVram()}
            >
              {freeing ? 'Freeing…' : 'Free VRAM'}
            </button>
          </div>

          <div className="modal-divider" />

          <div className="cap-grid-modal">
            {CAPABILITY_ROWS.map((row) => {
              const ok = Boolean(capabilities[row.key]);
              return (
                <div key={row.key} className="cap-row-modal">
                  <span>{row.label}</span>
                  <span className={ok ? 'cap-ok' : 'cap-off'}>{ok ? 'Ready' : 'Off'}</span>
                </div>
              );
            })}
            <div className="cap-row-modal">
              <span>Hardware FP4</span>
              <span
                className={
                  capabilities.nvfp4_hw_supported === null
                    ? 'cap-na'
                    : capabilities.nvfp4_hw_supported
                      ? 'cap-ok'
                      : 'cap-off'
                }
              >
                {capabilities.nvfp4_hw_supported === null ? '—' : capabilities.nvfp4_hw_supported ? 'Ready' : 'Off'}
              </span>
            </div>
          </div>

          <p className="modal-hint">
            Drag &amp; drop photos, .safetensors checkpoints, LoRA adapters, .cube LUTs, or
            .ferrite.json recipes anywhere on the window.
          </p>
        </div>
      </div>
    </div>
  );
}
