import { useCallback, useEffect, useState } from 'react';
import { getAuxPathsApi, patchAuxPathsApi, scanModelsApi } from '../api';
import { AuxPaths, AuxPathsPatch, ScanModelsResponse } from '../types';

interface ModelScannerPanelProps {
  onToast: (msg: string) => void;
  /** Notified with the full post-scan model catalog so App can refresh the model picker. */
  onModelsScanned: (models: import('../types').ModelDescriptor[]) => void;
}

const AUX_FIELDS: { key: keyof AuxPaths; label: string }[] = [
  { key: 'vae_path', label: 'FLUX VAE' },
  { key: 'te_path', label: 'Text Encoder' },
  { key: 'seedvr2_vae_path', label: 'SeedVR2 VAE' },
  { key: 'minimax_vae_path', label: 'MiniMax VAE' },
  { key: 'zimage_vae_path', label: 'Z-Image VAE' },
  { key: 'moge2_path', label: 'MoGe-2 Depth' },
  { key: 'ben3_path', label: 'BEN3 Matting' },
  { key: 'qwen21_te_path', label: 'Qwen-Image-2.1 TE' },
  { key: 'qwen21_vae_path', label: 'Qwen-Image-2.1 VAE' },
  { key: 'qwen21_tokenizer_path', label: 'Qwen-Image-2.1 Tokenizer' },
  { key: 'qwen21_fun_ctrl_path', label: 'Qwen-Image-2.1 Fun-Control' },
  { key: 'ideogram46_vae_path', label: 'Ideogram 4.6 VAE' },
];

/** One-click model folder auto-scanner + auxiliary asset paths panel. */
export function ModelScannerPanel({ onToast, onModelsScanned }: ModelScannerPanelProps) {
  const [dir, setDir] = useState('');
  const [scanning, setScanning] = useState(false);
  const [scanResult, setScanResult] = useState<ScanModelsResponse | null>(null);
  const [auxPaths, setAuxPaths] = useState<AuxPaths | null>(null);
  const [drafts, setDrafts] = useState<Record<string, string>>({});

  useEffect(() => {
    let cancelled = false;
    void getAuxPathsApi()
      .then((p) => {
        if (!cancelled) setAuxPaths(p);
      })
      .catch(() => {
        if (!cancelled) setAuxPaths(null);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const handleScan = useCallback(async () => {
    const trimmed = dir.trim();
    if (!trimmed) {
      onToast('Enter a model folder path to scan.');
      return;
    }
    setScanning(true);
    try {
      const res = await scanModelsApi(trimmed);
      setScanResult(res);
      onModelsScanned(res.models);
      onToast(
        `Scanned ${res.scanned_files} files · ${res.assets.length} model assets registered${res.truncated ? ' (truncated at 4096)' : ''}`,
      );
    } catch (err) {
      onToast(`Model scan failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setScanning(false);
    }
  }, [dir, onToast, onModelsScanned]);

  const handleRegisterAux = useCallback(async () => {
    const patch: AuxPathsPatch = {};
    for (const f of AUX_FIELDS) {
      const v = drafts[f.key]?.trim();
      if (v) patch[f.key] = v;
    }
    if (Object.keys(patch).length === 0) {
      onToast('Fill at least one aux path field to register.');
      return;
    }
    try {
      const merged = await patchAuxPathsApi(patch);
      setAuxPaths(merged);
      setDrafts({});
      onToast(`Registered ${Object.keys(patch).length} auxiliary path(s).`);
    } catch (err) {
      onToast(`Aux path registration failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  }, [drafts, onToast]);

  return (
    <div className="model-scanner-panel">
      <div className="field-pair">
        <span className="slider-label">Model Folder</span>
        <input
          type="text"
          className="text-input is-compact mono-num"
          placeholder="/path/to/models"
          value={dir}
          onChange={(e) => setDir(e.target.value)}
          aria-label="Model folder directory to scan"
        />
      </div>
      <button type="button" className="btn-accent" style={{ width: '100%' }} disabled={scanning} onClick={() => void handleScan()}>
        {scanning ? 'Scanning…' : 'Auto-Scan Model Folder'}
      </button>

      {scanResult && (
        <div className="scan-result">
          <div className="rail-hint mono-num">
            {scanResult.scanned_files} files scanned · {scanResult.assets.length} assets ·{' '}
            {scanResult.models.filter((m) => m.registered).length} registered models
            {scanResult.truncated && ' · TRUNCATED'}
          </div>
          <div className="scan-asset-list">
            {scanResult.assets.map((a) => (
              <div key={a.path} className="asset-row" title={a.path}>
                <span className="asset-badge mono-num">{a.kind.slice(0, 6).toUpperCase()}</span>
                <span className="asset-name">{a.path.split(/[/\\]/).pop()}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="rail-subgroup">
        <div className="rail-sublabel">Auxiliary Asset Paths</div>
        {AUX_FIELDS.map((f) => (
          <div className="field-pair" key={f.key}>
            <span className="slider-label" title={auxPaths?.[f.key] ?? 'unset'}>
              {f.label}
            </span>
            <input
              type="text"
              className="text-input is-compact mono-num"
              placeholder={auxPaths?.[f.key] ?? '—'}
              value={drafts[f.key] ?? ''}
              onChange={(e) => setDrafts((prev) => ({ ...prev, [f.key]: e.target.value }))}
              aria-label={`${f.label} path`}
            />
          </div>
        ))}
        <button type="button" className="btn-rail-ghost" style={{ width: '100%' }} onClick={() => void handleRegisterAux()}>
          Register Aux Paths
        </button>
      </div>
    </div>
  );
}