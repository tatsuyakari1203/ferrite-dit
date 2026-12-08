import { useState } from 'react';
import { StudioMode } from '../types';

interface PromptBarProps {
  prompt: string;
  negativePrompt: string;
  seed: number;
  seedLocked: boolean;
  mode: StudioMode;
  isShooting: boolean;
  onPromptChange: (v: string) => void;
  onNegativeChange: (v: string) => void;
  onSeedChange: (v: number) => void;
  onToggleSeedLock: () => void;
  onRandomSeed: () => void;
  onShoot: () => void;
}

const MODE_PRIMARY_LABEL: Record<StudioMode, string> = {
  create: 'Generate',
  edit_ref: 'Edit',
  expand_inpaint: 'Inpaint',
  upscale: 'Upscale',
};

const MODE_PLACEHOLDERS: Record<StudioMode, string> = {
  create: 'Describe light, lens, fabric, mood… (Enter to shoot, Shift+Enter for newline)',
  edit_ref: 'Describe the edit or new scene while keeping pinned reference identity locked…',
  expand_inpaint: 'Describe what to seamlessly paint into the masked or expanded region…',
  upscale: 'Optional micro-detail guidance for tiled 4K–8K restoration (leave blank for faithful)…',
};

export function PromptBar({
  prompt,
  negativePrompt,
  seed,
  seedLocked,
  mode,
  isShooting,
  onPromptChange,
  onNegativeChange,
  onSeedChange,
  onToggleSeedLock,
  onRandomSeed,
  onShoot,
}: PromptBarProps) {
  const [showNeg, setShowNeg] = useState(Boolean(negativePrompt));

  return (
    <div className="prompt-dock">
      {showNeg && (
        <div className="neg-row">
          <span className="neg-label mono-num">Exclude</span>
          <input
            type="text"
            className="neg-input"
            value={negativePrompt}
            onChange={(e) => onNegativeChange(e.target.value)}
            placeholder="airbrushed, waxy skin, oversharpened HDR…"
            aria-label="Exclude list"
          />
        </div>
      )}

      <div className="prompt-row">
        <textarea
          className="prompt-input"
          rows={2}
          value={prompt}
          onChange={(e) => onPromptChange(e.target.value)}
          placeholder={MODE_PLACEHOLDERS[mode]}
          aria-label="Prompt"
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault();
              if (!isShooting) onShoot();
            }
          }}
        />

        <div className="prompt-controls">
          <div className="prompt-meta-row">
            <button
              type="button"
              className={`mini-pill ${showNeg || negativePrompt ? 'is-on' : ''}`}
              onClick={() => setShowNeg((v) => !v)}
              title="Toggle exclude list"
            >
              Exclude
            </button>

            <div className="seed-group mono-num" title="Deterministic RNG seed">
              <button
                type="button"
                className={`seed-btn ${seedLocked ? 'is-locked' : ''}`}
                onClick={onToggleSeedLock}
                title={seedLocked ? 'Seed locked (click to randomize on shoot)' : 'Seed unlocks on shoot (click to lock)'}
                aria-label="Toggle seed lock"
              >
                {seedLocked ? 'Lock' : 'Free'}
              </button>
              <input
                type="number"
                className="seed-input mono-num"
                value={seed}
                min={0}
                max={4294967295}
                onChange={(e) => {
                  const n = Number.parseInt(e.target.value, 10);
                  if (Number.isFinite(n) && n >= 0) onSeedChange(n);
                }}
                aria-label="Seed"
              />
              <button
                type="button"
                className="seed-dice"
                onClick={onRandomSeed}
                title="Randomize seed"
                aria-label="Randomize seed"
              >
                ↻
              </button>
            </div>
          </div>

          <button
            type="button"
            className="btn-shoot"
            disabled={isShooting}
            onClick={onShoot}
            title={`${MODE_PRIMARY_LABEL[mode]} (Enter)`}
          >
            <span>{isShooting ? 'Working…' : MODE_PRIMARY_LABEL[mode]}</span>
            <kbd className="kbd-hint">↵</kbd>
          </button>
        </div>
      </div>
    </div>
  );
}
