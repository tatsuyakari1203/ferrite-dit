export function DropOverlay({ visible }: { visible: boolean }) {
  if (!visible) return null;
  return (
    <div className="drop-overlay" aria-live="polite">
      <div className="drop-frame">
        <div className="drop-title">Drop into Ferrite Studio</div>
        <div className="drop-types mono-num">
          <span>.safetensors (Model / LoRA / TE / VAE)</span>
          <span>·</span>
          <span>.fditkv</span>
          <span>·</span>
          <span>.cube LUT</span>
          <span>·</span>
          <span>PNG / JPG / WEBP / EXR</span>
          <span>·</span>
          <span>.ferrite.json</span>
          <span>·</span>
          <span>ferrite_dit.dll</span>
        </div>
      </div>
    </div>
  );
}
