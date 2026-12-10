import { BeautyPreset, DarkroomSliders, FilmStock, OpticalPreset } from './types';

/**
 * Compute lightweight real-time CSS preview filter representing the 3 primary Darkroom sliders
 * (`Texture`, `Atmosphere`, `Film Grade`) + `Film Stock` + `Beauty Preset` + `V4.2 3D-Pop`
 * for dropped/loaded images in the Before / After Split-Wipe viewer when running in
 * preview/offline mode. Live GPU linear Oklab optical restoration runs in `libferrite_dit`
 * when attached.
 */
export function buildDarkroomCssFilter(
  sliders: DarkroomSliders,
  stock: FilmStock,
  beauty: BeautyPreset,
  opticalPreset: OpticalPreset = 'v42_balanced',
  popStrength = 1.0,
): { filter: string; grainOpacity: number; halationOpacity: number; tintColor: string } {
  const t = Math.min(1, Math.max(0, sliders.texture / 100));
  const a = Math.min(1, Math.max(0, sliders.atmosphere / 100));
  const g = Math.min(1, Math.max(0, sliders.film_grade / 100));
  const pop =
    opticalPreset === 'v41_legacy' || !Number.isFinite(popStrength)
      ? 0
      : Math.min(1.5, Math.max(0, popStrength));
  const popGain =
    opticalPreset === 'v42_leica_pop' ? 0.085 : opticalPreset === 'v42_balanced' ? 0.048 : 0;

  const beautyContrast = beauty === 'raw_macro' ? 0.06 : beauty === 'editorial_beauty' ? -0.02 : 0;
  let contrast = 1 + t * 0.1 + beautyContrast - a * 0.04 + pop * popGain;
  let saturate = 1;
  let sepia = 0;
  let hue = 0;
  let brightness = 1 + a * 0.03 - pop * popGain * 0.12;
  let tintColor = 'transparent';

  switch (stock) {
    case 'agx_neutral':
      contrast += g * 0.05;
      saturate = 1 - g * 0.08;
      break;
    case 'portra400':
      sepia = g * 0.18;
      saturate = 1 + g * 0.06;
      brightness += g * 0.03;
      hue = -g * 3;
      tintColor = `rgba(232, 182, 128, ${(g * 0.09).toFixed(3)})`;
      break;
    case 'vision3_250d':
      contrast += g * 0.09;
      saturate = 1 + g * 0.04;
      sepia = g * 0.06;
      tintColor = `rgba(218, 198, 165, ${(g * 0.06).toFixed(3)})`;
      break;
    case 'vision3_500t':
      contrast += g * 0.11;
      hue = -g * 7;
      saturate = 1 - g * 0.04;
      tintColor = `rgba(52, 118, 138, ${(g * 0.13).toFixed(3)})`;
      break;
    case 'provia100f':
      contrast += g * 0.18;
      saturate = 1 + g * 0.22;
      tintColor = `rgba(110, 155, 220, ${(g * 0.05).toFixed(3)})`;
      break;
    case 'trix400':
      saturate = 1 - g;
      contrast += g * 0.28;
      break;
  }

  const filter = [
    `brightness(${brightness.toFixed(3)})`,
    `contrast(${contrast.toFixed(3)})`,
    `saturate(${Math.max(0, saturate).toFixed(3)})`,
    sepia > 0.001 ? `sepia(${sepia.toFixed(3)})` : '',
    Math.abs(hue) > 0.1 ? `hue-rotate(${hue.toFixed(1)}deg)` : '',
  ]
    .filter(Boolean)
    .join(' ');

  return {
    filter,
    grainOpacity: +(t * 0.16).toFixed(3),
    halationOpacity: +(a * 0.22).toFixed(3),
    tintColor,
  };
}

/**
 * Render the currently viewed image with Darkroom preview grading to PNG, JPG 95% or JPG 100%
 * blob for local browser/offline image export when viewing a dropped reference photograph.
 */
export async function renderGradedImageBlob(
  imgUrl: string,
  cssFilter: string,
  format: 'png8' | 'jpg95' | 'jpg100',
): Promise<Blob> {
  const img = new Image();
  img.crossOrigin = 'anonymous';
  await new Promise<void>((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = () => reject(new Error('Failed to load source image for export'));
    img.src = imgUrl;
  });

  const canvas = document.createElement('canvas');
  canvas.width = img.naturalWidth || 1024;
  canvas.height = img.naturalHeight || 1024;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('2D canvas unavailable');
  ctx.filter = cssFilter;
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

  const mime = format === 'png8' ? 'image/png' : 'image/jpeg';
  const quality = format === 'jpg95' ? 0.95 : format === 'jpg100' ? 1.0 : undefined;
  return new Promise<Blob>((resolve, reject) => {
    canvas.toBlob(
      (b) => (b ? resolve(b) : reject(new Error('Canvas encoding returned empty blob'))),
      mime,
      quality,
    );
  });
}
