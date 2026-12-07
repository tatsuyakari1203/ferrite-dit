import {
  ServerConnectionConfig,
  StudioTheme,
  VramInfo,
} from './types';

// ---------------------------------------------------------------------------
// Wave 4A — safe localStorage persistence for the server switcher + theme.
// Every access is wrapped in try/catch so restricted browser contexts
// (Tauri webviews with storage disabled, private mode, SSR probes) never throw.
// ---------------------------------------------------------------------------

const SERVER_CONFIG_KEY = 'ferrite.studio.server.v1';
const THEME_KEY = 'ferrite.studio.theme.v1';

const VITE_DEV_PORTS = new Set(['1420', '4173', '5173']);

function safeGetItem(key: string): string | null {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return null;
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function safeSetItem(key: string, value: string): void {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return;
    window.localStorage.setItem(key, value);
  } catch {
    // Restricted context — persistence is best-effort only.
  }
}

/** Validate + normalize a server URL (only http:// and https:// allowed). */
export function normalizeServerUrl(raw: string): string {
  const trimmed = (raw ?? '').trim();
  if (!trimmed) {
    throw new Error('Server URL is empty — expected an http:// or https:// address.');
  }
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new Error(`Invalid server URL "${trimmed}" — expected an http:// or https:// address.`);
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(
      `Unsupported server URL scheme "${parsed.protocol.replace(':', '')}" — only http:// and https:// are allowed.`,
    );
  }
  if (parsed.username || parsed.password) {
    throw new Error(
      'Server URL must not embed user:password credentials — use the API key field instead.',
    );
  }
  if (parsed.search || parsed.hash) {
    throw new Error('Server URL must not contain a query string or fragment — host + path only.');
  }
  // Strip trailing slashes so `${base}/v1/health` never doubles up.
  return parsed.href.replace(/\/+$/, '');
}

/**
 * Infer the default API base URL:
 * 1. `VITE_FERRITE_API_URL` when baked in at build time.
 * 2. The page origin when served from a real HTTP(S) host (e.g. `--serve-ui`
 *    on any LAN/WAN machine) — but NOT the Vite dev/preview ports, which are
 *    frontend-only and proxy nothing.
 * 3. Fallback to the local ferrite-server default `http://127.0.0.1:7865`.
 */
export function inferDefaultBaseUrl(): string {
  const envUrl = (import.meta.env.VITE_FERRITE_API_URL as string | undefined)?.trim();
  if (envUrl) {
    try {
      return normalizeServerUrl(envUrl);
    } catch {
      // Fall through to origin detection if the env value is malformed.
    }
  }
  if (typeof window !== 'undefined' && window.location) {
    const proto = window.location.protocol;
    const port = window.location.port;
    if ((proto === 'http:' || proto === 'https:') && !VITE_DEV_PORTS.has(port)) {
      return window.location.origin.replace(/\/+$/, '');
    }
  }
  return 'http://127.0.0.1:7865';
}

function defaultServerConfig(): ServerConnectionConfig {
  return { mode: 'local', url: inferDefaultBaseUrl(), apiKey: '', label: 'Local Studio' };
}

export function loadServerConfig(): ServerConnectionConfig {
  const fallback = defaultServerConfig();
  const raw = safeGetItem(SERVER_CONFIG_KEY);
  if (!raw) return fallback;
  try {
    const parsed = JSON.parse(raw) as Partial<ServerConnectionConfig>;
    const mode: ServerConnectionConfig['mode'] = parsed.mode === 'remote' ? 'remote' : 'local';
    let url = fallback.url;
    if (typeof parsed.url === 'string' && parsed.url.trim()) {
      try {
        url = normalizeServerUrl(parsed.url);
      } catch {
        url = fallback.url;
      }
    }
    const apiKey = typeof parsed.apiKey === 'string' ? parsed.apiKey : '';
    const label =
      typeof parsed.label === 'string' && parsed.label.trim() ? parsed.label : fallback.label;
    return { mode, url, apiKey, label };
  } catch {
    return fallback;
  }
}

export function saveServerConfig(cfg: ServerConnectionConfig): void {
  safeSetItem(SERVER_CONFIG_KEY, JSON.stringify(cfg));
}

export function loadTheme(): StudioTheme {
  const raw = safeGetItem(THEME_KEY);
  return raw === 'light' ? 'light' : 'dark';
}

export function saveTheme(theme: StudioTheme): void {
  safeSetItem(THEME_KEY, theme === 'light' ? 'light' : 'dark');
}

/** Reflect the active theme onto <html data-theme="..."> for CSS hooks. */
export function applyThemeToDocument(theme: StudioTheme): void {
  try {
    if (typeof document !== 'undefined' && document.documentElement) {
      document.documentElement.dataset.theme = theme === 'light' ? 'light' : 'dark';
    }
  } catch {
    // Document unavailable — theme persistence still works via localStorage.
  }
}

// ---------------------------------------------------------------------------
// Clean UI formatters (zero jargon!).
// ---------------------------------------------------------------------------

const GB_BYTES = 1024 * 1024 * 1024;

export function formatGb(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return '—';
  return `${(bytes / GB_BYTES).toFixed(1)} GB`;
}

export function formatVramSummary(vram: VramInfo | null): string {
  if (!vram || !Number.isFinite(vram.total_bytes) || vram.total_bytes <= 0) return '—';
  const free = Number.isFinite(vram.free_bytes) ? vram.free_bytes : 0;
  return `${(free / GB_BYTES).toFixed(1)} / ${(vram.total_bytes / GB_BYTES).toFixed(1)} GB`;
}

export function formatLatency(ms: number | null): string {
  if (ms === null || !Number.isFinite(ms) || ms < 0) return '—';
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(1)} s`;
}
