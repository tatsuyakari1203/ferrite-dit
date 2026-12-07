import { useCallback, useEffect, useRef, useState } from 'react';
import {
  attachLibraryApi,
  classifyFileClient,
  classifyFilesApi,
  darkroomPreviewApi,
  fetchCapabilities,
  fetchModels,
  generateShotApi,
  loadTokenizerApi,
  loraDryRunApi,
  loraFoldApi,
  recipeToCleanJson,
  registerModelApi,
  subscribeTauriDrop,
  triggerDownload,
} from './api';
import { DarkroomCanvas } from './components/DarkroomCanvas';
import { DropOverlay } from './components/DropOverlay';
import { Filmstrip } from './components/Filmstrip';
import { PromptBar } from './components/PromptBar';
import { RightRail } from './components/RightRail';
import { TopBar } from './components/TopBar';
import { buildDarkroomCssFilter, renderGradedImageBlob } from './darkroomCanvas';
import {
  createDefaultRecipe,
  DEFAULT_MODELS,
  EngineCapabilities,
  ExportFormat,
  FerriteRecipe,
  HistoryShot,
  ModelDescriptor,
  StudioMode,
} from './types';

function randomSeed(): number {
  return Math.floor(Math.random() * 2_147_483_647);
}

const INITIAL_CAPS: EngineCapabilities = {
  engine_mode: 'offline',
  library_path: null,
  load_error: null,
  searched_paths: [],
  core_dit: false,
  qwen3_te: false,
  vae_ext: false,
  darkroom_fx: false,
  lora_fold: false,
  nvfp4_hw_supported: null,
  resolved_core_kernels: 0,
  total_core_kernels: 34,
  platform_library_name: 'ferrite_dit.dll',
};

export function App() {
  const [recipe, setRecipe] = useState<FerriteRecipe>(createDefaultRecipe);
  const [models, setModels] = useState<ModelDescriptor[]>(DEFAULT_MODELS);
  const [capabilities, setCapabilities] = useState<EngineCapabilities>(INITIAL_CAPS);
  const [seedLocked, setSeedLocked] = useState(false);
  const [isShooting, setIsShooting] = useState(false);
  const [dragVisible, setDragVisible] = useState(false);

  const [beforeUrl, setBeforeUrl] = useState<string | null>(null);
  const [afterUrl, setAfterUrl] = useState<string | null>(null);
  const [sourceLabel, setSourceLabel] = useState<string | null>(null);
  const [lastElapsedMs, setLastElapsedMs] = useState<number | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [loraStatus, setLoraStatus] = useState<string | null>(null);

  const [shots, setShots] = useState<HistoryShot[]>([]);
  const [activeShotId, setActiveShotId] = useState<string | null>(null);

  // Expand / Inpaint brush state
  const [maskBrushRadius, setMaskBrushRadius] = useState(44);
  const [maskFeather, setMaskFeather] = useState(50);
  const [maskErase, setMaskErase] = useState(false);
  const [maskClearSignal, setMaskClearSignal] = useState(0);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const lutInputRef = useRef<HTMLInputElement>(null);
  const recipeInputRef = useRef<HTMLInputElement>(null);
  const toastTimer = useRef<number | null>(null);
  const dragDepth = useRef(0);

  const showToast = useCallback((msg: string, ms = 4200) => {
    setStatusMessage(msg);
    if (toastTimer.current !== null) window.clearTimeout(toastTimer.current);
    toastTimer.current = window.setTimeout(() => setStatusMessage(null), ms);
  }, []);

  // Probe live Tauri IPC / local HTTP API on mount.
  useEffect(() => {
    void fetchCapabilities().then(setCapabilities);
    void fetchModels().then(setModels);
  }, []);

  // Debounced Darkroom preview call when sliders / film stock / skin preset move.
  useEffect(() => {
    const id = window.setTimeout(() => {
      void darkroomPreviewApi(
        recipe.sliders,
        recipe.film_stock,
        recipe.beauty_preset,
        recipe.lut_cube,
      );
    }, 60);
    return () => window.clearTimeout(id);
  }, [recipe.sliders, recipe.film_stock, recipe.beauty_preset, recipe.lut_cube]);

  // Apply classified file paths (from Tauri native drop events where real OS paths are provided).
  const ingestOsPaths = useCallback(
    async (paths: string[]) => {
      if (paths.length === 0) return;
      const items = await classifyFilesApi(paths);
      const summary: string[] = [];

      for (const item of items) {
        switch (item.kind) {
          case 'engine_library': {
            const caps = await attachLibraryApi(item.path);
            setCapabilities(caps);
            summary.push(
              caps.engine_mode === 'cuda'
                ? `Attached ${item.file_name} (CUDA Ready)`
                : `Failed to load ${item.file_name}: ${caps.load_error ?? 'check CUDA runtime'}`,
            );
            break;
          }
          case 'tokenizer': {
            const mode = await loadTokenizerApi(item.path).catch(() => 'error');
            summary.push(`Tokenizer ${item.file_name} (${mode})`);
            break;
          }
          case 'model_checkpoint': {
            const updated = await registerModelApi(recipe.model, item.path);
            setModels(updated);
            summary.push(`Registered model ${item.file_name}`);
            break;
          }
          case 'lora_adapter': {
            const cleanName = item.file_name.replace(/\.safetensors$/i, '');
            setRecipe((prev) => ({
              ...prev,
              loras: [
                ...prev.loras.filter((l) => l.path !== item.path),
                { path: item.path, name: cleanName, strength: 0.7, folded: false },
              ],
            }));
            summary.push(`Added LoRA ${cleanName}`);
            break;
          }
          case 'ref_kv_bank': {
            setRecipe((prev) => ({
              ...prev,
              mode: prev.mode === 'create' ? 'edit_ref' : prev.mode,
              refs: [
                ...prev.refs.filter((r) => r.path !== item.path),
                { path: item.path, name: item.file_name, kind: 'fdit_kv', weight: 1.0 },
              ],
            }));
            summary.push(`Pinned .fditkv ${item.file_name}`);
            break;
          }
          case 'lut_cube': {
            setRecipe((prev) => ({ ...prev, lut_cube: item.path }));
            summary.push(`Loaded LUT ${item.file_name}`);
            break;
          }
          case 'image_reference': {
            setRecipe((prev) => ({
              ...prev,
              refs: [
                ...prev.refs.filter((r) => r.path !== item.path),
                { path: item.path, name: item.file_name, kind: 'image', weight: 1.0 },
              ],
            }));
            summary.push(`Added image ref ${item.file_name}`);
            break;
          }
          case 'text_encoder':
          case 'vae_checkpoint': {
            summary.push(`Detected ${item.detail}: ${item.file_name}`);
            break;
          }
          case 'recipe': {
            summary.push(`Detected recipe ${item.file_name} (use Import for browser reads)`);
            break;
          }
          default:
            summary.push(`Unsupported file: ${item.file_name}`);
        }
      }
      if (summary.length) showToast(summary.join(' · '));
    },
    [recipe.model, showToast],
  );

  // Subscribe to Tauri v2 native window drag-drop events when inside desktop shell.
  useEffect(() => {
    let unlisten: (() => void) | null = null;
    void subscribeTauriDrop(
      () => setDragVisible(true),
      () => setDragVisible(false),
      (paths) => void ingestOsPaths(paths),
    ).then((fn) => {
      unlisten = fn;
    });
    return () => {
      if (unlisten) unlisten();
    };
  }, [ingestOsPaths]);

  // Handle browser FileList (HTML5 drag-and-drop or hidden <input type="file">).
  const ingestBrowserFiles = useCallback(
    async (fileList: FileList | File[]) => {
      const files = Array.from(fileList);
      if (files.length === 0) return;
      const summary: string[] = [];

      for (const file of files) {
        const cls = classifyFileClient(file.name);
        if (cls.kind === 'recipe') {
          try {
            const parsed = JSON.parse(await file.text()) as FerriteRecipe;
            if (typeof parsed.schema_version !== 'number' || !parsed.model) {
              throw new Error('missing schema_version or model');
            }
            setRecipe({
              ...createDefaultRecipe(),
              ...parsed,
              sliders: { ...createDefaultRecipe().sliders, ...parsed.sliders },
              advanced: { ...createDefaultRecipe().advanced, ...parsed.advanced },
            });
            summary.push(`Restored recipe ${file.name}`);
          } catch (err) {
            summary.push(`Invalid recipe ${file.name}: ${(err as Error).message}`);
          }
        } else if (cls.kind === 'image_reference') {
          if (file.name.toLowerCase().endsWith('.exr')) {
            setRecipe((prev) => ({
              ...prev,
              refs: [
                ...prev.refs,
                { path: file.name, name: file.name, kind: 'image', weight: 1.0 },
              ],
            }));
            summary.push(`Registered OpenEXR ${file.name} (attach DLL for 16-bit view)`);
          } else {
            const url = URL.createObjectURL(file);
            setBeforeUrl(url);
            setAfterUrl(url);
            setSourceLabel(file.name);
            setLastElapsedMs(null);
            const shot: HistoryShot = {
              id: `img-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`,
              timestamp: new Date().toLocaleTimeString(),
              recipe: { ...recipe },
              beforeUrl: url,
              afterUrl: url,
              sourceLabel: file.name,
              engineMode: capabilities.engine_mode,
              elapsedMs: null,
              note: 'Loaded source image',
            };
            setShots((prev) => [shot, ...prev].slice(0, 12));
            setActiveShotId(shot.id);
            if (recipe.mode === 'edit_ref') {
              setRecipe((prev) => ({
                ...prev,
                refs: [
                  ...prev.refs,
                  { path: file.name, name: file.name, kind: 'image', weight: 1.0, previewUrl: url },
                ],
              }));
            }
            summary.push(`Loaded ${file.name} into Darkroom viewer`);
          }
        } else if (cls.kind === 'lut_cube') {
          setRecipe((prev) => ({ ...prev, lut_cube: file.name }));
          summary.push(`Attached LUT ${file.name}`);
        } else if (cls.kind === 'lora_adapter') {
          const cleanName = file.name.replace(/\.safetensors$/i, '');
          setRecipe((prev) => ({
            ...prev,
            loras: [
              ...prev.loras,
              { path: file.name, name: cleanName, strength: 0.7, folded: false },
            ],
          }));
          summary.push(`Added LoRA ${cleanName}`);
        } else if (cls.kind === 'ref_kv_bank') {
          setRecipe((prev) => ({
            ...prev,
            mode: prev.mode === 'create' ? 'edit_ref' : prev.mode,
            refs: [
              ...prev.refs,
              { path: file.name, name: file.name, kind: 'fdit_kv', weight: 1.0 },
            ],
          }));
          summary.push(`Pinned .fditkv ${file.name}`);
        } else if (cls.kind === 'model_checkpoint') {
          setModels((prev) =>
            prev.map((m) =>
              m.id === recipe.model ? { ...m, local_path: file.name, registered: true } : m,
            ),
          );
          summary.push(`Registered checkpoint ${file.name}`);
        } else if (cls.kind === 'engine_library') {
          summary.push(`Run desktop shell to attach native ${file.name}`);
        } else if (cls.kind === 'tokenizer') {
          summary.push(`Selected tokenizer ${file.name}`);
        } else {
          summary.push(`Unsupported file: ${file.name}`);
        }
      }
      if (summary.length) showToast(summary.join(' · '));
    },
    [capabilities.engine_mode, recipe, showToast],
  );

  // Window-wide HTML5 drag-and-drop listeners (works seamlessly in Vite browser preview).
  useEffect(() => {
    const onDragEnter = (e: DragEvent) => {
      if (!e.dataTransfer?.types.includes('Files')) return;
      e.preventDefault();
      dragDepth.current += 1;
      setDragVisible(true);
    };
    const onDragOver = (e: DragEvent) => {
      if (!e.dataTransfer?.types.includes('Files')) return;
      e.preventDefault();
    };
    const onDragLeave = (e: DragEvent) => {
      e.preventDefault();
      dragDepth.current = Math.max(0, dragDepth.current - 1);
      if (dragDepth.current === 0) setDragVisible(false);
    };
    const onDrop = (e: DragEvent) => {
      e.preventDefault();
      dragDepth.current = 0;
      setDragVisible(false);
      if (e.dataTransfer?.files?.length) {
        void ingestBrowserFiles(e.dataTransfer.files);
      }
    };
    window.addEventListener('dragenter', onDragEnter);
    window.addEventListener('dragover', onDragOver);
    window.addEventListener('dragleave', onDragLeave);
    window.addEventListener('drop', onDrop);
    return () => {
      window.removeEventListener('dragenter', onDragEnter);
      window.removeEventListener('dragover', onDragOver);
      window.removeEventListener('dragleave', onDragLeave);
      window.removeEventListener('drop', onDrop);
    };
  }, [ingestBrowserFiles]);

  const handleModeChange = (mode: StudioMode) => {
    setRecipe((prev) => {
      const next = { ...prev, mode };
      if (mode === 'upscale' && prev.width < 2048) {
        next.width = 3840;
        next.height = 2160;
        next.denoise = 0.32;
      } else if (mode === 'expand_inpaint' && prev.denoise === 1.0) {
        next.denoise = 0.85;
      } else if (mode === 'create') {
        next.denoise = 1.0;
      }
      return next;
    });
  };

  const handleModelChange = (modelId: string) => {
    const found = models.find((m) => m.id === modelId);
    setRecipe((prev) => ({
      ...prev,
      model: modelId,
      quant: found?.default_quant ?? prev.quant,
      steps: found?.default_steps ?? prev.steps,
    }));
  };

  const handleShoot = async () => {
    const nextSeed = seedLocked ? recipe.seed : randomSeed();
    const shotRecipe: FerriteRecipe = { ...recipe, seed: nextSeed };
    setRecipe(shotRecipe);
    setIsShooting(true);
    try {
      const res = await generateShotApi(shotRecipe);
      setLastElapsedMs(res.elapsed_ms);
      const entry: HistoryShot = {
        id: res.id,
        timestamp: new Date().toLocaleTimeString(),
        recipe: shotRecipe,
        beforeUrl,
        afterUrl,
        sourceLabel: shotRecipe.model,
        engineMode: res.engine_mode,
        elapsedMs: res.elapsed_ms,
        note: res.message,
      };
      setShots((prev) => [entry, ...prev].slice(0, 12));
      setActiveShotId(entry.id);
      showToast(res.message, 5000);
    } catch (err) {
      showToast(`Shoot failed: ${(err as Error).message}`, 5000);
    } finally {
      setIsShooting(false);
    }
  };

  const handleExport = async (format: ExportFormat) => {
    const stem = `ferrite_${recipe.model}_s${recipe.seed}`;
    if (format === 'recipe_json') {
      triggerDownload(`${stem}.ferrite.json`, recipeToCleanJson(recipe), 'application/json');
      showToast(`Exported ${stem}.ferrite.json`);
      return;
    }
    if (format === 'exr16') {
      showToast('16-bit OpenEXR export requires live ferrite_dit.dll with Darkroom FX (S1-a).');
      return;
    }
    const src = afterUrl ?? beforeUrl;
    if (!src) {
      showToast('Load or generate an image before exporting.');
      return;
    }
    try {
      const { filter } = buildDarkroomCssFilter(
        recipe.sliders,
        recipe.film_stock,
        recipe.beauty_preset,
      );
      const blob = await renderGradedImageBlob(src, filter, format);
      const ext = format === 'png8' ? 'png' : 'jpg';
      triggerDownload(`${stem}.${ext}`, blob, blob.type);
      showToast(`Exported ${stem}.${ext}`);
    } catch (err) {
      showToast(`Export failed: ${(err as Error).message}`);
    }
  };

  const handleLoraDryRun = async () => {
    const baseModel = models.find((m) => m.id === recipe.model);
    if (!baseModel?.local_path) {
      setLoraStatus('Drop a base .safetensors checkpoint first to run compatibility check.');
      return;
    }
    const res = await loraDryRunApi(
      baseModel.local_path,
      recipe.loras.map((l) => ({ path: l.path, strength: l.strength })),
    );
    setLoraStatus(res.message);
  };

  const handleLoraFold = async () => {
    const baseModel = models.find((m) => m.id === recipe.model);
    if (!baseModel?.local_path) {
      setLoraStatus('Drop a base .safetensors checkpoint first to fold ConvRot LoRA.');
      return;
    }
    const outPath = baseModel.local_path.replace(/\.safetensors$/i, '_folded.safetensors');
    const res = await loraFoldApi(
      baseModel.local_path,
      recipe.loras.map((l) => ({ path: l.path, strength: l.strength })),
      outPath,
    );
    setLoraStatus(res.message);
    if (res.ok) {
      setRecipe((prev) => ({
        ...prev,
        loras: prev.loras.map((l) => ({ ...l, folded: true })),
      }));
    }
  };

  return (
    <div className="studio-shell">
      <TopBar
        recipe={recipe}
        models={models}
        capabilities={capabilities}
        hasImage={Boolean(beforeUrl || afterUrl)}
        onModeChange={handleModeChange}
        onModelChange={handleModelChange}
        onResolutionChange={(width, height, enableDype) =>
          setRecipe((prev) => ({
            ...prev,
            width,
            height,
            advanced:
              enableDype !== undefined ? { ...prev.advanced, dype: enableDype } : prev.advanced,
          }))
        }
        onExport={(fmt) => void handleExport(fmt)}
        onImportRecipeClick={() => recipeInputRef.current?.click()}
      />

      <main className="studio-body">
        <div className="center-column">
          <DarkroomCanvas
            recipe={recipe}
            beforeUrl={beforeUrl}
            afterUrl={afterUrl}
            sourceLabel={sourceLabel}
            engineMode={capabilities.engine_mode}
            lastElapsedMs={lastElapsedMs}
            statusMessage={statusMessage}
            isShooting={isShooting}
            maskBrushRadius={maskBrushRadius}
            maskFeather={maskFeather}
            maskErase={maskErase}
            maskClearSignal={maskClearSignal}
            onOpenFilePicker={() => fileInputRef.current?.click()}
          />

          <div className="bottom-deck">
            <Filmstrip
              shots={shots}
              activeId={activeShotId}
              onSelect={(shot) => {
                setActiveShotId(shot.id);
                setRecipe(shot.recipe);
                setBeforeUrl(shot.beforeUrl);
                setAfterUrl(shot.afterUrl);
                setSourceLabel(shot.sourceLabel);
                setLastElapsedMs(shot.elapsedMs);
              }}
              onPinAsRef={(shot) => {
                const url = shot.afterUrl ?? shot.beforeUrl;
                if (!url) return;
                setRecipe((prev) => ({
                  ...prev,
                  mode: 'edit_ref',
                  refs: [
                    ...prev.refs,
                    {
                      path: shot.sourceLabel,
                      name: `${shot.sourceLabel} #${shot.recipe.seed % 1000}`,
                      kind: 'image',
                      weight: 1.0,
                      previewUrl: url,
                    },
                  ],
                }));
                showToast(`Pinned ${shot.sourceLabel} as Edit & Ref input`);
              }}
            />

            <PromptBar
              prompt={recipe.prompt}
              negativePrompt={recipe.negative_prompt}
              seed={recipe.seed}
              seedLocked={seedLocked}
              mode={recipe.mode}
              isShooting={isShooting}
              onPromptChange={(prompt) => setRecipe((prev) => ({ ...prev, prompt }))}
              onNegativeChange={(negative_prompt) =>
                setRecipe((prev) => ({ ...prev, negative_prompt }))
              }
              onSeedChange={(seed) => setRecipe((prev) => ({ ...prev, seed }))}
              onToggleSeedLock={() => setSeedLocked((v) => !v)}
              onRandomSeed={() => setRecipe((prev) => ({ ...prev, seed: randomSeed() }))}
              onShoot={() => void handleShoot()}
            />
          </div>
        </div>

        <RightRail
          recipe={recipe}
          capabilities={capabilities}
          maskBrushRadius={maskBrushRadius}
          maskFeather={maskFeather}
          maskErase={maskErase}
          loraStatus={loraStatus}
          onSlidersChange={(sliders) => setRecipe((prev) => ({ ...prev, sliders }))}
          onFilmStockChange={(film_stock) => setRecipe((prev) => ({ ...prev, film_stock }))}
          onBeautyChange={(beauty_preset) => setRecipe((prev) => ({ ...prev, beauty_preset }))}
          onClearLut={() => setRecipe((prev) => ({ ...prev, lut_cube: null }))}
          onOpenLutPicker={() => lutInputRef.current?.click()}
          onOpenAssetPicker={() => fileInputRef.current?.click()}
          onRemoveRef={(idx) =>
            setRecipe((prev) => ({ ...prev, refs: prev.refs.filter((_, i) => i !== idx) }))
          }
          onLoraStrengthChange={(idx, strength) =>
            setRecipe((prev) => ({
              ...prev,
              loras: prev.loras.map((l, i) => (i === idx ? { ...l, strength } : l)),
            }))
          }
          onRemoveLora={(idx) =>
            setRecipe((prev) => ({ ...prev, loras: prev.loras.filter((_, i) => i !== idx) }))
          }
          onLoraDryRun={() => void handleLoraDryRun()}
          onLoraFold={() => void handleLoraFold()}
          onUpdateRecipe={(patch) => setRecipe((prev) => ({ ...prev, ...patch }))}
          onUpdateAdvanced={(patch) =>
            setRecipe((prev) => ({ ...prev, advanced: { ...prev.advanced, ...patch } }))
          }
          onExpandRatio={(width, height) => setRecipe((prev) => ({ ...prev, width, height }))}
          onMaskBrushRadius={setMaskBrushRadius}
          onMaskFeather={setMaskFeather}
          onMaskErase={setMaskErase}
          onClearMask={() => setMaskClearSignal((n) => n + 1)}
        />
      </main>

      {/* Hidden native file pickers */}
      <input
        ref={fileInputRef}
        type="file"
        multiple
        hidden
        accept=".png,.jpg,.jpeg,.webp,.exr,.safetensors,.fditkv,.cube,.json,.dll,.so"
        onChange={(e) => {
          if (e.target.files?.length) void ingestBrowserFiles(e.target.files);
          e.target.value = '';
        }}
      />
      <input
        ref={lutInputRef}
        type="file"
        hidden
        accept=".cube"
        onChange={(e) => {
          if (e.target.files?.length) void ingestBrowserFiles(e.target.files);
          e.target.value = '';
        }}
      />
      <input
        ref={recipeInputRef}
        type="file"
        hidden
        accept=".json,.ferrite.json"
        onChange={(e) => {
          if (e.target.files?.length) void ingestBrowserFiles(e.target.files);
          e.target.value = '';
        }}
      />

      <DropOverlay visible={dragVisible} />
    </div>
  );
}
