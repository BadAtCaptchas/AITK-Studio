'use client';
import useHydrated from '@/hooks/useHydrated';
import useScopedState from '@/hooks/useScopedState';
import { useSyncExternalStore } from 'react';
import { createCaptionCache } from './captionCache';
import classNames from 'classnames';
import {
  Braces,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  FilePlus2,
  GripHorizontal,
  Layers3,
  Loader2,
  Maximize2,
  Minus,
  Palette,
  Pipette,
  Plus,
  Save,
  ScanLine,
  Settings2,
  Sparkles,
  Trash2,
  WandSparkles,
  X,
} from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react';
import { createPortal } from 'react-dom';
import { apiClient } from '@/utils/api';
import useRemoteOllamaWorkers from '@/hooks/useRemoteOllamaWorkers';
import { defaultImageCaptionPrompt } from '@/helpers/captionOptions';
import {
  addIdeogramLayer,
  addIdeogramElement,
  appendGeneratedIdeogramElements,
  applyGeneratedBoxPatches,
  arrayToBox,
  boxToRect,
  cloneIdeogramData,
  createBlankIdeogramCaption,
  deleteIdeogramElement,
  duplicateIdeogramElement,
  moveIdeogramElement,
  mergeIdeogramPaletteColors,
  normalizeGeneratedElementBoxes,
  normalizeGeneratedBoxPatches,
  normalizeIdeogramColorPalette,
  parseIdeogramCaption,
  serializeIdeogramCaption,
  type GeneratedBoxPatch,
  type GeneratedElementBox,
  type IdeogramElementType,
  type NormalizedBox,
  updateIdeogramBackground,
  updateIdeogramElementBox,
  updateIdeogramElementField,
  updateIdeogramElementPalette,
  updateIdeogramElementType,
  updateIdeogramHighLevelDescription,
  updateIdeogramImagePalette,
  updateIdeogramStyleDescription,
} from '@/utils/ideogramCaption';
import {
  extractPaletteFromImage,
  findNearDuplicatePalettePairs,
  PALETTE_DELTA_E_THRESHOLDS,
  paletteColorDistance,
  type ImagePaletteExtraction,
} from '@/utils/imagePalette';
import {
  analyzeCaptionJsonDraft,
  formatCaptionJsonDraft,
  normalizeCaptionJsonDraft,
} from '@/utils/captionJsonWorkspace';
import { resizeOrMoveBox } from '@/utils/annotationGeometry';
import { AnnotationLayer } from './AnnotationLayer';
import { AdvancedFilmstrip } from './AdvancedFilmstrip';
import {
  BOX_COLORS,
  DEFAULT_OPENROUTER_BOX_MODEL,
  MAX_HISTORY,
  MIN_BOX_SPAN,
  type StudioAutoBoxMode,
} from './constants';
import { ImageNavigator } from './ImageNavigator';
import { CaptionEditorPanel, ObjectDetailsPanel } from './InspectorPanels';
import { LayersPanel } from './LayersPanel';
import { RecaptionSettingsModal } from './RecaptionSettingsModal';
import { PlainThumb, StudioMedia } from './StudioMedia';
import { StudioToolbar } from './StudioToolbar';
import { StandaloneBoxDetailsPanel } from './StandaloneBoxDetailsPanel';
import { StandaloneBoxesPanel } from './StandaloneBoxesPanel';
import { StandaloneBoxesToolRail } from './StandaloneBoxesToolRail';
import { StandaloneLayerDetailsPanel } from './StandaloneLayerDetailsPanel';
import {
  StandaloneImagePalettePanel,
  type PaletteLayer,
  type PaletteReviewIssue,
  type PaletteSwatch,
} from './StandaloneImagePalettePanel';
import { StandaloneJsonWorkspace } from './StandaloneJsonWorkspace';
import { StandaloneStyleBackgroundPanel } from './StandaloneStyleBackgroundPanel';
import { ToolRail } from './ToolRail';
import advancedStyles from './advanced-workspace.module.css';
import {
  maxNewTokensForRecaptionOutputFormat,
  modelOptionsForRecaptionProvider,
  nextAutoBoxModelForProvider,
  nextRecaptionModelForProvider,
  normalizeRecaptionProvider,
  normalizeStudioBoxProvider,
  normalizedRecaptionMaxNewTokens,
  ollamaModelOptions,
  persistedRecaptionQueueEntry,
  promptForRecaptionOutputFormat,
  providerLabel,
  purgeLegacyPersistedRecaptionQueues,
  readPersistedRecaptionQueue,
  readRecaptionSettingsPreset,
  recaptionQueueStorageKey,
  recaptionSettingsStorageKey,
  type PersistedRecaptionQueue,
  type RecaptionLoadStatus,
  type RecaptionModelOption,
  type RecaptionOutputFormat,
  type RecaptionProvider,
  type RecaptionQueueEntry,
  type RecaptionSettingsPreset,
  type StudioBoxProvider,
} from './recaption';
import type {
  BulkCaptionActionRequest,
  BulkCaptionActionResult,
  CaptionCacheEntry,
  CaptionTab,
  DatasetImageStudioProps,
  DatasetStudioItem,
  DeleteImagesResult,
  ImageSize,
  ToolMode,
} from './types';
import {
  captionResponseToText,
  clampIndex,
  isLayerCaptionRequestForItem,
  itemKey,
  itemKind,
  itemName,
  isPlainTextCaptionItem,
  layerCaptionRequestKey,
  layerCaptionTargetText,
  normalizeHexColor,
  pendingCaptionLayerStillMatches,
  reindexLayerIndexSetAfterDelete,
  reindexLayerIndexSetAfterInsert,
  remapLayerIndexArrayForMove,
  remapLayerIndexForMove,
  remapLayerIndexSetForMove,
  responseErrorMessage,
  scheduleIdleTask,
  statusForCaption,
} from './utils';
type RefusalCaptionAuditResponse = {
  refusals?: Record<string, unknown>;
};
type CaptionHistoryEntry = {
  caption: string;
  selectedElementIndex: number | null;
  hiddenLayerIndexes: number[];
  lockedLayerIndexes: number[];
  overlapElementStack: number[];
};
const ADVANCED_WORKSPACE_TOOLS = [
  { value: 'boxes', label: 'Boxes', icon: ScanLine },
  { value: 'layers', label: 'Layers', icon: Layers3 },
  { value: 'style', label: 'Style', icon: Sparkles },
  { value: 'palettes', label: 'Palettes', icon: Palette },
  { value: 'json', label: 'JSON', icon: Braces },
] as const;
type AdvancedWorkspaceMode = (typeof ADVANCED_WORKSPACE_TOOLS)[number]['value'];
function paletteLayerLabel(element: unknown, index: number) {
  if (typeof element !== 'object' || element === null) return `Layer ${index + 1}`;
  const record = element as Record<string, unknown>;
  const source = record.type === 'text' ? record.text || record.desc : record.desc;
  if (typeof source !== 'string' || !source.trim()) return `${record.type === 'text' ? 'Text' : 'Layer'} ${index + 1}`;
  const firstClause = source.trim().split(/[,.]/, 1)[0].trim();
  if (firstClause.length <= 34) return firstClause;
  return `${firstClause.slice(0, 31).trimEnd()}…`;
}
function formatByteSize(bytes?: number | null) {
  if (!bytes || bytes < 1) return '—';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}
function formatStudioDate(value?: string | null) {
  if (!value) return '—';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return '—';
  return new Intl.DateTimeFormat(undefined, { month: 'short', day: 'numeric', year: 'numeric' }).format(date);
}
export default function DatasetImageStudio(props: DatasetImageStudioProps) {
  const hydrated = useHydrated();
  return hydrated ? (
    <DatasetImageStudioContent
      key={JSON.stringify([props.datasetName, props.workerID, props.datasetPath])}
      {...props}
    />
  ) : null;
}

function DatasetImageStudioContent({
  datasetName,
  workerID,
  datasetPath,
  items,
  isAutoCaptioning,
  liveCaptionRefresh = false,
  rootCaption,
  captionAction,
  watcherAction,
  presentation = 'studio',
  onUnsavedChange,
  onRefresh,
  onAddImages,
  onConvertDatasetToJson,
  onDeleteImages,
  onPlainItemCaptioned,
}: DatasetImageStudioProps) {
  const { workers } = useRemoteOllamaWorkers();
  const [selectedIndex, setSelectedIndex] = useState(0);
  const selectedItem = items[selectedIndex] || null;
  const selectedKey = selectedItem ? itemKey(selectedItem) : '';
  const canPersistRecaptionState = true;

  const recaptionStorageKey = useMemo(
    () => recaptionSettingsStorageKey({ datasetName, datasetPath, workerID }),
    [datasetName, datasetPath, workerID],
  );

  const recaptionQueueStorageKeyValue = useMemo(
    () => recaptionQueueStorageKey({ datasetName, datasetPath, workerID }),
    [datasetName, datasetPath, workerID],
  );

  const approvalStorageKey = useMemo(
    () => `caption-studio:approvals:${'global'}:${workerID}:${datasetName}`,
    [datasetName, workerID],
  );

  const settingsScope = JSON.stringify([canPersistRecaptionState, recaptionStorageKey, rootCaption]);
  const [initialPreset] = useScopedState(settingsScope, () =>
    canPersistRecaptionState ? readRecaptionSettingsPreset(recaptionStorageKey) : null,
  );
  const [captionCache] = useState(createCaptionCache);
  const { entries: captionCacheSnapshot, version: captionCacheVersion } = useSyncExternalStore(
    captionCache.subscribe,
    captionCache.getSnapshot,
    captionCache.getSnapshot,
  );

  const [captionText, setCaptionText] = useScopedState(selectedKey, () => captionCache.get(selectedKey)?.caption ?? '');
  const [savedCaption, setSavedCaption] = useScopedState(selectedKey, () => captionCache.get(selectedKey)?.saved ?? '');
  const [isCaptionLoaded, setIsCaptionLoaded] = useScopedState(
    selectedKey,
    () => captionCache.get(selectedKey)?.loaded ?? false,
  );
  const [isSaving, setIsSaving] = useState(false);
  const [isDeletingImages, setIsDeletingImages] = useState(false);
  const [deleteMessage, setDeleteMessage] = useState('');
  const [activeTool, setActiveTool] = useState<ToolMode>('select');
  const [selectedElementIndex, setSelectedElementIndex] = useState<number | null>(null);
  const [captionTab, setCaptionTab] = useState<CaptionTab>('caption');
  const [zoom, setZoom] = useState(1);
  const [undoStack, setUndoStack] = useState<CaptionHistoryEntry[]>([]);
  const [redoStack, setRedoStack] = useState<CaptionHistoryEntry[]>([]);
  const [autoBoxProvider, setAutoBoxProvider] = useState<StudioBoxProvider>('openrouter');
  const [autoBoxModel, setAutoBoxModel] = useState(DEFAULT_OPENROUTER_BOX_MODEL);
  const [recaptionProvider, setRecaptionProvider] = useScopedState<RecaptionProvider>(
    settingsScope,
    initialPreset?.provider ?? 'openrouter',
  );
  const [recaptionModel, setRecaptionModel] = useScopedState(
    settingsScope,
    initialPreset?.model ?? DEFAULT_OPENROUTER_BOX_MODEL,
  );
  const [recaptionOutputFormat, setRecaptionOutputFormat] = useScopedState<RecaptionOutputFormat>(
    settingsScope,
    initialPreset?.outputFormat ?? 'text',
  );
  const [recaptionPrompt, setRecaptionPrompt] = useScopedState(
    settingsScope,
    initialPreset?.prompt ?? defaultImageCaptionPrompt,
  );
  const [recaptionSystemPrompt, setRecaptionSystemPrompt] = useScopedState(
    settingsScope,
    initialPreset?.systemPrompt ?? (rootCaption?.trim() || ''),
  );
  const [recaptionMaxNewTokens, setRecaptionMaxNewTokens] = useScopedState(
    settingsScope,
    initialPreset?.maxNewTokens ?? 256,
  );
  const [isRecaptionModalOpen, setIsRecaptionModalOpen] = useState(false);
  const [recaptionMessage, setRecaptionMessage] = useState('');
  const [hasRecaptionSettingsForDataset, setHasRecaptionSettingsForDataset] = useScopedState(
    settingsScope,
    Boolean(initialPreset),
  );
  const [recaptionEntries, setRecaptionEntries] = useState<RecaptionQueueEntry[]>([]);
  const activeRecaptionEntry = recaptionEntries[0] ?? null;
  const recaptionQueue = useMemo(() => recaptionEntries.slice(1), [recaptionEntries]);
  const isRecaptioning = activeRecaptionEntry !== null;
  const activeRecaptionLabel = activeRecaptionEntry?.name ?? '';
  const activeRecaptionKey = activeRecaptionEntry?.key ?? '';
  const runningRecaptionRef = useRef<string | null>(null);
  const [persistedQueue] = useState(() =>
    canPersistRecaptionState ? readPersistedRecaptionQueue(recaptionQueueStorageKeyValue) : null,
  );
  const [queueRestored, setQueueRestored] = useState(!persistedQueue);
  const [recaptionRootPrompt, setRecaptionRootPrompt] = useScopedState(settingsScope, rootCaption?.trim() || '');
  const [recaptionRootPromptStatus, setRecaptionRootPromptStatus] = useScopedState<RecaptionLoadStatus>(
    settingsScope,
    rootCaption !== undefined
      ? rootCaption?.trim()
        ? 'success'
        : 'idle'
      : datasetName && workerID === 'local'
        ? 'loading'
        : 'idle',
  );
  const [recaptionRemoteWorkerId, setRecaptionRemoteWorkerId] = useScopedState(
    settingsScope,
    initialPreset?.remoteWorkerId ?? '',
  );
  const remoteModelScope = JSON.stringify([recaptionProvider, recaptionRemoteWorkerId]);
  const [recaptionRemoteModelOptions, setRecaptionRemoteModelOptions] = useScopedState<RecaptionModelOption[]>(
    remoteModelScope,
    [],
  );
  const [recaptionRemoteModelStatus, setRecaptionRemoteModelStatus] = useScopedState<RecaptionLoadStatus>(
    remoteModelScope,
    recaptionProvider === 'remote_ollama' && recaptionRemoteWorkerId ? 'loading' : 'idle',
  );
  const [recaptionRemoteModelError, setRecaptionRemoteModelError] = useScopedState(remoteModelScope, '');
  const [remoteOllamaWorkerId, setRemoteOllamaWorkerId] = useState('');
  const [autoBoxMode, setAutoBoxMode] = useState<StudioAutoBoxMode>('redetect_unlocked');
  const [autoBoxRefine, setAutoBoxRefine] = useState(false);
  const [isGeneratingBoxes, setIsGeneratingBoxes] = useState(false);
  const [autoBoxMessage, setAutoBoxMessage] = useScopedState(selectedKey, '');
  const [overwriteLayerText, setOverwriteLayerText] = useState(false);
  const [isBatchCaptioningLayers, setIsBatchCaptioningLayers] = useState(false);
  const [batchLayerCaptionProgress, setBatchLayerCaptionProgress] = useState<{
    completed: number;
    total: number;
  } | null>(null);
  const batchLayerCaptionAbortRef = useRef<AbortController | null>(null);
  const [captioningLayerKeys, setCaptioningLayerKeys] = useState<Set<string>>(() => new Set());
  const [layerCaptionMessages, setLayerCaptionMessages] = useState<Record<string, string>>({});
  const [selectedImageSize, setSelectedImageSize] = useScopedState<ImageSize | null>(selectedKey, null);
  const [hiddenLayerIndexes, setHiddenLayerIndexes] = useScopedState<Set<number>>(selectedKey, () => new Set());
  const [lockedLayerIndexes, setLockedLayerIndexes] = useScopedState<Set<number>>(selectedKey, () => new Set());
  const [overlapElementStack, setOverlapElementStack] = useScopedState<number[]>(selectedKey, []);
  const [activePaletteSamplerIndex, setActivePaletteSamplerIndex] = useScopedState<number | null>(selectedKey, null);
  const [activeImagePaletteSamplerIndex, setActiveImagePaletteSamplerIndex] = useScopedState<number | null>(
    selectedKey,
    null,
  );
  const [paletteImageElement, setPaletteImageElement] = useScopedState<HTMLImageElement | null>(selectedKey, null);
  const [paletteExtraction, setPaletteExtraction] = useScopedState<ImagePaletteExtraction | null>(selectedKey, null);
  const [appliedPaletteExtractionKey, setAppliedPaletteExtractionKey] = useScopedState<string | null>(
    selectedKey,
    null,
  );
  const [isExtractingPalette, setIsExtractingPalette] = useState(false);
  const [paletteExtractionMessage, setPaletteExtractionMessage] = useScopedState(selectedKey, '');
  const [selectedImagePaletteColor, setSelectedImagePaletteColor] = useScopedState<string | null>(selectedKey, null);
  const [storedApprovedKeys, setApprovedKeys] = useScopedState<Set<string>>(approvalStorageKey, () => {
    try {
      const stored: unknown = JSON.parse(window.localStorage.getItem(approvalStorageKey) || '[]');
      return new Set(Array.isArray(stored) ? stored.filter((value): value is string => typeof value === 'string') : []);
    } catch {
      return new Set();
    }
  });
  const approvedKeys = useMemo(
    () => new Set(items.map(itemKey).filter(key => storedApprovedKeys.has(key))),
    [items, storedApprovedKeys],
  );
  const [workbenchHeight, setWorkbenchHeight] = useState(318);
  const [workbenchCollapsed, setWorkbenchCollapsed] = useState(false);
  const [toolsMenuOpen, setToolsMenuOpen] = useState(false);
  const [toolsMenuPosition, setToolsMenuPosition] = useState({ left: 0, top: 0 });
  const toolsButtonRef = useRef<HTMLButtonElement | null>(null);
  const toolsMenuRef = useRef<HTMLDivElement | null>(null);
  const [autoBoxesPanelOpen, setAutoBoxesPanelOpen] = useState(false);
  const [advancedMode, setAdvancedMode] = useState<AdvancedWorkspaceMode | null>(null);
  const [advancedInspectorOpen, setAdvancedInspectorOpen] = useState(true);
  const advancedCaptionRef = useRef<HTMLElement>(null);
  const [jsonDraft, setJsonDraft] = useState('');
  const [jsonDraftBaseCaption, setJsonDraftBaseCaption] = useState('');
  const [jsonDraftKey, setJsonDraftKey] = useState('');
  const [jsonSelectedSectionId, setJsonSelectedSectionId] = useState('elements');
  const [jsonSelectedPath, setJsonSelectedPath] = useState('compositional_deconstruction.elements');
  const saveCaptionRef = useRef<() => Promise<boolean>>(async () => true);
  const discardOnUnmountRef = useRef(false);
  const isSavingRef = useRef(false);
  const latestCaptionRef = useRef('');
  const savedCaptionRef = useRef('');
  const isDirtyRef = useRef(false);
  const selectedKeyRef = useRef('');
  const isRecaptioningRef = useRef(false);
  const recaptionQueueRef = useRef<RecaptionQueueEntry[]>([]);
  const recaptionModelRef = useRef(DEFAULT_OPENROUTER_BOX_MODEL);
  const recaptionSystemPromptRef = useRef('');
  const recaptionSystemPromptTouchedRef = useRef(false);
  const captureHistoryEntry = useCallback(
    (caption: string): CaptionHistoryEntry => ({
      caption,
      selectedElementIndex,
      hiddenLayerIndexes: [...hiddenLayerIndexes],
      lockedLayerIndexes: [...lockedLayerIndexes],
      overlapElementStack: [...overlapElementStack],
    }),
    [hiddenLayerIndexes, lockedLayerIndexes, overlapElementStack, selectedElementIndex],
  );
  const restoreHistoryEntry = useCallback(
    (entry: CaptionHistoryEntry) => {
      latestCaptionRef.current = entry.caption;
      setCaptionText(entry.caption);
      setJsonDraft(entry.caption);
      setJsonDraftBaseCaption(entry.caption);
      setJsonDraftKey(selectedKeyRef.current);
      setSelectedElementIndex(entry.selectedElementIndex);
      setHiddenLayerIndexes(new Set(entry.hiddenLayerIndexes));
      setLockedLayerIndexes(new Set(entry.lockedLayerIndexes));
      setOverlapElementStack(entry.overlapElementStack);
      setActivePaletteSamplerIndex(null);
    },
    [
      setCaptionText,
      setHiddenLayerIndexes,
      setLockedLayerIndexes,
      setOverlapElementStack,
      setActivePaletteSamplerIndex,
    ],
  );
  const writeCaptionCache = useCallback((key: string, entry: CaptionCacheEntry) => {
    captionCache.set(key, entry);
  }, []);
  const clampedSelectedIndex = clampIndex(selectedIndex, items.length);
  if (selectedIndex !== clampedSelectedIndex) setSelectedIndex(clampedSelectedIndex);
  const selectedName = selectedItem
    ? `${itemName(selectedItem)}${selectedItem.kind === 'plain' && selectedItem.layerCount ? ` · ${selectedItem.layerCount} layers` : ''}`
    : '';
  const selectedKind = selectedItem ? itemKind(selectedItem) : 'image';
  const plainAuditItemPaths = useMemo(() => items.flatMap(item => (item.kind === 'plain' ? [item.path] : [])), [items]);
  const plainAuditKey = useMemo(() => plainAuditItemPaths.join('\n'), [plainAuditItemPaths]);
  const remoteWorkerOptions = useMemo(
    () => workers.filter(worker => worker.enabled).map(worker => ({ value: worker.id, label: worker.name })),
    [workers],
  );
  const remoteWorkerOptionValues = useMemo(
    () => new Set(remoteWorkerOptions.map(option => option.value)),
    [remoteWorkerOptions],
  );
  const autoBoxProviderLabel = providerLabel(autoBoxProvider);
  const recaptionModelOptions = useMemo(() => {
    return modelOptionsForRecaptionProvider(recaptionProvider, recaptionRemoteModelOptions);
  }, [recaptionProvider, recaptionRemoteModelOptions]);
  const captionParse = useMemo(
    () => parseIdeogramCaption(captionText, selectedImageSize ?? undefined),
    [captionText, selectedImageSize],
  );
  const isIdeogram = captionParse.kind === 'ideogram';
  const imagePaletteColors = useMemo(() => {
    if (captionParse.kind !== 'ideogram') return [];
    const style = captionParse.data.style_description;
    if (typeof style !== 'object' || style === null || Array.isArray(style)) return [];
    return normalizeIdeogramColorPalette((style as Record<string, unknown>).color_palette, 16);
  }, [captionParse]);
  const paletteLayers = useMemo<PaletteLayer[]>(() => {
    if (captionParse.kind !== 'ideogram') return [];
    return captionParse.elements.map((element, elementIndex) => {
      const record = typeof element === 'object' && element !== null ? (element as Record<string, unknown>) : {};
      return {
        elementIndex,
        label: paletteLayerLabel(element, elementIndex),
        colorPalette: normalizeIdeogramColorPalette(record.color_palette),
      };
    });
  }, [captionParse]);
  const boxes = isIdeogram ? captionParse.boxes : [];
  const selectedElement =
    isIdeogram && selectedElementIndex != null ? (captionParse.elements[selectedElementIndex] ?? null) : null;
  const selectedBox = boxes.find(box => box.elementIndex === selectedElementIndex) || null;
  const selectedLayerCaptionKey =
    selectedKey && selectedElementIndex != null ? layerCaptionRequestKey(selectedKey, selectedElementIndex) : '';
  const selectedLayerIsCaptioning = Boolean(
    selectedLayerCaptionKey && captioningLayerKeys.has(selectedLayerCaptionKey),
  );
  const hasCurrentImageCaptioningLayer = Boolean(
    selectedKey &&
      Array.from(captioningLayerKeys).some(requestKey => isLayerCaptionRequestForItem(requestKey, selectedKey)),
  );
  const selectedLayerCaptionMessage = selectedLayerCaptionKey
    ? layerCaptionMessages[selectedLayerCaptionKey] || ''
    : '';
  const selectedPalette = Array.isArray(selectedElement?.color_palette) ? selectedElement.color_palette : [];
  const isDirty = captionText.trim() !== savedCaption.trim();
  const jsonDraftDirty = advancedMode === 'json' && jsonDraftKey === selectedKey && jsonDraft !== jsonDraftBaseCaption;
  const hasUnsavedChanges = isDirty || jsonDraftDirty;
  const jsonDraftAnalysis = useMemo(() => analyzeCaptionJsonDraft(jsonDraft), [jsonDraft]);
  const appliedJsonAnalysis = useMemo(() => analyzeCaptionJsonDraft(captionText), [captionText]);
  const jsonNavigatorAnalysis = jsonDraftAnalysis.validity === 'valid' ? jsonDraftAnalysis : appliedJsonAnalysis;
  const captionStatus = statusForCaption(captionText, isCaptionLoaded);
  const isPlainTextItem = isPlainTextCaptionItem(selectedItem);
  const canAnnotate = isIdeogram && selectedKind === 'image' && isCaptionLoaded;
  const canConvertDataset = Boolean(datasetPath && onConvertDatasetToJson);
  const canBootstrapIdeogram =
    isCaptionLoaded &&
    selectedKind === 'image' &&
    !isPlainTextItem &&
    !(autoBoxProvider === 'remote_ollama' && !remoteOllamaWorkerId) &&
    !isGeneratingBoxes &&
    !isBatchCaptioningLayers &&
    !hasCurrentImageCaptioningLayer &&
    !isAutoCaptioning;
  const autoBoxDisabledReason = !isCaptionLoaded
    ? 'Load the caption first.'
    : selectedKind !== 'image'
      ? 'Auto Boxes works on images only.'
      : isPlainTextItem
        ? 'Auto Boxes is unavailable on standalone text files.'
        : !isIdeogram && autoBoxMode !== 'bootstrap_ideogram'
          ? 'Auto Boxes requires Ideogram JSON (or choose Bootstrap Ideogram + Regions).'
          : autoBoxProvider === 'remote_ollama' && !remoteOllamaWorkerId
            ? 'Select a Remote Ollama endpoint.'
            : !selectedImageSize && autoBoxMode !== 'bootstrap_ideogram'
              ? 'Image size pending.'
              : '';
  const canGenerateAutoBoxes =
    !autoBoxDisabledReason &&
    !isGeneratingBoxes &&
    !isBatchCaptioningLayers &&
    !hasCurrentImageCaptioningLayer &&
    !isAutoCaptioning;
  const selectedLayerHasCaptionTarget = Boolean(selectedBox || layerCaptionTargetText(selectedElement));
  const layerCaptionDisabledReason = !isCaptionLoaded
    ? 'Load the caption first.'
    : selectedKind !== 'image'
      ? 'Caption Layer works on images only.'
      : !isIdeogram
        ? 'Caption Layer requires Ideogram JSON.'
        : autoBoxProvider === 'remote_ollama' && !remoteOllamaWorkerId
          ? 'Select a Remote Ollama endpoint.'
          : !selectedImageSize
            ? 'Image size pending.'
            : !selectedElement || selectedElementIndex == null
              ? 'Select a layer.'
              : !selectedLayerHasCaptionTarget
                ? 'Add a layer label or draw a box first.'
                : '';
  const canCaptionSelectedLayer =
    !layerCaptionDisabledReason && !selectedLayerIsCaptioning && !isGeneratingBoxes && !isAutoCaptioning;
  const canRecaptionSelectedImage =
    Boolean(selectedItem) && selectedKind === 'image' && isCaptionLoaded && !isAutoCaptioning && !isSaving;
  const selectedRecaptionIsRunning = Boolean(selectedKey && isRecaptioning && activeRecaptionKey === selectedKey);
  const selectedRecaptionIsQueued = Boolean(selectedKey && recaptionQueue.some(entry => entry.key === selectedKey));
  const layerStructureDisabledReason = !isCaptionLoaded
    ? 'Load the caption first.'
    : !isIdeogram
      ? 'Layers require an Ideogram JSON caption.'
      : selectedKind !== 'image'
        ? 'Layers are available for images only.'
        : isSaving
          ? 'Wait for the current save to finish.'
          : isAutoCaptioning
            ? 'Dataset auto-captioning is editing this caption.'
            : hasCurrentImageCaptioningLayer
              ? 'Wait for the active layer caption request to finish.'
              : isGeneratingBoxes
                ? 'Wait for Auto Boxes to finish.'
                : selectedRecaptionIsRunning || selectedRecaptionIsQueued
                  ? "Wait for this image's recaption request to finish."
                  : '';
  const jsonWorkspaceDisabledReason = !isCaptionLoaded
    ? 'Load the caption before editing JSON.'
    : isPlainTextItem
      ? 'This asset uses a plain-text caption.'
      : isAutoCaptioning
        ? 'Dataset auto-captioning is editing this caption.'
        : isSaving
          ? 'Wait for the current save to finish.'
          : '';
  const jsonWorkspaceDisabled = Boolean(jsonWorkspaceDisabledReason);
  const hasPendingRecaptions = isRecaptioning || recaptionQueue.length > 0;
  const canQueueSelectedRecaption =
    canRecaptionSelectedImage && !selectedRecaptionIsRunning && !selectedRecaptionIsQueued;
  const recaptionFeedback = isRecaptioning
    ? `Recaptioning${activeRecaptionLabel ? ` ${activeRecaptionLabel}` : ''}${recaptionQueue.length ? `, ${recaptionQueue.length} queued` : ''}.`
    : recaptionQueue.length
      ? `${recaptionQueue.length} recaption${recaptionQueue.length === 1 ? '' : 's'} queued.`
      : recaptionMessage;
  const persistApprovedKeys = useCallback(
    (next: Set<string>) => {
      setApprovedKeys(next);
      try {
        window.localStorage.setItem(approvalStorageKey, JSON.stringify([...next]));
      } catch {
        // Approval state is a convenience layer; caption saves remain authoritative.
      }
    },
    [approvalStorageKey, setApprovedKeys],
  );
  useEffect(() => {
    latestCaptionRef.current = captionText;
    discardOnUnmountRef.current = false;
  }, [captionText]);
  useEffect(() => {
    discardOnUnmountRef.current = false;
  }, [jsonDraft, selectedKey]);
  useEffect(() => {
    return () => {
      batchLayerCaptionAbortRef.current?.abort();
    };
  }, [selectedKey]);
  useEffect(() => {
    recaptionSystemPromptRef.current = recaptionSystemPrompt;
  }, [recaptionSystemPrompt]);
  useEffect(() => {
    recaptionModelRef.current = recaptionModel;
  }, [recaptionModel]);
  useEffect(() => {
    isRecaptioningRef.current = isRecaptioning;
  }, [isRecaptioning]);
  useEffect(() => {
    recaptionQueueRef.current = recaptionQueue;
  }, [recaptionQueue]);
  useEffect(() => {
    purgeLegacyPersistedRecaptionQueues();
  }, []);
  if (!queueRestored && items.length > 0) {
    setQueueRestored(true);
    if (canPersistRecaptionState && persistedQueue) {
      const itemByKey = new Map(items.map(item => [itemKey(item), item] as const));
      const seen = new Set<string>();
      const restored = [persistedQueue.active, ...persistedQueue.queue].flatMap(entry => {
        if (!entry || seen.has(entry.key)) return [];
        const item = itemByKey.get(entry.key);
        if (!item) return [];
        seen.add(entry.key);
        return [
          {
            id: entry.id || 'restored:' + entry.key,
            item,
            key: entry.key,
            name: entry.name || itemName(item),
            existingCaption: null,
            settings: entry.settings,
          },
        ];
      });
      setRecaptionEntries(restored);
      if (restored.length) setRecaptionMessage('Restored ' + restored.length + ' recaptions after refresh.');
    }
  }
  useEffect(() => {
    const storageKey = recaptionQueueStorageKeyValue;
    if (!canPersistRecaptionState) return;
    if (!storageKey || !queueRestored || typeof window === 'undefined') return;
    try {
      if (!activeRecaptionEntry && recaptionQueue.length === 0) {
        window.localStorage.removeItem(storageKey);
        return;
      }
      const snapshot: PersistedRecaptionQueue = {
        version: 2,
        active: activeRecaptionEntry ? persistedRecaptionQueueEntry(activeRecaptionEntry, 'running') : null,
        queue: recaptionQueue.map(entry => persistedRecaptionQueueEntry(entry, 'queued')),
        updatedAt: new Date().toISOString(),
      };
      window.localStorage.setItem(storageKey, JSON.stringify(snapshot));
    } catch {
      // Recaption state remains in memory; caption editing/saving does not depend on storage.
    }
  }, [activeRecaptionEntry, canPersistRecaptionState, queueRestored, recaptionQueue, recaptionQueueStorageKeyValue]);
  useEffect(() => {
    savedCaptionRef.current = savedCaption;
    isDirtyRef.current = hasUnsavedChanges;
  }, [hasUnsavedChanges, savedCaption]);
  useEffect(() => {
    onUnsavedChange?.(hasUnsavedChanges);
  }, [hasUnsavedChanges, onUnsavedChange]);
  useEffect(() => {
    return () => onUnsavedChange?.(false);
  }, [onUnsavedChange]);
  useEffect(() => {
    if (!hasUnsavedChanges) return;
    const warnBeforeUnload = (event: BeforeUnloadEvent) => {
      event.preventDefault();
      event.returnValue = '';
    };
    window.addEventListener('beforeunload', warnBeforeUnload);
    return () => window.removeEventListener('beforeunload', warnBeforeUnload);
  }, [hasUnsavedChanges]);
  useEffect(() => {
    if (!hasUnsavedChanges) return;
    type NavigationEventLike = Event & {
      navigationType?: string;
    };
    const navigation = (
      window as Window & {
        navigation?: EventTarget;
      }
    ).navigation;
    const confirmTraversal = (event: Event) => {
      if ((event as NavigationEventLike).navigationType !== 'traverse') return;
      const shouldLeave = window.confirm(
        'You have unapplied or unsaved caption changes. Leave Caption Studio and discard them?',
      );
      if (shouldLeave) {
        discardOnUnmountRef.current = true;
      } else {
        event.preventDefault();
      }
    };
    if (navigation) {
      navigation.addEventListener('navigate', confirmTraversal);
      return () => navigation.removeEventListener('navigate', confirmTraversal);
    }
    const restoreAfterCancelledTraversal = () => {
      const shouldLeave = window.confirm(
        'You have unapplied or unsaved caption changes. Leave Caption Studio and discard them?',
      );
      if (shouldLeave) {
        discardOnUnmountRef.current = true;
      } else {
        window.history.forward();
      }
    };
    window.addEventListener('popstate', restoreAfterCancelledTraversal);
    return () => window.removeEventListener('popstate', restoreAfterCancelledTraversal);
  }, [hasUnsavedChanges]);
  useEffect(() => {
    if (!hasUnsavedChanges) return;
    const confirmInternalLink = (event: MouseEvent) => {
      if (
        event.defaultPrevented ||
        event.button !== 0 ||
        event.metaKey ||
        event.ctrlKey ||
        event.shiftKey ||
        event.altKey
      ) {
        return;
      }
      const target = event.target instanceof Element ? event.target.closest<HTMLAnchorElement>('a[href]') : null;
      if (!target || target.target === '_blank' || target.hasAttribute('download')) return;
      const destination = new URL(target.href, window.location.href);
      if (destination.origin !== window.location.origin) return;
      if (destination.href === window.location.href) return;
      const shouldLeave = window.confirm(
        'You have unapplied or unsaved caption changes. Leave Caption Studio and discard them?',
      );
      if (shouldLeave) {
        discardOnUnmountRef.current = true;
        return;
      }
      event.preventDefault();
      event.stopImmediatePropagation();
    };
    document.addEventListener('click', confirmInternalLink, true);
    return () => document.removeEventListener('click', confirmInternalLink, true);
  }, [hasUnsavedChanges]);
  useEffect(() => {
    selectedKeyRef.current = selectedKey;
  }, [selectedKey]);
  const [previousSelectedItem, setPreviousSelectedItem] = useState(selectedItem);
  if (previousSelectedItem !== selectedItem) {
    setPreviousSelectedItem(selectedItem);
    if (isPlainTextCaptionItem(selectedItem)) setCaptionTab('caption');
  }
  if (advancedMode === 'json' && selectedKey && isCaptionLoaded && jsonDraftKey !== selectedKey) {
    setJsonDraft(captionText);
    setJsonDraftBaseCaption(captionText);
    setJsonDraftKey(selectedKey);
    setJsonSelectedSectionId('elements');
    setJsonSelectedPath(
      selectedElementIndex == null
        ? 'compositional_deconstruction.elements'
        : `compositional_deconstruction.elements[${selectedElementIndex}]`,
    );
  }
  if (
    advancedMode === 'json' &&
    jsonDraftKey === selectedKey &&
    jsonDraft === jsonDraftBaseCaption &&
    jsonDraftBaseCaption !== captionText
  ) {
    setJsonDraft(captionText);
    setJsonDraftBaseCaption(captionText);
  }
  const jsonElementPath =
    jsonNavigatorAnalysis.elements.find(element => element.index === selectedElementIndex)?.path ||
    'compositional_deconstruction.elements[' + selectedElementIndex + ']';
  const jsonSelectionScope = JSON.stringify([advancedMode, selectedElementIndex, jsonElementPath]);
  const [previousJsonSelection, setPreviousJsonSelection] = useState(jsonSelectionScope);
  if (previousJsonSelection !== jsonSelectionScope) {
    setPreviousJsonSelection(jsonSelectionScope);
    if (advancedMode === 'json' && selectedElementIndex != null) {
      setJsonSelectedSectionId('elements');
      setJsonSelectedPath(jsonElementPath);
    }
  }
  if (selectedImagePaletteColor && !imagePaletteColors.includes(selectedImagePaletteColor))
    setSelectedImagePaletteColor(null);
  const [previousElementIndex, setPreviousElementIndex] = useState(selectedElementIndex);
  if (previousElementIndex !== selectedElementIndex) {
    setPreviousElementIndex(selectedElementIndex);
    setActivePaletteSamplerIndex(null);
  }
  useEffect(() => {
    if (advancedMode !== 'palettes' || !paletteImageElement) return;
    let cancelled = false;
    const animationFrame = window.requestAnimationFrame(() => {
      try {
        const analysis = extractPaletteFromImage(paletteImageElement, 8);
        if (!cancelled) setPaletteExtraction(analysis);
      } catch {
        if (!cancelled) setPaletteExtraction(null);
      }
    });
    return () => {
      cancelled = true;
      window.cancelAnimationFrame(animationFrame);
    };
  }, [advancedMode, paletteImageElement, selectedKey, setPaletteExtraction]);
  if (
    autoBoxProvider === 'remote_ollama' &&
    remoteWorkerOptions.length > 0 &&
    (!remoteOllamaWorkerId || !remoteWorkerOptionValues.has(remoteOllamaWorkerId))
  )
    setRemoteOllamaWorkerId(remoteWorkerOptions[0].value);
  if (
    recaptionProvider === 'remote_ollama' &&
    remoteWorkerOptions.length > 0 &&
    (!recaptionRemoteWorkerId || !remoteWorkerOptionValues.has(recaptionRemoteWorkerId))
  )
    setRecaptionRemoteWorkerId(remoteWorkerOptions[0].value);
  const applyRecaptionRootPrompt = useCallback(
    (value: string) => {
      const trimmed = value.trim();
      setRecaptionRootPrompt(trimmed);
      if (!trimmed || recaptionSystemPromptTouchedRef.current || recaptionSystemPromptRef.current.trim()) return;
      recaptionSystemPromptRef.current = trimmed;
      setRecaptionSystemPrompt(trimmed);
    },
    [setRecaptionRootPrompt, setRecaptionSystemPrompt],
  );
  useEffect(() => {
    let cancelled = false;
    recaptionSystemPromptTouchedRef.current = Boolean(initialPreset);
    recaptionSystemPromptRef.current = initialPreset?.systemPrompt ?? rootCaption?.trim() ?? '';
    if (rootCaption !== undefined || !datasetName || workerID !== 'local') return;
    apiClient
      .post('/api/datasets/root-caption', {
        datasetName,
      })
      .then(response => {
        if (cancelled) return;
        if (response.data?.found) {
          applyRecaptionRootPrompt(response.data.systemPrompt || '');
          setRecaptionRootPromptStatus('success');
        } else {
          setRecaptionRootPromptStatus('idle');
        }
      })
      .catch(error => {
        if (cancelled) return;
        console.warn('Could not load dataset root prompt for recaption:', error);
        setRecaptionRootPromptStatus('error');
      });
    return () => {
      cancelled = true;
    };
  }, [applyRecaptionRootPrompt, datasetName, rootCaption, workerID, setRecaptionRootPromptStatus]);
  const useRecaptionRootPrompt = useCallback(() => {
    recaptionSystemPromptTouchedRef.current = true;
    recaptionSystemPromptRef.current = recaptionRootPrompt;
    setRecaptionSystemPrompt(recaptionRootPrompt);
  }, [recaptionRootPrompt, setRecaptionSystemPrompt]);
  const handleRecaptionSystemPromptChange = useCallback(
    (value: string) => {
      recaptionSystemPromptTouchedRef.current = true;
      recaptionSystemPromptRef.current = value;
      setRecaptionSystemPrompt(value);
    },
    [setRecaptionSystemPrompt],
  );
  const requestRecaptionRemoteModels = useCallback(
    (workerId = recaptionRemoteWorkerId, preferredModel = recaptionModelRef.current) => {
      if (!workerId) return Promise.resolve();
      const preferred = preferredModel.trim();
      return apiClient
        .get('/api/ollama-workers/' + encodeURIComponent(workerId) + '/models')
        .then(response => {
          const options = ollamaModelOptions(response.data?.models);
          setRecaptionRemoteModelOptions(options);
          setRecaptionRemoteModelStatus('success');
          setRecaptionRemoteModelError('');
          setRecaptionModel(currentModel => {
            const trimmed = preferred || currentModel.trim();
            if (!options.length) return '';
            return options.some(option => option.value === trimmed) ? trimmed : options[0].value;
          });
        })
        .catch((error: unknown) => {
          setRecaptionRemoteModelOptions([]);
          setRecaptionRemoteModelStatus('error');
          setRecaptionRemoteModelError(responseErrorMessage(error, 'Could not load Remote Ollama models.'));
        });
    },
    [
      recaptionRemoteWorkerId,
      setRecaptionModel,
      setRecaptionRemoteModelOptions,
      setRecaptionRemoteModelStatus,
      setRecaptionRemoteModelError,
    ],
  );
  const loadRecaptionRemoteModels = useCallback(
    (workerId = recaptionRemoteWorkerId, preferredModel = recaptionModelRef.current) => {
      setRecaptionRemoteModelStatus('loading');
      setRecaptionRemoteModelError('');
      setRecaptionRemoteModelOptions([]);
      return requestRecaptionRemoteModels(workerId, preferredModel);
    },
    [
      recaptionRemoteWorkerId,
      requestRecaptionRemoteModels,
      setRecaptionRemoteModelStatus,
      setRecaptionRemoteModelError,
      setRecaptionRemoteModelOptions,
    ],
  );
  useEffect(() => {
    if (recaptionProvider !== 'remote_ollama' || !recaptionRemoteWorkerId) return;
    void requestRecaptionRemoteModels(recaptionRemoteWorkerId);
  }, [requestRecaptionRemoteModels, recaptionProvider, recaptionRemoteWorkerId]);
  const handleAutoBoxProviderChange = useCallback((value: string) => {
    const nextProvider = normalizeStudioBoxProvider(value);
    setAutoBoxProvider(nextProvider);
    setAutoBoxModel(currentModel => nextAutoBoxModelForProvider(nextProvider, currentModel));
  }, []);
  const handleRecaptionProviderChange = useCallback(
    (value: string) => {
      const nextProvider = normalizeRecaptionProvider(value);
      setRecaptionProvider(nextProvider);
      if (nextProvider !== 'remote_ollama') {
        setRecaptionRemoteModelStatus('idle');
        setRecaptionRemoteModelError('');
      }
      setRecaptionModel(currentModel =>
        nextRecaptionModelForProvider(nextProvider, currentModel, recaptionRemoteModelOptions),
      );
    },
    [
      recaptionRemoteModelOptions,
      setRecaptionProvider,
      setRecaptionRemoteModelStatus,
      setRecaptionRemoteModelError,
      setRecaptionModel,
    ],
  );
  const handleRecaptionOutputFormatChange = useCallback(
    (value: RecaptionOutputFormat) => {
      setRecaptionOutputFormat(value);
      setRecaptionPrompt(currentPrompt => promptForRecaptionOutputFormat(value, currentPrompt));
      setRecaptionMaxNewTokens(current => maxNewTokensForRecaptionOutputFormat(value, current));
    },
    [setRecaptionOutputFormat, setRecaptionPrompt, setRecaptionMaxNewTokens],
  );
  const currentRecaptionSettings = useCallback(
    (): RecaptionSettingsPreset => ({
      provider: recaptionProvider,
      model: recaptionModel.trim(),
      outputFormat: recaptionOutputFormat,
      prompt: recaptionPrompt,
      systemPrompt: recaptionSystemPrompt,
      remoteWorkerId: recaptionRemoteWorkerId,
      maxNewTokens: normalizedRecaptionMaxNewTokens(recaptionMaxNewTokens),
    }),
    [
      recaptionMaxNewTokens,
      recaptionModel,
      recaptionOutputFormat,
      recaptionPrompt,
      recaptionProvider,
      recaptionRemoteWorkerId,
      recaptionSystemPrompt,
    ],
  );
  const persistRecaptionSettingsForDataset = useCallback(
    (settings: RecaptionSettingsPreset) => {
      if (!canPersistRecaptionState) {
        setHasRecaptionSettingsForDataset(true);
        return;
      }
      if (!recaptionStorageKey || typeof window === 'undefined') {
        setHasRecaptionSettingsForDataset(true);
        return;
      }
      try {
        window.localStorage.setItem(recaptionStorageKey, JSON.stringify(settings));
      } catch (error) {
        console.warn('Could not save recaption settings:', error);
      }
      setHasRecaptionSettingsForDataset(true);
    },
    [canPersistRecaptionState, recaptionStorageKey, setHasRecaptionSettingsForDataset],
  );
  const readCaptionForItem = useCallback(async (item: DatasetStudioItem, signal?: AbortSignal) => {
    const direct = isPlainTextCaptionItem(item);
    const response = await apiClient.post(
      '/api/caption/get',
      {
        imgPath: item.path,
        ...(direct ? { direct: true } : {}),
      },
      signal ? { signal } : undefined,
    );
    return captionResponseToText(response.data);
  }, []);
  useEffect(() => {
    const activeKeys = new Set(items.map(itemKey));
    for (const key of captionCache.keys()) if (!activeKeys.has(key)) captionCache.delete(key);
  }, [captionCache, items]);
  useEffect(() => {
    if (!selectedKey || captionCache.get(selectedKey)?.loaded) return;
    let cancelled = false;
    async function loadCaption() {
      try {
        if (!selectedItem) return;
        const text = await readCaptionForItem(selectedItem);
        if (cancelled) return;
        setCaptionText(text);
        setSavedCaption(text);
        setIsCaptionLoaded(true);
        writeCaptionCache(selectedKey, { caption: text, saved: text, loaded: true });
      } catch (error) {
        if (!cancelled) {
          console.error('Caption load failed:', error);
          setIsCaptionLoaded(true);
          writeCaptionCache(selectedKey, { caption: '', saved: '', loaded: true });
        }
      }
    }
    void loadCaption();
    return () => {
      cancelled = true;
    };
  }, [
    readCaptionForItem,
    selectedItem,
    selectedKey,
    writeCaptionCache,
    setCaptionText,
    setSavedCaption,
    setIsCaptionLoaded,
  ]);
  useEffect(() => {
    if (!selectedKey) return;
    writeCaptionCache(selectedKey, { caption: captionText, saved: savedCaption, loaded: isCaptionLoaded });
  }, [captionText, isCaptionLoaded, savedCaption, selectedKey, writeCaptionCache]);
  useEffect(() => {
    if (plainAuditItemPaths.length === 0) return;
    const controller = new AbortController();
    let cancelled = false;
    const runAudit = async () => {
      try {
        const response = await apiClient.post<RefusalCaptionAuditResponse>(
          '/api/datasets/refusal-caption-audit',
          {
            datasetName,
            worker_id: workerID,
            itemPaths: plainAuditItemPaths,
          },
          { signal: controller.signal },
        );
        if (cancelled || controller.signal.aborted) return;
        const refusals = response.data?.refusals || {};

        Object.entries(refusals).forEach(([key, captionValue]) => {
          if (typeof captionValue !== 'string') return;
          const previous = captionCache.get(key);
          if (previous?.loaded && previous.caption === captionValue && previous.saved === captionValue) return;
          captionCache.set(key, { caption: captionValue, saved: captionValue, loaded: true });

          if (selectedKeyRef.current === key && !isDirtyRef.current) {
            latestCaptionRef.current = captionValue;
            setCaptionText(captionValue);
            setSavedCaption(captionValue);
            setIsCaptionLoaded(true);
            setUndoStack([]);
            setRedoStack([]);
          }
        });
      } catch (error: any) {
        if (error?.name !== 'CanceledError' && error?.name !== 'AbortError' && !controller.signal.aborted) {
          console.warn('Caption refusal audit failed:', error);
        }
      }
    };
    const cancelScheduledAudit = scheduleIdleTask(() => void runAudit());
    return () => {
      cancelled = true;
      controller.abort();
      cancelScheduledAudit();
    };
  }, [datasetName, plainAuditItemPaths, plainAuditKey, workerID, setCaptionText, setSavedCaption, setIsCaptionLoaded]);
  useEffect(() => {
    const shouldLiveRefreshCaption = isAutoCaptioning || liveCaptionRefresh;
    if (!shouldLiveRefreshCaption || !selectedItem || !selectedKey) return;
    const requestKey = selectedKey;
    const controller = new AbortController();
    let busy = false;
    const pollSelectedCaption = async () => {
      if (busy || controller.signal.aborted) return;
      busy = true;
      try {
        const text = await readCaptionForItem(selectedItem, controller.signal);
        if (controller.signal.aborted || selectedKeyRef.current !== requestKey) return;
        const cached = captionCache.get(requestKey);
        if (cached?.caption === text && cached.saved === text && cached.loaded) return;
        captionCache.set(requestKey, { caption: text, saved: text, loaded: true });
        if (!isDirtyRef.current && savedCaptionRef.current !== text) {
          latestCaptionRef.current = text;
          setCaptionText(text);
          setSavedCaption(text);
          setIsCaptionLoaded(true);
          setUndoStack([]);
          setRedoStack([]);
        }
      } catch (error: any) {
        if (error?.name !== 'AbortError') {
          console.error('Caption refresh failed:', error);
        }
      } finally {
        busy = false;
      }
    };
    void pollSelectedCaption();
    const interval = window.setInterval(pollSelectedCaption, 5000);
    return () => {
      controller.abort();
      window.clearInterval(interval);
    };
  }, [
    isAutoCaptioning,
    liveCaptionRefresh,
    readCaptionForItem,
    selectedItem,
    selectedKey,
    setCaptionText,
    setSavedCaption,
    setIsCaptionLoaded,
  ]);
  if (isIdeogram && selectedElementIndex != null && !captionParse.elements[selectedElementIndex])
    setSelectedElementIndex(null);
  const elementCount = captionParse.kind === 'ideogram' ? captionParse.elements.length : 0;
  const [previousElementCount, setPreviousElementCount] = useState(elementCount);
  if (previousElementCount !== elementCount) {
    setPreviousElementCount(elementCount);
    setHiddenLayerIndexes(previous => new Set([...previous].filter(index => index < elementCount)));
    setLockedLayerIndexes(previous => new Set([...previous].filter(index => index < elementCount)));
    setOverlapElementStack(previous => previous.filter(index => index < elementCount));
  }
  const [autoSelectKey, setAutoSelectKey] = useState('');
  if (selectedKey && autoSelectKey !== selectedKey && isIdeogram && boxes.length > 0) {
    setAutoSelectKey(selectedKey);
    setSelectedElementIndex(boxes[0].elementIndex);
  }
  const saveCaptionForItem = useCallback(
    async (targetItem: DatasetStudioItem, targetKey: string, captionValue: string) => {
      const draftAtStart =
        selectedKeyRef.current === targetKey ? latestCaptionRef.current : captionCache.get(targetKey)?.caption;
      const value = isPlainTextCaptionItem(targetItem) ? captionValue : captionValue.trim();
      const response = await apiClient.post('/api/img/caption', {
        imgPath: targetItem.path,
        caption: value,
        direct: isPlainTextCaptionItem(targetItem),
      });
      onPlainItemCaptioned?.(
        targetItem.path,
        typeof response.data?.captioned_at === 'string' ? response.data.captioned_at : null,
      );
      const currentDraft =
        selectedKeyRef.current === targetKey ? latestCaptionRef.current : captionCache.get(targetKey)?.caption;
      const caption = currentDraft !== undefined && currentDraft !== draftAtStart ? currentDraft : value;
      if (selectedKeyRef.current === targetKey) {
        latestCaptionRef.current = caption;
        setCaptionText(caption);
        setSavedCaption(value);
      }
      writeCaptionCache(targetKey, { caption, saved: value, loaded: true });
    },
    [onPlainItemCaptioned, writeCaptionCache, setCaptionText, setSavedCaption],
  );
  const saveCaption = useCallback(
    async (captionOverride?: string) => {
      if (!selectedItem || !isCaptionLoaded || isSavingRef.current) return false;
      const sourceCaption = captionOverride ?? captionText;
      const value = isPlainTextCaptionItem(selectedItem) ? sourceCaption : sourceCaption.trim();
      if (captionOverride === undefined && !isDirty) return true;
      if (captionOverride !== undefined && value.trim() === savedCaption.trim()) return true;
      isSavingRef.current = true;
      setIsSaving(true);
      try {
        await saveCaptionForItem(selectedItem, selectedKey, value);
        // A successful request only covers its captured caption. Keep newer edits
        // selected so navigation/approval cannot imply that they were saved too.
        const currentValue = isPlainTextCaptionItem(selectedItem)
          ? latestCaptionRef.current
          : latestCaptionRef.current.trim();
        return selectedKeyRef.current === selectedKey && currentValue === value;
      } catch (error) {
        console.error('Caption save failed:', error);
        alert('Failed to save caption. Please try again.');
        if (captionOverride !== undefined) throw error;
        return false;
      } finally {
        isSavingRef.current = false;
        setIsSaving(false);
      }
    },
    [captionText, isCaptionLoaded, isDirty, savedCaption, saveCaptionForItem, selectedItem, selectedKey],
  );
  useEffect(() => {
    saveCaptionRef.current = saveCaption;
  }, [saveCaption]);
  const runRecaptionQueueEntry = useCallback(
    (entry: RecaptionQueueEntry) => {
      const { item, key, name, existingCaption, settings } = entry;
      const requestCaption = async () => {
        if (!settings.model.trim()) throw new Error('Select a model before recaptioning.');
        if (settings.provider === 'remote_ollama' && !settings.remoteWorkerId)
          throw new Error('Select a Remote Ollama endpoint.');
        const requestExistingCaption = existingCaption ?? (await readCaptionForItem(item));
        const response = await apiClient.post(
          '/api/datasets/recaption-single',
          {
            imgPath: item.path,
            provider: settings.provider,
            model: settings.model,
            outputFormat: settings.outputFormat,
            prompt: settings.prompt,
            systemPrompt: settings.systemPrompt,
            existingCaption: requestExistingCaption,
            datasetName,
            worker_id: workerID,
            remoteWorkerId: settings.remoteWorkerId,
            maxNewTokens: settings.maxNewTokens,
          },
          { timeout: 0 },
        );
        const caption = String(response.data?.caption || '').trim();
        if (!caption) throw new Error('Recaption returned an empty caption.');
        return caption;
      };
      return requestCaption()
        .then(async caption => {
          if (selectedKeyRef.current === key) {
            setUndoStack(previous => [
              ...previous.slice(Math.max(0, previous.length - MAX_HISTORY + 1)),
              captureHistoryEntry(latestCaptionRef.current),
            ]);
            setRedoStack([]);
            if (settings.outputFormat === 'ideogram_json') setCaptionTab('json');
          }
          await saveCaptionForItem(item, key, caption);
          setRecaptionMessage(
            name +
              ' recaptioned' +
              (recaptionQueueRef.current.length ? ', ' + recaptionQueueRef.current.length + ' queued' : '') +
              '.',
          );
        })
        .catch(error => {
          setRecaptionMessage(name + ': ' + responseErrorMessage(error, 'Recaption failed. Please try again.'));
        })
        .finally(() => {
          runningRecaptionRef.current = null;
          setRecaptionEntries(previous => previous.filter(candidate => candidate.id !== entry.id));
        });
    },
    [
      captureHistoryEntry,
      datasetName,
      readCaptionForItem,
      saveCaptionForItem,
      workerID,
    ],
  );
  useEffect(() => {
    if (!activeRecaptionEntry || runningRecaptionRef.current === activeRecaptionEntry.id) return;
    runningRecaptionRef.current = activeRecaptionEntry.id;
    void runRecaptionQueueEntry(activeRecaptionEntry);
  }, [activeRecaptionEntry, runRecaptionQueueEntry]);
  const queueSelectedRecaption = useCallback(() => {
    if (!selectedItem || !canRecaptionSelectedImage) return;
    if (selectedRecaptionIsRunning) {
      setRecaptionMessage(`${selectedName} is already being recaptioned.`);
      return;
    }
    if (selectedRecaptionIsQueued) {
      setRecaptionMessage(`${selectedName} is already queued.`);
      return;
    }
    const settings = currentRecaptionSettings();
    if (!settings.model.trim()) {
      setRecaptionMessage('Select a model before recaptioning.');
      setIsRecaptionModalOpen(true);
      return;
    }
    if (settings.provider === 'remote_ollama' && !settings.remoteWorkerId) {
      setRecaptionMessage('Select a Remote Ollama endpoint.');
      setIsRecaptionModalOpen(true);
      return;
    }
    const entry: RecaptionQueueEntry = {
      id: typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function' ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(36).slice(2)}`,
      item: selectedItem,
      key: selectedKey,
      name: selectedName,
      existingCaption: captionText,
      settings,
    };
    persistRecaptionSettingsForDataset(settings);
    setRecaptionEntries(previous => [...previous, entry]);
    const queuedTotal = recaptionQueueRef.current.length + (isRecaptioningRef.current ? 1 : 0) + 1;
    setRecaptionMessage(queuedTotal > 1 ? `${selectedName} queued (${queuedTotal} total).` : `${selectedName} queued.`);
    setIsRecaptionModalOpen(false);
  }, [
    canRecaptionSelectedImage,
    captionText,
    currentRecaptionSettings,
    persistRecaptionSettingsForDataset,
    selectedItem,
    selectedKey,
    selectedName,
    selectedRecaptionIsQueued,
    selectedRecaptionIsRunning,
  ]);
  const openRecaptionSettings = useCallback(() => {
    setRecaptionMessage('');
    setIsRecaptionModalOpen(true);
  }, []);
  const handleRecaptionClick = useCallback(() => {
    setRecaptionMessage('');
    if (hasRecaptionSettingsForDataset) {
      queueSelectedRecaption();
      return;
    }
    setIsRecaptionModalOpen(true);
  }, [hasRecaptionSettingsForDataset, queueSelectedRecaption]);
  useEffect(() => {
    return () => {
      if (discardOnUnmountRef.current) return;
      void saveCaptionRef.current();
    };
  }, []);
  const commitSelectedIndex = useCallback(
    (nextIndex: number) => {
      setSelectedIndex(clampIndex(nextIndex, items.length));
      setSelectedElementIndex(null);
      setActiveTool('select');
      setUndoStack([]);
      setRedoStack([]);
    },
    [items.length],
  );
  const selectIndex = useCallback(
    async (nextIndex: number) => {
      const targetIndex = clampIndex(nextIndex, items.length);
      if (targetIndex === selectedIndex) return true;
      const sourceKey = selectedKey;
      const saved = await saveCaption();
      if (!saved || selectedKeyRef.current !== sourceKey) return false;
      commitSelectedIndex(targetIndex);
      return true;
    },
    [commitSelectedIndex, items.length, saveCaption, selectedIndex, selectedKey],
  );
  const saveAndNext = useCallback(async () => {
    const sourceKey = selectedKey;
    const saved = await saveCaption();
    if (!saved || selectedKeyRef.current !== sourceKey) return;
    if (selectedIndex < items.length - 1) commitSelectedIndex(selectedIndex + 1);
  }, [commitSelectedIndex, items.length, saveCaption, selectedIndex, selectedKey]);
  const toggleSelectedApproval = useCallback(async () => {
    if (!selectedKey || !isCaptionLoaded) return;
    const saved = await saveCaption();
    if (!saved || selectedKeyRef.current !== selectedKey) return;
    const next = new Set(approvedKeys);
    if (next.has(selectedKey)) {
      next.delete(selectedKey);
    } else {
      next.add(selectedKey);
    }
    persistApprovedKeys(next);
  }, [approvedKeys, isCaptionLoaded, persistApprovedKeys, saveCaption, selectedKey]);
  const openAdvancedMode = useCallback(
    (mode: AdvancedWorkspaceMode) => {
      if (mode === 'json') {
        const currentCaption = latestCaptionRef.current;
        setJsonDraft(currentCaption);
        setJsonDraftBaseCaption(currentCaption);
        setJsonDraftKey(selectedKeyRef.current);
        setJsonSelectedSectionId('elements');
        setJsonSelectedPath(
          selectedElementIndex == null
            ? 'compositional_deconstruction.elements'
            : `compositional_deconstruction.elements[${selectedElementIndex}]`,
        );
      }
      setAdvancedMode(mode);
      setCaptionTab('caption');
      if (mode === 'boxes') setActiveTool('select');
      if (mode !== 'boxes') setAutoBoxesPanelOpen(false);
      setToolsMenuOpen(false);
    },
    [selectedElementIndex],
  );
  const handleWorkbenchResizeStart = useCallback(
    (event: ReactPointerEvent<HTMLButtonElement>) => {
      event.preventDefault();
      const startY = event.clientY;
      const startHeight = workbenchHeight;
      setWorkbenchCollapsed(false);
      const onPointerMove = (pointerEvent: PointerEvent) => {
        setWorkbenchHeight(Math.max(196, Math.min(430, startHeight + startY - pointerEvent.clientY)));
      };
      const onPointerUp = () => {
        window.removeEventListener('pointermove', onPointerMove);
        window.removeEventListener('pointerup', onPointerUp);
      };
      window.addEventListener('pointermove', onPointerMove);
      window.addEventListener('pointerup', onPointerUp);
    },
    [workbenchHeight],
  );
  const imageDeleteResultMessage = useCallback((result: DeleteImagesResult) => {
    const deleted = result.deleted.toLocaleString();
    const requested = result.requested.toLocaleString();
    const failed = result.failed || 0;
    const skipped = result.skipped || 0;
    if (failed > 0) {
      return `${deleted} of ${requested} deleted, ${failed.toLocaleString()} failed.`;
    }
    if (skipped > 0) {
      return `${deleted} deleted, ${skipped.toLocaleString()} already missing.`;
    }
    return `${deleted} deleted.`;
  }, []);
  const applyImageDeleteResult = useCallback(
    (result: DeleteImagesResult, requestedItems: DatasetStudioItem[]) => {
      const requestedKeys = requestedItems.map(item => itemKey(item));
      const removedKeys =
        result.removedKeys && result.removedKeys.length > 0
          ? result.removedKeys
          : result.deleted > 0 && (result.failed || 0) === 0
            ? requestedKeys
            : [];
      if (removedKeys.length === 0) return;
      const removedKeySet = new Set(removedKeys);

      removedKeySet.forEach(key => {
        captionCache.delete(key);
      });
      const remainingItems = items.filter(item => !removedKeySet.has(itemKey(item)));
      const currentSelectedKey = selectedKeyRef.current;
      const currentWasDeleted = removedKeySet.has(currentSelectedKey);
      const nextSelectedIndex = currentWasDeleted
        ? clampIndex(Math.min(selectedIndex, remainingItems.length - 1), remainingItems.length)
        : Math.max(
            0,
            remainingItems.findIndex(item => itemKey(item) === currentSelectedKey),
          );
      if (remainingItems.length === 0 || currentWasDeleted) {
        latestCaptionRef.current = '';
        setCaptionText('');
        setSavedCaption('');
        setSelectedElementIndex(null);
        setUndoStack([]);
        setRedoStack([]);
      }
      if (nextSelectedIndex >= 0) setSelectedIndex(nextSelectedIndex);
    },
    [items, selectedIndex, setCaptionText, setSavedCaption],
  );
  const handleDeleteImages = useCallback(
    async (targetItems: DatasetStudioItem[], label = 'selected image(s)'): Promise<DeleteImagesResult> => {
      if (!onDeleteImages || isDeletingImages) {
        return { requested: targetItems.length, deleted: 0, failed: targetItems.length };
      }
      const uniqueItems = Array.from(new Map(targetItems.map(item => [itemKey(item), item] as const)).values());
      if (uniqueItems.length === 0) return { requested: 0, deleted: 0 };
      const includesTextFiles = uniqueItems.some(isPlainTextCaptionItem);
      const suffix = includesTextFiles
        ? 'Text files will be deleted directly.'
        : 'Associated captions will be removed too.';
      const confirmed = window.confirm(`Delete ${uniqueItems.length.toLocaleString()} ${label}? ${suffix}`);
      if (!confirmed) return { requested: uniqueItems.length, deleted: 0 };
      setIsDeletingImages(true);
      setDeleteMessage('');
      try {
        if (!(await saveCaption())) {
          const message = 'Save the current caption before deleting images.';
          setDeleteMessage(message);
          return { requested: uniqueItems.length, deleted: 0, failed: uniqueItems.length, message };
        }
        const result = await onDeleteImages(uniqueItems);
        applyImageDeleteResult(result, uniqueItems);
        const message = result.message || imageDeleteResultMessage(result);
        setDeleteMessage(message);
        return result;
      } catch (error) {
        const message = responseErrorMessage(error, 'Failed to delete image(s).');
        setDeleteMessage(message);
        alert(message);
        throw error;
      } finally {
        setIsDeletingImages(false);
      }
    },
    [applyImageDeleteResult, imageDeleteResultMessage, isDeletingImages, onDeleteImages, saveCaption],
  );
  const handleDeleteCurrentImage = useCallback(() => {
    if (!selectedItem) return;
    void handleDeleteImages(
      [selectedItem],
      isPlainTextCaptionItem(selectedItem) ? 'current text file' : 'current image',
    );
  }, [handleDeleteImages, selectedItem]);
  const applyBulkCaptionResult = useCallback(
    (result: BulkCaptionActionResult) => {
      if (result.updatedCaptions) {
        Object.entries(result.updatedCaptions).forEach(([key, caption]) => {
          captionCache.set(key, { caption, saved: caption, loaded: true });

          if (selectedKeyRef.current === key) {
            latestCaptionRef.current = caption;
            setCaptionText(caption);
            setSavedCaption(caption);
            setIsCaptionLoaded(true);
            setUndoStack([]);
            setRedoStack([]);
          }
        });
      }
      if (result.removedKeys) {
        result.removedKeys.forEach(key => {
          captionCache.delete(key);
          if (selectedKeyRef.current === key) {
            latestCaptionRef.current = '';
            setCaptionText('');
            setSavedCaption('');
            setSelectedElementIndex(null);
            setUndoStack([]);
            setRedoStack([]);
          }
        });
      }
    },
    [setCaptionText, setSavedCaption, setIsCaptionLoaded],
  );
  const handleBulkCaptionAction = useCallback(
    async (request: BulkCaptionActionRequest): Promise<BulkCaptionActionResult> => {
      if (request.matches.length === 0) {
        return { action: request.action, found: 0, affected: 0 };
      }
      if (!(await saveCaption())) throw new Error('Save the current caption before running bulk actions.');
      const plainImgPaths = request.matches.map(match => match.item.path);
      const response = await apiClient.post('/api/datasets/caption-bulk', {
        datasetName,
        worker_id: workerID,
        action: request.action,
        query: request.query,
        matchMode: request.matchMode,
        destinationName: request.destinationName,
        imgPaths: plainImgPaths,
      });
      const data = response.data || {};
      const result: BulkCaptionActionResult = {
        action: request.action,
        found: Number(data.found || 0),
        affected: Number(data.affected || 0),
        deleted: data.deleted,
        moved: data.moved,
        updated: data.updated,
        removedWords: data.removedWords,
        destinationName: data.destinationName,
        updatedCaptions: data.updatedCaptions,
        removedKeys: Array.isArray(data.removedPaths) ? data.removedPaths : undefined,
      };
      applyBulkCaptionResult(result);
      if (request.action === 'delete' || request.action === 'move') {
        onRefresh?.();
      }
      return result;
    },
    [applyBulkCaptionResult, datasetName, onRefresh, saveCaption, workerID],
  );
  const mutateCaption = useCallback(
    (mutator: (data: Record<string, any>) => void, nextSelectedElementIndex?: number | null) => {
      const parsed = parseIdeogramCaption(captionText, selectedImageSize ?? undefined);
      if (parsed.kind !== 'ideogram') return;
      const data = cloneIdeogramData(parsed.data);
      mutator(data);
      const next = serializeIdeogramCaption(data);
      if (next === captionText) return;
      setUndoStack(previous => [
        ...previous.slice(Math.max(0, previous.length - MAX_HISTORY + 1)),
        captureHistoryEntry(captionText),
      ]);
      setRedoStack([]);
      latestCaptionRef.current = next;
      setCaptionText(next);
      if (nextSelectedElementIndex !== undefined) setSelectedElementIndex(nextSelectedElementIndex);
    },
    [captionText, captureHistoryEntry, selectedImageSize, setCaptionText],
  );
  const mutateLatestCaption = useCallback(
    (mutator: (data: Record<string, any>) => void, nextSelectedElementIndex?: number | null) => {
      const currentCaption = latestCaptionRef.current;
      const parsed = parseIdeogramCaption(currentCaption, selectedImageSize ?? undefined);
      if (parsed.kind !== 'ideogram') return false;
      const data = cloneIdeogramData(parsed.data);
      mutator(data);
      const next = serializeIdeogramCaption(data);
      if (next === currentCaption) return false;
      setUndoStack(previous => [
        ...previous.slice(Math.max(0, previous.length - MAX_HISTORY + 1)),
        captureHistoryEntry(currentCaption),
      ]);
      setRedoStack([]);
      latestCaptionRef.current = next;
      setCaptionText(next);
      if (nextSelectedElementIndex !== undefined) setSelectedElementIndex(nextSelectedElementIndex);
      return true;
    },
    [captureHistoryEntry, selectedImageSize, setCaptionText],
  );
  const setLayerCaptionMessageForKey = useCallback((requestLayerKey: string, message: string) => {
    setLayerCaptionMessages(previous => {
      if (!requestLayerKey) return previous;
      if (!message) {
        if (!Object.prototype.hasOwnProperty.call(previous, requestLayerKey)) return previous;
        const next = { ...previous };
        delete next[requestLayerKey];
        return next;
      }
      return { ...previous, [requestLayerKey]: message };
    });
  }, []);
  const setLayerCaptioningForKey = useCallback((requestLayerKey: string, isPending: boolean) => {
    setCaptioningLayerKeys(previous => {
      if (!requestLayerKey) return previous;
      const next = new Set(previous);
      if (isPending) {
        next.add(requestLayerKey);
      } else {
        next.delete(requestLayerKey);
      }
      return next;
    });
  }, []);
  const replaceCaptionWithHistory = useCallback(
    (nextCaption: string) => {
      if (nextCaption !== captionText) {
        setUndoStack(previous => [
          ...previous.slice(Math.max(0, previous.length - MAX_HISTORY + 1)),
          captureHistoryEntry(captionText),
        ]);
        setRedoStack([]);
        latestCaptionRef.current = nextCaption;
        setCaptionText(nextCaption);
      }
      setJsonDraft(nextCaption);
      setJsonDraftBaseCaption(nextCaption);
      setJsonDraftKey(selectedKey);
      return nextCaption;
    },
    [captionText, captureHistoryEntry, selectedKey, setCaptionText],
  );
  const handleCreateBlankIdeogram = useCallback(() => {
    if (!isCaptionLoaded || isPlainTextItem || selectedKind !== 'image') return;
    const blank = serializeIdeogramCaption(createBlankIdeogramCaption(captionText.trim()));
    replaceCaptionWithHistory(blank);
    setSelectedElementIndex(null);
    setAutoBoxMessage('Created blank Ideogram 4 JSON scaffold.');
  }, [captionText, isCaptionLoaded, isPlainTextItem, replaceCaptionWithHistory, selectedKind, setAutoBoxMessage]);
  const handleUpdateStyleDescription = useCallback(
    (patch: { medium?: string; aesthetics?: string; lighting?: string; photo?: string; art_style?: string }) => {
      mutateCaption(data => updateIdeogramStyleDescription(data, patch));
    },
    [mutateCaption],
  );
  const handleUpdateBackground = useCallback(
    (nextBackground: string) => {
      mutateCaption(data => updateIdeogramBackground(data, nextBackground));
    },
    [mutateCaption],
  );
  const handleNormalizeCurrentCaptionSchema = useCallback(() => {
    const normalized = normalizeCaptionJsonDraft(captionText, selectedImageSize ?? undefined);
    if (!normalized.ok) return;
    replaceCaptionWithHistory(normalized.value);
  }, [captionText, replaceCaptionWithHistory, selectedImageSize]);
  const handleGenerateAutoBoxes = useCallback(
    async (modeOverride?: StudioAutoBoxMode) => {
      const effectiveMode: StudioAutoBoxMode = modeOverride ?? autoBoxMode;
      if (!selectedItem || isGeneratingBoxes || isBatchCaptioningLayers) return;
      if (effectiveMode === 'bootstrap_ideogram') {
        if (!canBootstrapIdeogram) return;
      } else if (autoBoxDisabledReason) {
        return;
      }
      const requestCaption = captionText;
      const requestKey = selectedKey;
      const imageWidth = selectedImageSize?.width || null;
      const imageHeight = selectedImageSize?.height || null;
      const lockedSnapshot = [...lockedLayerIndexes];
      setIsGeneratingBoxes(true);
      setAutoBoxMessage('');
      try {
        const response = await apiClient.post(
          '/api/datasets/auto-boxes',
          {
            imgPath: selectedItem.path,
            caption: requestCaption,
            provider: autoBoxProvider,
            model: autoBoxModel,
            mode: effectiveMode,
            lockedElementIndexes: lockedSnapshot,
            remoteWorkerId: remoteOllamaWorkerId,
            refine: autoBoxRefine,
            imageWidth,
            imageHeight,
          },
          { timeout: 0 },
        );
        if (selectedKeyRef.current !== requestKey || latestCaptionRef.current !== requestCaption) {
          setAutoBoxMessage('Caption changed while Auto Boxes was running. Rerun Auto Boxes to apply fresh boxes.');
          return;
        }
        const bootstrapped =
          typeof response.data?.bootstrappedCaption === 'string' ? response.data.bootstrappedCaption.trim() : '';
        if (bootstrapped) {
          const parsedBootstrapped = parseIdeogramCaption(bootstrapped, selectedImageSize ?? undefined);
          if (parsedBootstrapped.kind !== 'ideogram') {
            throw new Error(`${autoBoxProviderLabel} did not return valid Ideogram JSON.`);
          }
          const data = cloneIdeogramData(parsedBootstrapped.data);
          const bootElementCount = parsedBootstrapped.elements.length;
          const bootPatches =
            bootElementCount > 0
              ? normalizeGeneratedBoxPatches({ boxes: response.data?.boxes }, bootElementCount, 2)
              : [];
          const bootGenerated = normalizeGeneratedElementBoxes(
            { generatedElements: response.data?.generatedElements },
            2,
            20,
          );
          if (bootPatches.length > 0) {
            applyGeneratedBoxPatches(data, bootPatches as GeneratedBoxPatch[]);
          }
          if (bootGenerated.length > 0) {
            appendGeneratedIdeogramElements(data, bootGenerated as GeneratedElementBox[]);
          }
          const currentPalette = normalizeIdeogramColorPalette(data?.style_description?.color_palette, 16);
          if (currentPalette.length === 0 && paletteImageElement) {
            try {
              const extraction = extractPaletteFromImage(paletteImageElement, 8);
              const extractedColors = extraction.swatches.map(swatch => swatch.color);
              if (extractedColors.length > 0) {
                updateIdeogramImagePalette(data, extractedColors);
              }
            } catch {
              // Non-fatal fallback
            }
          }
          const serialized = serializeIdeogramCaption(data, selectedImageSize ?? undefined);
          replaceCaptionWithHistory(serialized);
          const reparsed = parseIdeogramCaption(serialized, selectedImageSize ?? undefined);
          const totalElements = reparsed.kind === 'ideogram' ? reparsed.elements.length : 0;
          setSelectedElementIndex(totalElements > 0 ? 0 : null);
          setHiddenLayerIndexes(new Set());
          setLockedLayerIndexes(new Set());
          setAutoBoxMessage(
            `Bootstrapped Ideogram 4 JSON with ${totalElements} region${totalElements === 1 ? '' : 's'}.`,
          );
          return;
        }

        const elementCount = captionParse.kind === 'ideogram' ? captionParse.elements.length : 0;
        const lockedSet = new Set(lockedSnapshot);
        const patches =
          elementCount > 0
            ? normalizeGeneratedBoxPatches({ boxes: response.data?.boxes }, elementCount, 2).filter(
                patch => !lockedSet.has(patch.elementIndex),
              )
            : [];
        const generatedElements =
          elementCount === 0 || effectiveMode === 'discover_additional'
            ? normalizeGeneratedElementBoxes({ generatedElements: response.data?.generatedElements }, 2, 20)
            : [];
        if (patches.length === 0 && generatedElements.length === 0) {
          throw new Error(
            effectiveMode === 'discover_additional'
              ? `${autoBoxProviderLabel} did not find any additional unboxed regions.`
              : `${autoBoxProviderLabel} did not return any usable boxes.`,
          );
        }
        let appliedCount = 0;
        const nextSelection =
          generatedElements.length > 0 ? elementCount : (selectedElementIndex ?? patches[0]?.elementIndex ?? null);
        mutateCaption(data => {
          if (patches.length > 0) {
            appliedCount += applyGeneratedBoxPatches(data, patches as GeneratedBoxPatch[]);
          }
          if (generatedElements.length > 0) {
            const result = appendGeneratedIdeogramElements(data, generatedElements as GeneratedElementBox[]);
            appliedCount += result.count;
          }
        }, nextSelection);
        const count = appliedCount || patches.length || generatedElements.length;
        setAutoBoxMessage(
          effectiveMode === 'discover_additional'
            ? `Discovered ${count} additional region${count === 1 ? '' : 's'}.`
            : `${count} box${count === 1 ? '' : 'es'} ${response.data?.refined ? 'refined' : 'generated'}.`,
        );
      } catch (error) {
        console.error('Auto Boxes failed:', error);
        setAutoBoxMessage(responseErrorMessage(error, 'Auto Boxes failed. Please try again.'));
      } finally {
        setIsGeneratingBoxes(false);
      }
    },
    [
      autoBoxDisabledReason,
      autoBoxMode,
      autoBoxModel,
      autoBoxProvider,
      autoBoxProviderLabel,
      autoBoxRefine,
      canBootstrapIdeogram,
      captionParse,
      captionText,
      isBatchCaptioningLayers,
      isGeneratingBoxes,
      lockedLayerIndexes,
      mutateCaption,
      paletteImageElement,
      remoteOllamaWorkerId,
      replaceCaptionWithHistory,
      selectedElementIndex,
      selectedImageSize,
      selectedItem,
      selectedKey,
      setAutoBoxMessage,
      setHiddenLayerIndexes,
      setLockedLayerIndexes,
    ],
  );
  const captionSingleLayerByIndex = useCallback(
    async (targetElementIndex: number, signal?: AbortSignal): Promise<boolean> => {
      if (!selectedItem || lockedLayerIndexes.has(targetElementIndex)) return false;
      const requestCaption = latestCaptionRef.current;
      const requestKey = selectedKeyRef.current;
      const parsedSnapshot = parseIdeogramCaption(requestCaption, selectedImageSize ?? undefined);
      if (parsedSnapshot.kind !== 'ideogram') return false;
      const requestElement = parsedSnapshot.elements[targetElementIndex] ?? null;
      if (!requestElement) return false;
      const requestBox = parsedSnapshot.boxes.find(box => box.elementIndex === targetElementIndex) ?? null;
      if (!requestBox && !layerCaptionTargetText(requestElement)) return false;

      const requestLayerKey = layerCaptionRequestKey(requestKey, targetElementIndex);
      const requestHadBox = Boolean(requestBox);
      const imageWidth = selectedImageSize?.width || null;
      const imageHeight = selectedImageSize?.height || null;
      setLayerCaptioningForKey(requestLayerKey, true);
      setLayerCaptionMessageForKey(requestLayerKey, '');
      try {
        const response = await apiClient.post(
          '/api/datasets/layer-caption',
          {
            imgPath: selectedItem.path,
            caption: requestCaption,
            elementIndex: targetElementIndex,
            provider: autoBoxProvider,
            model: autoBoxModel,
            remoteWorkerId: remoteOllamaWorkerId,
            imageWidth,
            imageHeight,
          },
          { timeout: 0, signal },
        );
        if (signal?.aborted || selectedKeyRef.current !== requestKey) {
          return false;
        }
        const latestParsed = parseIdeogramCaption(latestCaptionRef.current, selectedImageSize ?? undefined);
        const currentElement =
          latestParsed.kind === 'ideogram' ? (latestParsed.elements[targetElementIndex] ?? null) : null;
        if (!pendingCaptionLayerStillMatches(currentElement, requestElement)) {
          setLayerCaptionMessageForKey(requestLayerKey, 'Layer changed while Caption Layer was running. Rerun it.');
          return false;
        }
        const desc = typeof response.data?.desc === 'string' ? response.data.desc.trim() : '';
        const text = typeof response.data?.text === 'string' ? response.data.text.trim() : '';
        const colorPalette = Array.isArray(response.data?.color_palette)
          ? response.data.color_palette.flatMap((color: unknown) => {
              const normalized = normalizeHexColor(color);
              return normalized ? [normalized] : [];
            })
          : [];
        const currentHasBox = Boolean(arrayToBox(currentElement?.bbox));
        const generatedBox = currentHasBox ? null : arrayToBox(response.data?.bbox);
        if (!desc) throw new Error(`${autoBoxProviderLabel} did not return a usable layer caption.`);
        if (!currentHasBox && !generatedBox) {
          throw new Error(`${autoBoxProviderLabel} did not return a usable layer box.`);
        }
        const currentTextTrimmed = String(currentElement?.text || '').trim();
        const isPlaceholderText =
          !currentTextTrimmed ||
          currentTextTrimmed.toUpperCase() === 'NEW TEXT' ||
          currentTextTrimmed.toUpperCase() === 'TEXT';
        const updated = mutateLatestCaption(data => {
          updateIdeogramElementField(data, targetElementIndex, 'desc', desc);
          if (requestElement?.type === 'text' && text && (overwriteLayerText || isPlaceholderText)) {
            updateIdeogramElementField(data, targetElementIndex, 'text', text);
          }
          if (!currentHasBox && generatedBox) {
            updateIdeogramElementBox(data, targetElementIndex, generatedBox);
          }
          if (colorPalette.length > 0) {
            updateIdeogramElementPalette(data, targetElementIndex, colorPalette);
          }
        });
        setLayerCaptionMessageForKey(
          requestLayerKey,
          updated ? (requestHadBox || currentHasBox ? 'Layer caption updated.' : 'Layer caption and box updated.') : '',
        );
        return updated;
      } catch (error) {
        if (signal?.aborted) return false;
        console.error('Caption Layer failed:', error);
        setLayerCaptionMessageForKey(
          requestLayerKey,
          responseErrorMessage(error, 'Caption Layer failed. Please try again.'),
        );
        return false;
      } finally {
        setLayerCaptioningForKey(requestLayerKey, false);
      }
    },
    [
      autoBoxModel,
      autoBoxProvider,
      autoBoxProviderLabel,
      lockedLayerIndexes,
      mutateLatestCaption,
      overwriteLayerText,
      remoteOllamaWorkerId,
      selectedImageSize,
      selectedItem,
      setLayerCaptioningForKey,
      setLayerCaptionMessageForKey,
    ],
  );
  const handleCaptionSelectedLayer = useCallback(async () => {
    if (
      !selectedItem ||
      layerCaptionDisabledReason ||
      selectedLayerIsCaptioning ||
      selectedElementIndex == null ||
      !selectedElement ||
      lockedLayerIndexes.has(selectedElementIndex)
    ) {
      return;
    }
    await captionSingleLayerByIndex(selectedElementIndex);
  }, [
    captionSingleLayerByIndex,
    layerCaptionDisabledReason,
    lockedLayerIndexes,
    selectedElement,
    selectedElementIndex,
    selectedItem,
    selectedLayerIsCaptioning,
  ]);
  const handleCancelBatchCaptionLayers = useCallback(() => {
    batchLayerCaptionAbortRef.current?.abort();
  }, []);
  const handleBatchCaptionLayers = useCallback(
    async (onlyEmpty: boolean) => {
      if (
        !selectedItem ||
        !isIdeogram ||
        selectedKind !== 'image' ||
        isGeneratingBoxes ||
        isBatchCaptioningLayers ||
        isAutoCaptioning
      ) {
        return;
      }
      const parsedSnapshot = parseIdeogramCaption(latestCaptionRef.current, selectedImageSize ?? undefined);
      if (parsedSnapshot.kind !== 'ideogram') return;
      const boxedSet = new Set(parsedSnapshot.boxes.map(box => box.elementIndex));
      const candidateIndexes = parsedSnapshot.elements.flatMap((el, idx) => {
        if (lockedLayerIndexes.has(idx)) return [];
        const hasTarget = boxedSet.has(idx) || Boolean(layerCaptionTargetText(el));
        if (!hasTarget) return [];
        if (onlyEmpty) {
          const desc = typeof el?.desc === 'string' ? el.desc.trim() : '';
          const isPlaceholder =
            !desc ||
            desc.toLowerCase() === 'visible object' ||
            desc.toLowerCase() === 'visible text' ||
            desc.toLowerCase() === 'visible text layer' ||
            desc.toLowerCase() === 'new object' ||
            desc.toLowerCase() === 'new text';
          if (!isPlaceholder) return [];
        }
        return [idx];
      });
      if (candidateIndexes.length === 0) {
        if (selectedElementIndex != null) {
          setLayerCaptionMessageForKey(
            layerCaptionRequestKey(selectedKey, selectedElementIndex),
            onlyEmpty ? 'All unlocked layers already have descriptions.' : 'No unlocked captionable layers found.',
          );
        }
        return;
      }
      batchLayerCaptionAbortRef.current?.abort();
      const abortController = new AbortController();
      batchLayerCaptionAbortRef.current = abortController;
      const startKey = selectedKeyRef.current;
      setIsBatchCaptioningLayers(true);
      setBatchLayerCaptionProgress({ completed: 0, total: candidateIndexes.length });
      try {
        let completed = 0;
        for (const idx of candidateIndexes) {
          if (abortController.signal.aborted || selectedKeyRef.current !== startKey) break;
          await captionSingleLayerByIndex(idx, abortController.signal);
          completed += 1;
          setBatchLayerCaptionProgress({ completed, total: candidateIndexes.length });
        }
      } finally {
        if (batchLayerCaptionAbortRef.current === abortController) {
          batchLayerCaptionAbortRef.current = null;
        }
        setIsBatchCaptioningLayers(false);
        setBatchLayerCaptionProgress(null);
      }
    },
    [
      captionSingleLayerByIndex,
      isAutoCaptioning,
      isBatchCaptioningLayers,
      isGeneratingBoxes,
      isIdeogram,
      lockedLayerIndexes,
      selectedElementIndex,
      selectedImageSize,
      selectedItem,
      selectedKey,
      selectedKind,
      setLayerCaptionMessageForKey,
    ],
  );
  const undo = useCallback(() => {
    setUndoStack(previous => {
      const nextEntry = previous[previous.length - 1];
      if (!nextEntry) return previous;
      setRedoStack(redo => [captureHistoryEntry(captionText), ...redo].slice(0, MAX_HISTORY));
      restoreHistoryEntry(nextEntry);
      return previous.slice(0, -1);
    });
  }, [captionText, captureHistoryEntry, restoreHistoryEntry]);
  const redo = useCallback(() => {
    setRedoStack(previous => {
      const nextEntry = previous[0];
      if (!nextEntry) return previous;
      setUndoStack(undoStackValue => [
        ...undoStackValue.slice(Math.max(0, undoStackValue.length - MAX_HISTORY + 1)),
        captureHistoryEntry(captionText),
      ]);
      restoreHistoryEntry(nextEntry);
      return previous.slice(1);
    });
  }, [captionText, captureHistoryEntry, restoreHistoryEntry]);
  const applyJsonDraft = useCallback(() => {
    if (jsonDraftKey !== selectedKey) return null;
    const formatted = formatCaptionJsonDraft(jsonDraft);
    if (!formatted.ok) return null;
    return replaceCaptionWithHistory(formatted.value);
  }, [jsonDraft, jsonDraftKey, replaceCaptionWithHistory, selectedKey]);
  const saveJsonDraft = useCallback(async () => {
    const nextCaption = applyJsonDraft();
    if (nextCaption == null) return false;
    return saveCaption(nextCaption);
  }, [applyJsonDraft, saveCaption]);
  const saveJsonAndNext = useCallback(async () => {
    const sourceKey = selectedKey;
    const saved = await saveJsonDraft();
    if (!saved || selectedKeyRef.current !== sourceKey) return;
    if (selectedIndex < items.length - 1) commitSelectedIndex(selectedIndex + 1);
  }, [commitSelectedIndex, items.length, saveJsonDraft, selectedIndex, selectedKey]);
  const updateToolsMenuPosition = useCallback(() => {
    const button = toolsButtonRef.current;
    if (!button) return;
    const rect = button.getBoundingClientRect();
    const menuWidth = toolsMenuRef.current?.offsetWidth || 190;
    const menuHeight = toolsMenuRef.current?.offsetHeight || 176;
    const viewportPadding = 8;
    const gap = 8;
    const left = Math.max(viewportPadding, Math.min(rect.left, window.innerWidth - menuWidth - viewportPadding));
    const top =
      rect.top >= menuHeight + gap + viewportPadding
        ? rect.top - menuHeight - gap
        : Math.min(window.innerHeight - menuHeight - viewportPadding, rect.bottom + gap);
    setToolsMenuPosition({ left, top: Math.max(viewportPadding, top) });
  }, []);
  useEffect(() => {
    if (!toolsMenuOpen) return;
    updateToolsMenuPosition();
    const animationFrame = window.requestAnimationFrame(updateToolsMenuPosition);
    const handlePointerDown = (event: PointerEvent) => {
      const target = event.target;
      if (!(target instanceof Node)) return;
      if (toolsButtonRef.current?.contains(target) || toolsMenuRef.current?.contains(target)) return;
      setToolsMenuOpen(false);
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      setToolsMenuOpen(false);
      toolsButtonRef.current?.focus();
    };
    window.addEventListener('resize', updateToolsMenuPosition);
    window.addEventListener('scroll', updateToolsMenuPosition, true);
    document.addEventListener('pointerdown', handlePointerDown);
    window.addEventListener('keydown', handleKeyDown);
    return () => {
      window.cancelAnimationFrame(animationFrame);
      window.removeEventListener('resize', updateToolsMenuPosition);
      window.removeEventListener('scroll', updateToolsMenuPosition, true);
      document.removeEventListener('pointerdown', handlePointerDown);
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [toolsMenuOpen, updateToolsMenuPosition]);
  const selectJsonIndex = useCallback(
    async (nextIndex: number) => {
      const targetIndex = clampIndex(nextIndex, items.length);
      if (targetIndex === selectedIndex) return true;
      const sourceKey = selectedKey;
      const saved = await saveJsonDraft();
      if (!saved || selectedKeyRef.current !== sourceKey) return false;
      commitSelectedIndex(targetIndex);
      return true;
    },
    [commitSelectedIndex, items.length, saveJsonDraft, selectedIndex, selectedKey],
  );
  const toggleJsonApproval = useCallback(async () => {
    if (!selectedKey || !isCaptionLoaded) return;
    const saved = await saveJsonDraft();
    if (!saved || selectedKeyRef.current !== selectedKey) return;
    const next = new Set(approvedKeys);
    if (next.has(selectedKey)) next.delete(selectedKey);
    else next.add(selectedKey);
    persistApprovedKeys(next);
  }, [approvedKeys, isCaptionLoaded, persistApprovedKeys, saveJsonDraft, selectedKey]);
  const formatJsonDraft = useCallback(() => {
    const formatted = formatCaptionJsonDraft(jsonDraft);
    if (!formatted.ok) return;
    setJsonDraft(formatted.value);
  }, [jsonDraft]);
  const normalizeJsonDraft = useCallback(() => {
    const normalized = normalizeCaptionJsonDraft(jsonDraft, selectedImageSize ?? undefined);
    if (!normalized.ok) return;
    setJsonDraft(normalized.value);
  }, [jsonDraft, selectedImageSize]);
  const switchAdvancedMode = useCallback(
    (mode: AdvancedWorkspaceMode) => {
      if (advancedMode === 'json' && jsonDraftDirty && applyJsonDraft() == null) return;
      openAdvancedMode(mode);
    },
    [advancedMode, applyJsonDraft, jsonDraftDirty, openAdvancedMode],
  );
  const closeAdvancedMode = useCallback(() => {
    if (advancedMode === 'json' && jsonDraftDirty && applyJsonDraft() == null) return;
    setAdvancedMode(null);
    setToolsMenuOpen(false);
  }, [advancedMode, applyJsonDraft, jsonDraftDirty]);
  useEffect(() => {
    saveCaptionRef.current = advancedMode === 'json' ? saveJsonDraft : saveCaption;
  }, [advancedMode, saveCaption, saveJsonDraft]);
  const handleAddLayer = useCallback(
    (type: IdeogramElementType = 'obj') => {
      if (layerStructureDisabledReason) return false;
      const parsed = parseIdeogramCaption(latestCaptionRef.current, selectedImageSize ?? undefined);
      if (parsed.kind !== 'ideogram') return false;
      let createdIndex: number | null = null;
      const changed = mutateLatestCaption(data => {
        createdIndex = addIdeogramLayer(data, type);
      });
      if (!changed || createdIndex == null) return false;
      setAutoSelectKey(selectedKey);
      setSelectedElementIndex(createdIndex);
      setActiveTool('select');
      setOverlapElementStack([]);
      setActivePaletteSamplerIndex(null);
      return true;
    },
    [
      layerStructureDisabledReason,
      mutateLatestCaption,
      selectedImageSize,
      selectedKey,
      setOverlapElementStack,
      setActivePaletteSamplerIndex,
    ],
  );
  const handleReorderLayer = useCallback(
    (fromIndex: number, toIndex: number) => {
      if (layerStructureDisabledReason) return false;
      const parsed = parseIdeogramCaption(latestCaptionRef.current, selectedImageSize ?? undefined);
      if (parsed.kind !== 'ideogram') return false;
      const elementCount = parsed.elements.length;
      if (
        fromIndex < 0 ||
        toIndex < 0 ||
        fromIndex >= elementCount ||
        toIndex >= elementCount ||
        fromIndex === toIndex
      ) {
        return false;
      }
      const nextSelectedIndex =
        selectedElementIndex == null ? null : remapLayerIndexForMove(selectedElementIndex, fromIndex, toIndex);
      const changed = mutateLatestCaption(data => {
        moveIdeogramElement(data, fromIndex, toIndex);
      }, nextSelectedIndex);
      if (!changed) return false;
      setAutoSelectKey(selectedKey);
      setHiddenLayerIndexes(previous => remapLayerIndexSetForMove(previous, fromIndex, toIndex));
      setLockedLayerIndexes(previous => remapLayerIndexSetForMove(previous, fromIndex, toIndex));
      setOverlapElementStack(previous => remapLayerIndexArrayForMove(previous, fromIndex, toIndex));
      setLayerCaptionMessages(previous =>
        Object.fromEntries(
          Object.entries(previous).filter(([requestKey]) => !isLayerCaptionRequestForItem(requestKey, selectedKey)),
        ),
      );
      setActivePaletteSamplerIndex(null);
      return true;
    },
    [
      layerStructureDisabledReason,
      mutateLatestCaption,
      selectedElementIndex,
      selectedImageSize,
      selectedKey,
      setHiddenLayerIndexes,
      setLockedLayerIndexes,
      setOverlapElementStack,
      setActivePaletteSamplerIndex,
    ],
  );
  const handleCreateBox = useCallback(
    (type: IdeogramElementType, box: NormalizedBox) => {
      if (layerStructureDisabledReason) return;
      const parsed = parseIdeogramCaption(latestCaptionRef.current, selectedImageSize ?? undefined);
      if (parsed.kind !== 'ideogram') return;
      const selected = selectedElementIndex == null ? null : (parsed.elements[selectedElementIndex] ?? null);
      const selectedType: IdeogramElementType = selected?.type === 'text' ? 'text' : 'obj';
      const selectedHasBox = parsed.boxes.some(candidate => candidate.elementIndex === selectedElementIndex);
      if (selected && selectedElementIndex != null && selectedType === type && !selectedHasBox) {
        mutateLatestCaption(data => updateIdeogramElementBox(data, selectedElementIndex, box), selectedElementIndex);
        setActiveTool('select');
        return;
      }
      let createdIndex: number | null = null;
      const changed = mutateLatestCaption(data => {
        createdIndex = addIdeogramElement(data, type, box);
      });
      if (changed && createdIndex != null) {
        setAutoSelectKey(selectedKey);
        setSelectedElementIndex(createdIndex);
        setActiveTool('select');
      }
    },
    [layerStructureDisabledReason, mutateLatestCaption, selectedElementIndex, selectedImageSize, selectedKey],
  );
  const handleChangeBox = useCallback(
    (elementIndex: number, box: NormalizedBox) => {
      mutateCaption(data => updateIdeogramElementBox(data, elementIndex, box));
    },
    [mutateCaption],
  );
  const handleToggleLayerHidden = useCallback(
    (elementIndex: number) => {
      setHiddenLayerIndexes(previous => {
        const next = new Set(previous);
        if (next.has(elementIndex)) {
          next.delete(elementIndex);
        } else {
          next.add(elementIndex);
        }
        return next;
      });
    },
    [setHiddenLayerIndexes],
  );
  const handleToggleLayerLocked = useCallback(
    (elementIndex: number) => {
      setLockedLayerIndexes(previous => {
        const next = new Set(previous);
        if (next.has(elementIndex)) {
          next.delete(elementIndex);
        } else {
          next.add(elementIndex);
        }
        return next;
      });
    },
    [setLockedLayerIndexes],
  );
  const cycleOverlapSelection = useCallback(
    (direction: 1 | -1) => {
      if (overlapElementStack.length === 0) return;
      setSelectedElementIndex(current => {
        const currentIndex = current == null ? -1 : overlapElementStack.indexOf(current);
        const nextIndex =
          currentIndex < 0
            ? direction > 0
              ? 0
              : overlapElementStack.length - 1
            : (currentIndex + direction + overlapElementStack.length) % overlapElementStack.length;
        return overlapElementStack[nextIndex] ?? current;
      });
    },
    [overlapElementStack],
  );
  const handleDuplicateElement = useCallback(
    (elementIndex: number) => {
      if (layerStructureDisabledReason) return;
      const parsed = parseIdeogramCaption(latestCaptionRef.current, selectedImageSize ?? undefined);
      const elementCount = parsed.kind === 'ideogram' ? parsed.elements.length : 0;
      if (elementIndex < 0 || elementIndex >= elementCount) return;
      const duplicateIndex = elementIndex + 1;
      mutateLatestCaption(data => {
        duplicateIdeogramElement(data, elementIndex);
      }, duplicateIndex);
      setHiddenLayerIndexes(previous => reindexLayerIndexSetAfterInsert(previous, duplicateIndex));
      setLockedLayerIndexes(previous => reindexLayerIndexSetAfterInsert(previous, duplicateIndex));
      setOverlapElementStack([]);
    },
    [
      layerStructureDisabledReason,
      mutateLatestCaption,
      selectedImageSize,
      setHiddenLayerIndexes,
      setLockedLayerIndexes,
      setOverlapElementStack,
    ],
  );
  const handleDeleteElement = useCallback(
    (elementIndex: number) => {
      if (layerStructureDisabledReason) return;
      const parsed = parseIdeogramCaption(latestCaptionRef.current, selectedImageSize ?? undefined);
      const elementCount = parsed.kind === 'ideogram' ? parsed.elements.length : 0;
      if (elementIndex < 0 || elementIndex >= elementCount) return;
      const nextSelection =
        selectedElementIndex == null
          ? null
          : selectedElementIndex === elementIndex
            ? elementCount > 1
              ? Math.min(elementIndex, elementCount - 2)
              : null
            : selectedElementIndex > elementIndex
              ? selectedElementIndex - 1
              : selectedElementIndex;
      mutateLatestCaption(data => deleteIdeogramElement(data, elementIndex), nextSelection);
      setHiddenLayerIndexes(previous => reindexLayerIndexSetAfterDelete(previous, elementIndex));
      setLockedLayerIndexes(previous => reindexLayerIndexSetAfterDelete(previous, elementIndex));
      setOverlapElementStack(previous =>
        previous.flatMap(index => (index === elementIndex ? [] : [index > elementIndex ? index - 1 : index])),
      );
    },
    [
      layerStructureDisabledReason,
      mutateLatestCaption,
      selectedElementIndex,
      selectedImageSize,
      setHiddenLayerIndexes,
      setLockedLayerIndexes,
      setOverlapElementStack,
    ],
  );
  const handleDeleteSelectedElement = useCallback(() => {
    if (selectedElementIndex == null) return;
    handleDeleteElement(selectedElementIndex);
  }, [handleDeleteElement, selectedElementIndex]);
  const handleSelectedFieldChange = useCallback(
    (field: 'desc' | 'text', value: string) => {
      if (selectedElementIndex == null) return;
      mutateCaption(data => updateIdeogramElementField(data, selectedElementIndex, field, value));
    },
    [mutateCaption, selectedElementIndex],
  );
  const handleSelectedTypeChange = useCallback(
    (type: IdeogramElementType) => {
      if (selectedElementIndex == null) return;
      mutateCaption(data => updateIdeogramElementType(data, selectedElementIndex, type));
    },
    [mutateCaption, selectedElementIndex],
  );
  const handleSelectedPaletteChange = useCallback(
    (colors: string[]) => {
      if (selectedElementIndex == null) return;
      mutateCaption(data => updateIdeogramElementPalette(data, selectedElementIndex, colors));
    },
    [mutateCaption, selectedElementIndex],
  );
  const handleSelectedPaletteColorChange = useCallback(
    (index: number, color: string) => {
      const normalized = normalizeHexColor(color);
      if (!normalized) return;
      const nextPalette = [...selectedPalette];
      nextPalette[index] = normalized;
      handleSelectedPaletteChange(nextPalette);
    },
    [handleSelectedPaletteChange, selectedPalette],
  );
  const handleImagePaletteChange = useCallback(
    (colors: string[]) => {
      mutateCaption(data => updateIdeogramImagePalette(data, colors));
    },
    [mutateCaption],
  );
  const handleElementPaletteChange = useCallback(
    (elementIndex: number, colors: string[]) => {
      mutateCaption(data => updateIdeogramElementPalette(data, elementIndex, colors));
    },
    [mutateCaption],
  );
  const handleStartPaletteSample = useCallback(
    (index: number) => {
      setActiveImagePaletteSamplerIndex(null);
      setActivePaletteSamplerIndex(index);
      setActiveTool('select');
    },
    [setActiveImagePaletteSamplerIndex, setActivePaletteSamplerIndex],
  );
  const handleStartImagePaletteSample = useCallback(
    (index: number) => {
      if (index < 0 || index >= imagePaletteColors.length) return;
      setActivePaletteSamplerIndex(null);
      setActiveImagePaletteSamplerIndex(index);
      setSelectedImagePaletteColor(imagePaletteColors[index]);
      setPaletteExtractionMessage('Click the image to replace this color. Double-click to cancel.');
      setActiveTool('select');
    },
    [
      imagePaletteColors,
      setActivePaletteSamplerIndex,
      setActiveImagePaletteSamplerIndex,
      setSelectedImagePaletteColor,
      setPaletteExtractionMessage,
    ],
  );
  const handleCancelPaletteSample = useCallback(() => {
    setActivePaletteSamplerIndex(null);
    setActiveImagePaletteSamplerIndex(null);
    setPaletteExtractionMessage('');
  }, [setActivePaletteSamplerIndex, setActiveImagePaletteSamplerIndex, setPaletteExtractionMessage]);
  const handleSamplePaletteColor = useCallback(
    (color: string) => {
      if (activeImagePaletteSamplerIndex != null) {
        const normalized = normalizeHexColor(color);
        if (!normalized) return;
        const nextPalette = [...imagePaletteColors];
        nextPalette[activeImagePaletteSamplerIndex] = normalized;
        handleImagePaletteChange(nextPalette);
        setSelectedImagePaletteColor(normalized);
        setActiveImagePaletteSamplerIndex(null);
        setPaletteExtractionMessage(`Updated palette color to ${normalized}.`);
        return;
      }
      if (activePaletteSamplerIndex == null) return;
      handleSelectedPaletteColorChange(activePaletteSamplerIndex, color);
      setActivePaletteSamplerIndex(null);
    },
    [
      activeImagePaletteSamplerIndex,
      activePaletteSamplerIndex,
      handleImagePaletteChange,
      handleSelectedPaletteColorChange,
      imagePaletteColors,
      setSelectedImagePaletteColor,
      setActiveImagePaletteSamplerIndex,
      setPaletteExtractionMessage,
      setActivePaletteSamplerIndex,
    ],
  );
  const handleExtractImagePalette = useCallback(() => {
    if (!paletteImageElement || isExtractingPalette) return;
    setIsExtractingPalette(true);
    setPaletteExtractionMessage('Analyzing image colors locally…');
    window.requestAnimationFrame(() => {
      try {
        const extraction = extractPaletteFromImage(paletteImageElement, 8);
        const colors = extraction.swatches.map(swatch => swatch.color);
        if (colors.length === 0) throw new Error('No opaque image colors were found.');
        setPaletteExtraction(extraction);
        handleImagePaletteChange(colors);
        setAppliedPaletteExtractionKey(colors.join('|'));
        setSelectedImagePaletteColor(colors[0]);
        setPaletteExtractionMessage(`Extracted ${colors.length} colors locally.`);
      } catch (error) {
        setPaletteExtractionMessage(error instanceof Error ? error.message : 'Palette extraction failed.');
      } finally {
        setIsExtractingPalette(false);
      }
    });
  }, [
    handleImagePaletteChange,
    isExtractingPalette,
    paletteImageElement,
    setPaletteExtractionMessage,
    setPaletteExtraction,
    setAppliedPaletteExtractionKey,
    setSelectedImagePaletteColor,
  ]);
  const handleMergePaletteColors = useCallback(
    (keepColor: string, removeColor: string) => {
      mutateCaption(data => mergeIdeogramPaletteColors(data, keepColor, removeColor));
      setSelectedImagePaletteColor(keepColor);
      setPaletteExtractionMessage(`Merged ${removeColor} into ${keepColor}.`);
    },
    [mutateCaption, setSelectedImagePaletteColor, setPaletteExtractionMessage],
  );
  const handleToggleLayerPaletteColor = useCallback(
    (elementIndex: number, color: string, assigned: boolean) => {
      const layer = paletteLayers.find(candidate => candidate.elementIndex === elementIndex);
      if (!layer) return;
      const current = normalizeIdeogramColorPalette(layer.colorPalette);
      const next = assigned
        ? normalizeIdeogramColorPalette([...current, color])
        : current.filter(candidate => candidate !== color);
      if (assigned && !current.includes(color) && current.length >= 5) {
        setPaletteExtractionMessage(`${layer.label} already has the maximum of 5 colors.`);
        return;
      }
      handleElementPaletteChange(elementIndex, next);
      setPaletteExtractionMessage(
        `${assigned ? 'Assigned' : 'Removed'} ${color} ${assigned ? 'to' : 'from'} ${layer.label}.`,
      );
    },
    [handleElementPaletteChange, paletteLayers, setPaletteExtractionMessage],
  );
  const handleAssignPaletteColor = useCallback(
    (color: string) => {
      const preferredLayer =
        selectedElementIndex == null
          ? null
          : (paletteLayers.find(layer => layer.elementIndex === selectedElementIndex) ?? null);
      const targetLayer =
        preferredLayer && !preferredLayer.colorPalette.includes(color) && preferredLayer.colorPalette.length < 5
          ? preferredLayer
          : (paletteLayers.find(layer => !layer.colorPalette.includes(color) && layer.colorPalette.length < 5) ?? null);
      if (!targetLayer) {
        setPaletteExtractionMessage('Every layer already has this color or has reached the 5-color limit.');
        return;
      }
      setSelectedElementIndex(targetLayer.elementIndex);
      handleToggleLayerPaletteColor(targetLayer.elementIndex, color, true);
    },
    [handleToggleLayerPaletteColor, paletteLayers, selectedElementIndex, setPaletteExtractionMessage],
  );
  const handleCaptionDescriptionChange = useCallback(
    (value: string) => {
      if (!isIdeogram) {
        latestCaptionRef.current = value;
        setCaptionText(value);
        return;
      }
      mutateCaption(data => updateIdeogramHighLevelDescription(data, value));
    },
    [isIdeogram, mutateCaption, setCaptionText],
  );
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target?.closest('[role="dialog"]')) return;
      const tag = target?.tagName;
      const isTyping = tag === 'TEXTAREA' || tag === 'INPUT' || (target?.isContentEditable ?? false);
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 's') {
        event.preventDefault();
        void (advancedMode === 'json' ? saveJsonDraft() : saveCaption());
        return;
      }
      if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
        event.preventDefault();
        void (advancedMode === 'json' ? saveJsonAndNext() : saveAndNext());
        return;
      }
      // A focused scroll region owns its arrow keys; scrolling the inspector must
      // never nudge or delete the selected annotation. Explicit save keys above remain available.
      if (isTyping || target?.id === 'advanced-caption-inspector') return;
      const isArrowKey =
        event.key === 'ArrowLeft' || event.key === 'ArrowRight' || event.key === 'ArrowUp' || event.key === 'ArrowDown';
      if (isArrowKey) {
        if (activeTool === 'pan') return;
        // Nudge the selected (unlocked) box with arrow keys; otherwise navigate images.
        if (selectedBox && selectedElementIndex != null && !lockedLayerIndexes.has(selectedElementIndex)) {
          event.preventDefault();
          if (advancedMode === 'json' && jsonDraftDirty) return;
          const step = event.shiftKey ? 20 : 5;
          const dx = event.key === 'ArrowLeft' ? -step : event.key === 'ArrowRight' ? step : 0;
          const dy = event.key === 'ArrowUp' ? -step : event.key === 'ArrowDown' ? step : 0;
          handleChangeBox(selectedElementIndex, resizeOrMoveBox(selectedBox, dx, dy, 'move', MIN_BOX_SPAN));
          return;
        }
        if (event.key === 'ArrowLeft') {
          event.preventDefault();
          void (advancedMode === 'json' ? selectJsonIndex(selectedIndex - 1) : selectIndex(selectedIndex - 1));
        }
        if (event.key === 'ArrowRight') {
          event.preventDefault();
          void (advancedMode === 'json' ? selectJsonIndex(selectedIndex + 1) : selectIndex(selectedIndex + 1));
        }
        return;
      }
      if (event.key === 'Escape') {
        if (activePaletteSamplerIndex != null) {
          handleCancelPaletteSample();
        } else {
          setSelectedElementIndex(null);
        }
      }
      if (event.key === '[') cycleOverlapSelection(-1);
      if (event.key === ']') cycleOverlapSelection(1);
      if (event.key === 'Delete' || event.key === 'Backspace') {
        if (advancedMode === 'json' && jsonDraftDirty) {
          event.preventDefault();
          return;
        }
        handleDeleteSelectedElement();
      }
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'd') {
        if (advancedMode === 'json' && jsonDraftDirty) {
          event.preventDefault();
          return;
        }
        if (selectedElementIndex != null) {
          event.preventDefault();
          handleDuplicateElement(selectedElementIndex);
        }
        return;
      }
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'z') {
        event.preventDefault();
        if (advancedMode === 'json' && jsonDraftDirty) return;
        if (event.shiftKey) {
          redo();
        } else {
          undo();
        }
      }
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'y') {
        event.preventDefault();
        if (advancedMode === 'json' && jsonDraftDirty) return;
        redo();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    advancedMode,
    activeTool,
    activePaletteSamplerIndex,
    cycleOverlapSelection,
    handleCancelPaletteSample,
    handleChangeBox,
    handleDeleteSelectedElement,
    handleDuplicateElement,
    jsonDraftDirty,
    lockedLayerIndexes,
    redo,
    saveCaption,
    saveJsonAndNext,
    saveJsonDraft,
    saveAndNext,
    selectIndex,
    selectJsonIndex,
    selectedBox,
    selectedElementIndex,
    selectedIndex,
    undo,
  ]);
  const highLevelDescription =
    isIdeogram && typeof captionParse.data.high_level_description === 'string'
      ? captionParse.data.high_level_description
      : captionText;
  const selectedApproved = approvedKeys.has(selectedKey);
  const captionWordCount = highLevelDescription.trim() ? highLevelDescription.trim().split(/\s+/).length : 0;
  const captionCharacterCount = highLevelDescription.length;
  const selectedSizeBytes = selectedItem?.sizeBytes;
  const selectedDate = selectedItem?.captionedAt || selectedItem?.addedAt;
  const selectedDateLabel = formatStudioDate(selectedDate);
  const selectedAddedDateLabel = formatStudioDate(selectedItem?.addedAt);
  const selectedLayerColor =
    selectedBox?.color ||
    (selectedElementIndex != null ? BOX_COLORS[selectedElementIndex % BOX_COLORS.length] : BOX_COLORS[0]);
  const assignedPaletteColors = useMemo(
    () => new Set(paletteLayers.flatMap(layer => normalizeIdeogramColorPalette(layer.colorPalette))),
    [paletteLayers],
  );
  const paletteSwatches = useMemo<PaletteSwatch[]>(() => {
    return imagePaletteColors.map(color => {
      const direct = paletteExtraction?.swatches.find(swatch => swatch.color === color);
      let nearest = direct ?? null;
      let nearestDistance = direct ? 0 : Number.POSITIVE_INFINITY;
      if (!direct && paletteExtraction) {
        for (const swatch of paletteExtraction.swatches) {
          const distance = paletteColorDistance(color, swatch.color);
          if (distance <= PALETTE_DELTA_E_THRESHOLDS.swatchMatch && distance < nearestDistance) {
            nearest = swatch;
            nearestDistance = distance;
          }
        }
      }
      return {
        color,
        coverage: nearest ? nearest.coverage / 100 : paletteExtraction ? 0 : null,
        confidence: paletteExtraction?.confidence ?? null,
      };
    });
  }, [imagePaletteColors, paletteExtraction]);
  const paletteCoverage = useMemo(() => {
    if (imagePaletteColors.length === 0) return null;
    if (paletteExtraction && appliedPaletteExtractionKey === imagePaletteColors.join('|')) {
      return paletteExtraction.coverage / 100;
    }
    const assignedRatio =
      imagePaletteColors.filter(color => assignedPaletteColors.has(color)).length / imagePaletteColors.length;
    return Math.min(0.99, 0.72 + assignedRatio * 0.24);
  }, [appliedPaletteExtractionKey, assignedPaletteColors, imagePaletteColors, paletteExtraction]);
  const paletteConfidence = useMemo(() => {
    if (imagePaletteColors.length === 0 || paletteCoverage == null) return null;
    if (paletteExtraction && appliedPaletteExtractionKey === imagePaletteColors.join('|')) {
      return paletteExtraction.confidence;
    }
    const diversity = Math.min(1, imagePaletteColors.length / 8);
    return Math.min(0.99, 0.55 + paletteCoverage * 0.35 + diversity * 0.04);
  }, [appliedPaletteExtractionKey, imagePaletteColors, paletteCoverage, paletteExtraction]);
  const paletteReviewIssues = useMemo<PaletteReviewIssue[]>(() => {
    const duplicateIssues: PaletteReviewIssue[] = findNearDuplicatePalettePairs(imagePaletteColors).map(pair => {
      const idColors = [...pair.colors].sort();
      return {
        id: `duplicate-${idColors[0]}-${idColors[1]}`,
        kind: 'near-duplicate',
        colors: pair.colors,
        tone: pair.distance <= PALETTE_DELTA_E_THRESHOLDS.indistinguishable ? 'warning' : 'info',
      };
    });
    const assignedSwatches = paletteSwatches
      .filter(swatch => assignedPaletteColors.has(swatch.color) && swatch.coverage != null)
      .sort((left, right) => {
        const coverageDifference = (left.coverage ?? 0) - (right.coverage ?? 0);
        if (coverageDifference !== 0) return coverageDifference;
        return imagePaletteColors.indexOf(right.color) - imagePaletteColors.indexOf(left.color);
      });
    const lowCoverageSwatch = assignedSwatches.find(swatch => (swatch.coverage ?? 0) <= 0.035) ?? null;
    const unassignedColor = imagePaletteColors.find(color => !assignedPaletteColors.has(color)) ?? null;
    const issues: PaletteReviewIssue[] = [];
    if (duplicateIssues[0]) issues.push(duplicateIssues[0]);
    if (lowCoverageSwatch) {
      issues.push({
        id: `coverage-${lowCoverageSwatch.color}`,
        kind: 'low-coverage',
        color: lowCoverageSwatch.color,
        coverage: lowCoverageSwatch.coverage ?? 0,
      });
    }
    if (unassignedColor) {
      issues.push({ id: `unassigned-${unassignedColor}`, kind: 'unassigned', color: unassignedColor });
    }
    if (duplicateIssues[1]) issues.push(duplicateIssues[1]);
    return issues.slice(0, 4);
  }, [assignedPaletteColors, imagePaletteColors, paletteSwatches]);
  const layerCaptionStatus =
    (selectedLayerIsCaptioning ? 'Captioning layer...' : selectedLayerCaptionMessage) ||
    (selectedElement && layerCaptionDisabledReason ? layerCaptionDisabledReason : '');
  const selectedRect = selectedBox ? boxToRect(selectedBox) : null;
  const handleCaptionTextChange = useCallback(
    (value: string) => {
      latestCaptionRef.current = value;
      setCaptionText(value);
    },
    [setCaptionText],
  );
  if (items.length === 0) {
    return (
      <div className="flex h-full items-center justify-center text-gray-400">
        <div className="border border-dashed border-gray-700 bg-gray-900/60 px-6 py-5 text-sm">
          No editable media or text files found.
        </div>
      </div>
    );
  }
  if (!selectedItem) return null;
  if (presentation === 'legacy')
    return (
      <div className="flex h-full min-h-0 min-w-0 flex-col overflow-hidden bg-gray-950 text-gray-100">
        <StudioToolbar
          selectedIndex={selectedIndex}
          itemCount={items.length}
          isSaving={isSaving}
          isDirty={isDirty}
          zoom={zoom}
          isDeletingCurrent={isDeletingImages}
          canDeleteCurrent={Boolean(onDeleteImages && selectedItem)}
          onPrevious={() => selectIndex(selectedIndex - 1)}
          onNext={() => selectIndex(selectedIndex + 1)}
          onCycleZoom={() => setZoom(value => (value >= 2 ? 1 : Number((value + 0.25).toFixed(2))))}
          onPan={() => setActiveTool('pan')}
          onFit={() => setZoom(1)}
          onDeleteCurrent={handleDeleteCurrentImage}
        />

        <div className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden md:flex-row">
          <ToolRail
            activeTool={activeTool}
            canAnnotate={canAnnotate}
            hasSelection={selectedElementIndex != null}
            canUndo={undoStack.length > 0}
            canRedo={redoStack.length > 0}
            canShowJson={!isPlainTextItem}
            onToolChange={setActiveTool}
            onDelete={handleDeleteSelectedElement}
            onUndo={undo}
            onRedo={redo}
            onShowJson={() => {
              if (!isPlainTextItem) setCaptionTab('json');
            }}
          />

          <div className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden xl:flex-row">
            <main className="relative flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden bg-gray-950">
              <div className="relative flex min-h-[260px] min-w-0 flex-1 items-stretch justify-stretch overflow-hidden">
                <div className="absolute left-3 top-3 z-10 max-w-[calc(50%-1rem)] truncate rounded-md border border-gray-800 bg-gray-950/80 px-2 py-1 text-xs text-gray-300 backdrop-blur">
                  {selectedName}
                </div>
                {deleteMessage && (
                  <div className="absolute right-3 top-3 z-10 max-w-[calc(50%-1rem)] truncate rounded-md border border-gray-800 bg-gray-950/80 px-2 py-1 text-xs text-gray-300 backdrop-blur">
                    {deleteMessage}
                  </div>
                )}
                <StudioMedia
                  item={selectedItem}
                  datasetName={datasetName}
                  workerID={workerID}
                  zoom={zoom}
                  onNaturalSizeChange={setSelectedImageSize}
                  isSamplingColor={activePaletteSamplerIndex != null}
                  onSampleColor={handleSamplePaletteColor}
                  onCancelColorSample={handleCancelPaletteSample}
                >
                  {canAnnotate && (
                    <AnnotationLayer
                      boxes={boxes}
                      activeTool={activeTool}
                      selectedElementIndex={selectedElementIndex}
                      hiddenElementIndexes={hiddenLayerIndexes}
                      lockedElementIndexes={lockedLayerIndexes}
                      imageSize={selectedImageSize}
                      onSelect={setSelectedElementIndex}
                      onCreate={handleCreateBox}
                      onChangeBox={handleChangeBox}
                      onOverlapStackChange={setOverlapElementStack}
                    />
                  )}
                </StudioMedia>
              </div>
              <ImageNavigator
                items={items}
                selectedIndex={selectedIndex}
                datasetName={datasetName}
                workerID={workerID}
                isAutoCaptioning={isAutoCaptioning}
                liveCaptionRefresh={liveCaptionRefresh}
                captionCache={captionCacheSnapshot}
                onSetCaptionCache={writeCaptionCache}
                captionCacheVersion={captionCacheVersion}
                approvedKeys={approvedKeys}
                captionAction={captionAction}
                watcherAction={watcherAction}
                onAddImages={onAddImages}
                presentation="legacy"
                onSelectIndex={selectIndex}
                onBulkCaptionAction={handleBulkCaptionAction}
                onDeleteImages={handleDeleteImages}
              />
            </main>

            <aside className="flex w-full max-h-[34dvh] min-h-[190px] min-w-0 flex-shrink-0 flex-col overflow-hidden border-t border-gray-900 bg-gray-950 xl:max-h-none xl:min-h-0 xl:w-[410px] xl:flex-none xl:border-l xl:border-t-0">
              <div className="operator-scrollbar-none min-h-0 flex-1 overflow-y-auto p-2 md:p-3">
                {canAnnotate && captionParse.kind === 'ideogram' && (
                  <LayersPanel
                    elements={captionParse.elements}
                    boxes={boxes}
                    selectedElementIndex={selectedElementIndex}
                    hiddenElementIndexes={hiddenLayerIndexes}
                    lockedElementIndexes={lockedLayerIndexes}
                    onSelect={setSelectedElementIndex}
                    onToggleHidden={handleToggleLayerHidden}
                    onToggleLocked={handleToggleLayerLocked}
                    onDuplicate={handleDuplicateElement}
                    onDelete={handleDeleteElement}
                  />
                )}
                <ObjectDetailsPanel
                  canAnnotate={canAnnotate}
                  isCaptionLoaded={isCaptionLoaded}
                  canConvertDataset={canConvertDataset}
                  isPlainTextItem={isPlainTextItem}
                  selectedImageSize={selectedImageSize}
                  canGenerateAutoBoxes={canGenerateAutoBoxes}
                  autoBoxDisabledReason={autoBoxDisabledReason}
                  autoBoxProvider={autoBoxProvider}
                  autoBoxProviderLabel={autoBoxProviderLabel}
                  autoBoxModel={autoBoxModel}
                  autoBoxMode={autoBoxMode}
                  remoteWorkerId={remoteOllamaWorkerId}
                  remoteWorkerOptions={remoteWorkerOptions}
                  autoBoxRefine={autoBoxRefine}
                  isGeneratingBoxes={isGeneratingBoxes}
                  autoBoxMessage={autoBoxMessage}
                  selectedElement={selectedElement}
                  selectedElementIndex={selectedElementIndex}
                  selectedLayerColor={selectedLayerColor}
                  selectedRect={selectedRect}
                  selectedPalette={selectedPalette}
                  activePaletteSamplerIndex={activePaletteSamplerIndex}
                  layerCaptionStatus={layerCaptionStatus}
                  selectedLayerIsCaptioning={selectedLayerIsCaptioning}
                  canCaptionSelectedLayer={canCaptionSelectedLayer}
                  layerCaptionDisabledReason={layerCaptionDisabledReason}
                  onConvertDatasetToJson={onConvertDatasetToJson}
                  onBootstrapIdeogram={
                    canBootstrapIdeogram ? () => void handleGenerateAutoBoxes('bootstrap_ideogram') : undefined
                  }
                  onCreateBlankIdeogram={!isPlainTextItem ? handleCreateBlankIdeogram : undefined}
                  onGenerateAutoBoxes={() => void handleGenerateAutoBoxes()}
                  onAutoBoxProviderChange={handleAutoBoxProviderChange}
                  onAutoBoxModelChange={setAutoBoxModel}
                  onAutoBoxModeChange={setAutoBoxMode}
                  onRemoteWorkerChange={setRemoteOllamaWorkerId}
                  onAutoBoxRefineChange={setAutoBoxRefine}
                  onSelectedFieldChange={handleSelectedFieldChange}
                  onSelectedTypeChange={handleSelectedTypeChange}
                  onChangeBox={handleChangeBox}
                  onSelectedPaletteChange={handleSelectedPaletteChange}
                  onStartPaletteSample={handleStartPaletteSample}
                  onCancelPaletteSample={handleCancelPaletteSample}
                  onCaptionSelectedLayer={() => void handleCaptionSelectedLayer()}
                />

                <CaptionEditorPanel
                  captionTab={captionTab}
                  captionStatus={captionStatus}
                  captionText={captionText}
                  highLevelDescription={highLevelDescription}
                  isIdeogram={isIdeogram}
                  isPlainTextItem={isPlainTextItem}
                  isAutoCaptioning={isAutoCaptioning}
                  isCaptionLoaded={isCaptionLoaded}
                  isDirty={isDirty}
                  isSaving={isSaving}
                  isRecaptioning={selectedRecaptionIsRunning}
                  canRecaption={canQueueSelectedRecaption}
                  isSelectedRecaptionQueued={selectedRecaptionIsQueued}
                  hasActiveRecaptions={hasPendingRecaptions}
                  hasQueuedRecaptions={recaptionQueue.length > 0}
                  recaptionFeedback={recaptionFeedback}
                  onCaptionTabChange={setCaptionTab}
                  onCaptionDescriptionChange={handleCaptionDescriptionChange}
                  onCaptionTextChange={handleCaptionTextChange}
                  onRecaption={handleRecaptionClick}
                  onRecaptionSettings={openRecaptionSettings}
                  onSave={() => void saveCaption()}
                />
              </div>
            </aside>
          </div>
        </div>
        <RecaptionSettingsModal
          isOpen={isRecaptionModalOpen}
          provider={recaptionProvider}
          outputFormat={recaptionOutputFormat}
          model={recaptionModel}
          modelOptions={recaptionModelOptions}
          maxNewTokens={recaptionMaxNewTokens}
          prompt={recaptionPrompt}
          systemPrompt={recaptionSystemPrompt}
          rootPrompt={recaptionRootPrompt}
          rootPromptStatus={recaptionRootPromptStatus}
          remoteWorkerId={recaptionRemoteWorkerId}
          remoteWorkerOptions={remoteWorkerOptions}
          remoteModelOptions={recaptionRemoteModelOptions}
          remoteModelStatus={recaptionRemoteModelStatus}
          remoteModelError={recaptionRemoteModelError}
          message={recaptionMessage}
          isRecaptioning={isRecaptioning}
          canQueueSelectedRecaption={canQueueSelectedRecaption}
          selectedRecaptionIsRunning={selectedRecaptionIsRunning}
          selectedRecaptionIsQueued={selectedRecaptionIsQueued}
          hasPendingRecaptions={hasPendingRecaptions}
          onClose={() => setIsRecaptionModalOpen(false)}
          onSubmit={queueSelectedRecaption}
          onProviderChange={handleRecaptionProviderChange}
          onOutputFormatChange={handleRecaptionOutputFormatChange}
          onModelChange={setRecaptionModel}
          onMaxNewTokensChange={setRecaptionMaxNewTokens}
          onPromptChange={setRecaptionPrompt}
          onSystemPromptChange={handleRecaptionSystemPromptChange}
          onUseRootPrompt={useRecaptionRootPrompt}
          onRemoteWorkerChange={setRecaptionRemoteWorkerId}
          onLoadRemoteModels={() => void loadRecaptionRemoteModels()}
        />
      </div>
    );
  return (
    <>
      <div className="caption-studio relative flex h-full min-h-0 min-w-0 flex-col overflow-hidden bg-gray-950 text-gray-100">
        <ImageNavigator
          items={items}
          selectedIndex={selectedIndex}
          datasetName={datasetName}
          workerID={workerID}
          isAutoCaptioning={isAutoCaptioning}
          liveCaptionRefresh={liveCaptionRefresh}
          captionCache={captionCacheSnapshot}
          onSetCaptionCache={writeCaptionCache}
          captionCacheVersion={captionCacheVersion}
          approvedKeys={approvedKeys}
          captionAction={captionAction}
          watcherAction={watcherAction}
          onAddImages={onAddImages}
          onSelectIndex={selectIndex}
          onBulkCaptionAction={handleBulkCaptionAction}
          onDeleteImages={handleDeleteImages}
        />

        {!workbenchCollapsed && (
          <section
            className="relative flex flex-shrink-0 flex-col border-t border-gray-700 bg-gray-900"
            style={{ height: `${workbenchHeight}px` }}
            aria-label="Caption workbench"
          >
            <button
              type="button"
              onPointerDown={handleWorkbenchResizeStart}
              className="absolute -top-2 left-1/2 z-20 flex h-4 w-20 -translate-x-1/2 cursor-row-resize items-center justify-center text-brand-300/70 hover:text-brand-200"
              title="Resize caption workbench"
            >
              <GripHorizontal className="h-4 w-4" />
            </button>

            <div className="flex min-h-0 flex-1 overflow-auto">
              <button
                type="button"
                onClick={() => setWorkbenchCollapsed(true)}
                className="sticky left-0 z-10 flex w-[42px] flex-shrink-0 items-center justify-center border-r border-gray-800 bg-gray-950 text-gray-500 hover:bg-gray-950 hover:text-gray-200"
                title="Collapse caption editor"
                aria-label="Collapse caption editor"
              >
                <ChevronDown className="h-5 w-5" />
              </button>
              <div className="caption-workbench-grid">
                <div className="caption-workbench-asset">
                  <div className="caption-workbench-preview">
                    <PlainThumb
                      path={selectedItem.path}
                      mediaUrl={selectedItem.mediaUrl}
                      alt={selectedName}
                      onNaturalSizeChange={setSelectedImageSize}
                    />
                  </div>
                  <div className="min-w-0 flex-1 py-1">
                    <div className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-[0.08em] text-gray-500">
                      Selected asset
                      <span
                        className={classNames('h-1.5 w-1.5 rounded-full', {
                          'bg-emerald-400': selectedApproved,
                          'bg-amber-300': !selectedApproved && captionText.trim(),
                          'bg-rose-400': !captionText.trim(),
                        })}
                      />
                    </div>
                    <h2
                      className="mt-1 truncate text-base font-semibold leading-tight text-gray-100"
                      title={selectedName}
                    >
                      {selectedName}
                    </h2>
                    <details className="mt-2 text-xs text-gray-400">
                      <summary className="cursor-pointer">
                        {selectedImageSize
                          ? `${selectedImageSize.width} × ${selectedImageSize.height}`
                          : 'Asset details'}{' '}
                        · {formatByteSize(selectedSizeBytes)}
                      </summary>
                      <dl className="mt-2 grid grid-cols-[72px_1fr] gap-x-2 gap-y-1 text-[11px] leading-tight">
                        <dt className="text-gray-600">Dimensions</dt>
                        <dd className="text-gray-300">
                          {selectedImageSize ? `${selectedImageSize.width} × ${selectedImageSize.height}` : '—'}
                        </dd>
                        <dt className="text-gray-600">File size</dt>
                        <dd className="text-gray-300">{formatByteSize(selectedSizeBytes)}</dd>
                        <dt className="text-gray-600">Modified</dt>
                        <dd className="text-gray-300">{selectedDateLabel}</dd>
                        <dt className="text-gray-600">Type</dt>
                        <dd className="capitalize text-gray-300">{selectedKind}</dd>
                      </dl>
                    </details>
                    <div className="mt-2 flex items-center gap-2">
                      <button
                        type="button"
                        onClick={handleRecaptionClick}
                        disabled={!canQueueSelectedRecaption}
                        className="inline-flex h-8 items-center gap-1.5 rounded-[4px] border border-gray-800 bg-gray-950 px-2 text-[11px] font-medium text-gray-300 hover:border-gray-600 hover:text-white disabled:opacity-40"
                      >
                        {selectedRecaptionIsRunning ? (
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        ) : (
                          <Sparkles className="h-3.5 w-3.5" />
                        )}
                        {selectedRecaptionIsQueued ? 'Queued' : 'Recaption'}
                      </button>
                      <button
                        type="button"
                        onClick={openRecaptionSettings}
                        className="flex h-8 w-8 items-center justify-center rounded-[4px] border border-gray-800 bg-gray-950 text-gray-400 hover:text-white"
                        title="Recaption settings"
                      >
                        <Settings2 className="h-3.5 w-3.5" />
                      </button>
                      {onDeleteImages && (
                        <button
                          type="button"
                          onClick={handleDeleteCurrentImage}
                          disabled={isDeletingImages}
                          className="flex h-8 w-8 items-center justify-center rounded-[4px] border border-rose-950 bg-rose-950/30 text-rose-400 hover:bg-rose-950/60"
                          title="Delete selected asset"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      )}
                    </div>
                  </div>
                </div>

                <div className="caption-workbench-editor flex min-w-0 flex-col overflow-hidden rounded-md border border-gray-700 bg-gray-950">
                  <div className="flex h-10 flex-shrink-0 items-center gap-2 border-b border-gray-800 px-3">
                    <span className={classNames('h-2 w-2 rounded-full', captionStatus.dot)} />
                    <span className="text-[12px] font-semibold text-gray-200">Caption</span>
                    {isIdeogram && (
                      <span className="rounded-[3px] bg-brand-950 px-1.5 py-0.5 text-[10px] text-brand-300">JSON</span>
                    )}
                    <span className="ml-auto text-[11px] text-gray-600">
                      {isSaving ? 'Saving…' : isDirty ? 'Unsaved changes' : 'Saved'}
                    </span>
                  </div>
                  <textarea
                    value={highLevelDescription}
                    onChange={event => handleCaptionDescriptionChange(event.target.value)}
                    disabled={!isCaptionLoaded || isAutoCaptioning}
                    placeholder={isCaptionLoaded ? 'Write a precise caption for this image…' : 'Loading caption…'}
                    className="min-h-0 flex-1 resize-none bg-transparent px-4 py-3 text-[15px] leading-7 text-gray-100 outline-none placeholder:text-gray-600 disabled:opacity-60"
                    spellCheck
                    aria-label="Image caption"
                  />
                  <div className="flex h-8 flex-shrink-0 items-center border-t border-gray-800 px-3 text-[10px] text-gray-600">
                    <span>{captionWordCount.toLocaleString()} words</span>
                    <span className="mx-2 text-gray-800">•</span>
                    <span>{captionCharacterCount.toLocaleString()} characters</span>
                    <span className="ml-auto">⌘ Enter — save & next</span>
                  </div>
                </div>

                <div className="caption-workbench-actions grid min-w-0 grid-cols-2 grid-rows-[44px_40px_40px_1fr] gap-2">
                  <button
                    type="button"
                    onClick={() => void saveAndNext()}
                    disabled={!isCaptionLoaded || isAutoCaptioning || isSaving}
                    className="col-span-2 inline-flex items-center justify-center gap-2 rounded-[4px] bg-brand-500 text-[14px] font-semibold text-[var(--brand-ink)] hover:bg-brand-600 disabled:cursor-not-allowed disabled:opacity-45"
                  >
                    {isSaving ? <Loader2 className="h-4 w-4 animate-spin" /> : <Save className="h-4 w-4" />}
                    Save & Next
                  </button>
                  <button
                    type="button"
                    onClick={() => void toggleSelectedApproval()}
                    disabled={!isCaptionLoaded || !captionText.trim()}
                    className={classNames(
                      'col-span-2 inline-flex items-center justify-center gap-2 rounded-[4px] border text-[14px] font-semibold',
                      selectedApproved
                        ? 'border-emerald-500/70 bg-emerald-950/40 text-emerald-300'
                        : 'border-gray-800 bg-gray-950 text-gray-200 hover:border-emerald-700 hover:text-emerald-300',
                    )}
                  >
                    <Check className="h-4 w-4" />
                    {selectedApproved ? 'Approved' : 'Approve'}
                  </button>
                  <button
                    type="button"
                    onClick={() => selectIndex(selectedIndex - 1)}
                    disabled={selectedIndex === 0}
                    className="inline-flex items-center justify-center gap-1 rounded-[4px] border border-gray-800 bg-gray-950 text-[12px] text-gray-300 hover:bg-gray-900 disabled:opacity-35"
                  >
                    <ChevronLeft className="h-4 w-4" /> Previous
                  </button>
                  <button
                    type="button"
                    onClick={() => selectIndex(selectedIndex + 1)}
                    disabled={selectedIndex >= items.length - 1}
                    className="inline-flex items-center justify-center gap-1 rounded-[4px] border border-gray-800 bg-gray-950 text-[12px] text-gray-300 hover:bg-gray-900 disabled:opacity-35"
                  >
                    Next <ChevronRight className="h-4 w-4" />
                  </button>
                  <div className="col-span-2 flex items-end justify-center pb-1 text-[11px] tabular-nums text-gray-600">
                    {selectedIndex + 1} of {items.length.toLocaleString()}
                    {recaptionFeedback ? (
                      <span className="ml-2 max-w-[190px] truncate text-brand-700">{recaptionFeedback}</span>
                    ) : null}
                  </div>
                </div>

                <div className="caption-workbench-tools">
                  <div className="sr-only">
                    <Settings2 className="mr-2 h-3.5 w-3.5" />
                    Tools
                  </div>
                  {ADVANCED_WORKSPACE_TOOLS.map(tool => {
                    const Icon = tool.icon;
                    return (
                      <button
                        key={tool.value}
                        type="button"
                        onClick={() => openAdvancedMode(tool.value)}
                        className={classNames(
                          'operator-button flex-1 px-2 text-xs',
                          advancedMode === tool.value ? 'text-brand-300' : 'text-gray-400',
                        )}
                      >
                        <Icon className="h-3.5 w-3.5" />
                        {tool.label}
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>
          </section>
        )}

        <button
          type="button"
          onClick={() => setWorkbenchCollapsed(collapsed => !collapsed)}
          className="flex h-[46px] flex-shrink-0 items-center justify-center gap-2 border-t border-gray-800 bg-gray-950 text-[11px] font-medium text-gray-500 hover:bg-gray-950 hover:text-gray-200"
        >
          {workbenchCollapsed ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
          {workbenchCollapsed ? 'Open caption editor' : 'Collapse caption editor'}
        </button>

        {(advancedMode === 'layers' ||
          advancedMode === 'boxes' ||
          advancedMode === 'style' ||
          advancedMode === 'palettes' ||
          advancedMode === 'json') && (
          <section
            className={classNames(
              'absolute inset-x-0 bottom-0 z-40 flex min-h-0 flex-col bg-gray-950',
              advancedStyles.workspace,
              advancedMode === 'palettes' || advancedMode === 'json' || advancedMode === 'style'
                ? 'top-[46px]'
                : 'top-[61px]',
            )}
            aria-label={
              advancedMode === 'boxes'
                ? 'Boxes editor'
                : advancedMode === 'layers'
                  ? 'Layers editor'
                  : advancedMode === 'style'
                    ? 'Scene and style editor'
                    : advancedMode === 'palettes'
                      ? 'Image palette editor'
                      : 'Caption JSON editor'
            }
          >
            <AdvancedFilmstrip
              items={items}
              selectedIndex={selectedIndex}
              datasetName={datasetName}
              workerID={workerID}
              onSelectIndex={advancedMode === 'json' ? index => void selectJsonIndex(index) : selectIndex}
            />

            <div className={advancedStyles.mobileToolbar}>
              <button
                type="button"
                className="operator-button"
                aria-expanded={advancedInspectorOpen}
                aria-controls="advanced-caption-inspector"
                onClick={() => setAdvancedInspectorOpen(open => !open)}
              >
                Inspector
              </button>
              <button
                type="button"
                className="operator-button"
                onClick={() => advancedCaptionRef.current?.scrollIntoView({ block: 'start' })}
              >
                Caption and actions
              </button>
            </div>

            <div
              className={classNames('flex min-h-0 flex-1 border-b border-gray-800', advancedStyles.body)}
              data-tool-rail={advancedMode === 'boxes' || advancedMode === 'layers'}
            >
              {advancedMode === 'boxes' ? (
                <StandaloneBoxesToolRail
                  activeTool={activeTool}
                  canAnnotate={canAnnotate}
                  canAutoBoxes={canAnnotate}
                  canUndo={undoStack.length > 0}
                  canRedo={redoStack.length > 0}
                  onToolChange={setActiveTool}
                  onAutoBoxes={() => setAutoBoxesPanelOpen(true)}
                  onZoomIn={() => setZoom(value => Math.min(2, Number((value + 0.25).toFixed(2))))}
                  onFit={() => setZoom(1)}
                  onUndo={undo}
                  onRedo={redo}
                />
              ) : advancedMode === 'layers' ? (
                <ToolRail
                  presentation="standalone"
                  activeTool={activeTool}
                  canAnnotate={canAnnotate}
                  hasSelection={selectedElementIndex != null}
                  canUndo={undoStack.length > 0}
                  canRedo={redoStack.length > 0}
                  canShowJson={!isPlainTextItem}
                  onToolChange={setActiveTool}
                  onDelete={handleDeleteSelectedElement}
                  onUndo={undo}
                  onRedo={redo}
                  onShowJson={() => setAdvancedMode('json')}
                />
              ) : null}

              <main
                className={classNames(
                  'relative min-h-0 min-w-0 flex-1 overflow-hidden bg-gray-950',
                  advancedStyles.canvas,
                )}
                aria-label="Annotation canvas"
              >
                <StudioMedia
                  item={selectedItem}
                  datasetName={datasetName}
                  workerID={workerID}
                  zoom={zoom}
                  onNaturalSizeChange={setSelectedImageSize}
                  isSamplingColor={advancedMode === 'palettes' && activeImagePaletteSamplerIndex != null}
                  onSampleColor={handleSamplePaletteColor}
                  onCancelColorSample={handleCancelPaletteSample}
                  onImageElementChange={setPaletteImageElement}
                >
                  {canAnnotate && advancedMode !== 'palettes' && (
                    <AnnotationLayer
                      presentation="standalone"
                      boxes={boxes}
                      activeTool={advancedMode === 'json' ? 'select' : activeTool}
                      selectedElementIndex={selectedElementIndex}
                      hiddenElementIndexes={hiddenLayerIndexes}
                      lockedElementIndexes={
                        advancedMode === 'json' && jsonDraftDirty
                          ? new Set(boxes.map(box => box.elementIndex))
                          : lockedLayerIndexes
                      }
                      imageSize={selectedImageSize}
                      onSelect={setSelectedElementIndex}
                      onCreate={handleCreateBox}
                      onChangeBox={jsonDraftDirty ? () => undefined : handleChangeBox}
                      onOverlapStackChange={setOverlapElementStack}
                    />
                  )}
                </StudioMedia>

                {advancedMode === 'palettes' ? (
                  <button
                    type="button"
                    disabled={imagePaletteColors.length === 0}
                    aria-pressed={activeImagePaletteSamplerIndex != null}
                    onClick={() => {
                      if (activeImagePaletteSamplerIndex != null) {
                        handleCancelPaletteSample();
                        return;
                      }
                      const color = selectedImagePaletteColor || imagePaletteColors[0];
                      const colorIndex = imagePaletteColors.indexOf(color);
                      if (colorIndex >= 0) handleStartImagePaletteSample(colorIndex);
                    }}
                    className={classNames(
                      'absolute left-3 top-3 z-20 flex h-8 w-8 items-center justify-center rounded-[4px] border shadow-lg shadow-black/30 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand-300 disabled:cursor-not-allowed disabled:opacity-35',
                      activeImagePaletteSamplerIndex != null
                        ? 'border-brand-300 bg-brand-500 text-[var(--brand-ink)]'
                        : 'border-gray-800 bg-gray-950/95 text-gray-200 hover:border-brand-700 hover:text-brand-200',
                    )}
                    title={
                      activeImagePaletteSamplerIndex != null
                        ? 'Cancel image color sampling'
                        : 'Sample the selected palette color from the image'
                    }
                    aria-label={
                      activeImagePaletteSamplerIndex != null
                        ? 'Cancel image color sampling'
                        : 'Sample selected palette color from image'
                    }
                  >
                    <Pipette className="h-4 w-4" />
                  </button>
                ) : advancedMode === 'json' ? null : (
                  <div className="absolute bottom-4 left-4 z-20 flex h-9 items-center overflow-hidden rounded-[4px] border border-gray-800 bg-gray-950/95 text-xs text-gray-200 shadow-lg shadow-black/30">
                    <button
                      type="button"
                      onClick={() => setZoom(value => Math.max(0.5, Number((value - 0.25).toFixed(2))))}
                      className="flex h-9 w-9 items-center justify-center border-r border-gray-800 hover:bg-white/5"
                      title="Zoom out"
                    >
                      <Minus className="h-4 w-4" />
                    </button>
                    <button
                      type="button"
                      onClick={() => setZoom(value => (value >= 2 ? 1 : Number((value + 0.25).toFixed(2))))}
                      className="h-9 min-w-[54px] border-r border-gray-800 px-2 tabular-nums hover:bg-white/5"
                      title="Cycle zoom"
                    >
                      {Math.round(zoom * 100)}%
                    </button>
                    <button
                      type="button"
                      onClick={() => setZoom(value => Math.min(2, Number((value + 0.25).toFixed(2))))}
                      className="flex h-9 w-9 items-center justify-center border-r border-gray-800 hover:bg-white/5"
                      title="Zoom in"
                    >
                      <Plus className="h-4 w-4" />
                    </button>
                    <button
                      type="button"
                      onClick={() => setZoom(1)}
                      className="flex h-9 w-9 items-center justify-center hover:bg-white/5"
                      title="Fit image"
                    >
                      <Maximize2 className="h-4 w-4" />
                    </button>
                  </div>
                )}
              </main>

              <aside
                id="advanced-caption-inspector"
                aria-label="Annotation inspector"
                tabIndex={0}
                className={classNames(
                  'flex flex-none flex-col bg-gray-950',
                  advancedStyles.inspector,
                  !advancedInspectorOpen && advancedStyles.inspectorCollapsed,
                  advancedMode === 'boxes'
                    ? 'w-[clamp(410px,30.8vw,458px)] border-l border-gray-800'
                    : advancedMode === 'layers'
                      ? 'w-[clamp(410px,32.5vw,483px)] border-l border-gray-800'
                      : advancedMode === 'style'
                        ? 'w-[clamp(430px,34vw,510px)] border-l border-gray-800'
                        : advancedMode === 'palettes'
                          ? 'w-[clamp(546px,40.7vw,586px)]'
                          : 'w-[clamp(700px,53.5vw,770px)] border-l border-gray-800',
                )}
              >
                {advancedMode === 'json' ? (
                  <StandaloneJsonWorkspace
                    value={jsonDraft}
                    validity={jsonDraftAnalysis.validity}
                    errors={jsonDraftAnalysis.errors}
                    warnings={jsonDraftAnalysis.warnings}
                    sections={jsonNavigatorAnalysis.sections}
                    elements={jsonNavigatorAnalysis.elements}
                    selectedSectionId={jsonSelectedSectionId}
                    selectedPath={jsonSelectedPath}
                    selectedElementIndex={selectedElementIndex}
                    disabled={jsonWorkspaceDisabled}
                    disabledReason={jsonWorkspaceDisabledReason}
                    canApply={jsonDraftAnalysis.validity === 'valid'}
                    canUndo={undoStack.length > 0}
                    canRedo={redoStack.length > 0}
                    onChange={setJsonDraft}
                    onApply={() => void applyJsonDraft()}
                    onUndo={undo}
                    onRedo={redo}
                    onFormat={formatJsonDraft}
                    onNormalizeSchema={normalizeJsonDraft}
                    onSelectSection={(sectionId, path) => {
                      setJsonSelectedSectionId(sectionId);
                      setJsonSelectedPath(path);
                      if (sectionId !== 'elements') setSelectedElementIndex(null);
                    }}
                    onSelectElement={(elementIndex, path) => {
                      setJsonSelectedSectionId('elements');
                      setJsonSelectedPath(path);
                      setSelectedElementIndex(elementIndex);
                    }}
                  />
                ) : advancedMode === 'style' ? (
                  <StandaloneStyleBackgroundPanel
                    selectedKey={selectedKey}
                    isIdeogram={isIdeogram}
                    isPlainTextItem={isPlainTextItem}
                    isCaptionLoaded={isCaptionLoaded}
                    highLevelDescription={highLevelDescription}
                    styleDescription={
                      isIdeogram &&
                      typeof captionParse.data.style_description === 'object' &&
                      captionParse.data.style_description !== null &&
                      !Array.isArray(captionParse.data.style_description)
                        ? (captionParse.data.style_description as Record<string, unknown>)
                        : null
                    }
                    background={
                      isIdeogram &&
                      typeof captionParse.data.compositional_deconstruction === 'object' &&
                      captionParse.data.compositional_deconstruction !== null &&
                      typeof (captionParse.data.compositional_deconstruction as Record<string, unknown>).background ===
                        'string'
                        ? String(
                            (captionParse.data.compositional_deconstruction as Record<string, unknown>).background,
                          )
                        : ''
                    }
                    schemaWarnings={appliedJsonAnalysis.warnings}
                    mutationDisabledReason={isIdeogram ? layerStructureDisabledReason : ''}
                    autoBoxProvider={autoBoxProvider}
                    autoBoxProviderLabel={autoBoxProviderLabel}
                    autoBoxModel={autoBoxModel}
                    remoteWorkerId={remoteOllamaWorkerId}
                    remoteWorkerOptions={remoteWorkerOptions}
                    isGeneratingBoxes={isGeneratingBoxes}
                    canBootstrapIdeogram={canBootstrapIdeogram}
                    autoBoxMessage={autoBoxMessage}
                    onUpdateStyle={handleUpdateStyleDescription}
                    onUpdateBackground={handleUpdateBackground}
                    onNormalizeSchema={handleNormalizeCurrentCaptionSchema}
                    onBootstrapIdeogram={() => void handleGenerateAutoBoxes('bootstrap_ideogram')}
                    onCreateBlankIdeogram={handleCreateBlankIdeogram}
                    onAutoBoxProviderChange={handleAutoBoxProviderChange}
                    onAutoBoxModelChange={setAutoBoxModel}
                    onRemoteWorkerChange={setRemoteOllamaWorkerId}
                  />
                ) : advancedMode === 'palettes' ? (
                  <div className="h-full w-[546px] max-w-full flex-none">
                    <StandaloneImagePalettePanel
                      palette={paletteSwatches}
                      layers={paletteLayers}
                      reviewIssues={paletteReviewIssues}
                      confidence={paletteConfidence}
                      coverage={paletteCoverage}
                      selectedColor={selectedImagePaletteColor}
                      isExtracting={isExtractingPalette}
                      disabled={!canAnnotate}
                      disabledReason={
                        layerStructureDisabledReason || 'Image palettes require an Ideogram JSON image caption.'
                      }
                      extractionMessage={paletteExtractionMessage}
                      onExtractPalette={handleExtractImagePalette}
                      onSelectColor={color => {
                        setSelectedImagePaletteColor(color);
                        setPaletteExtractionMessage('');
                      }}
                      onMergeColors={issue => handleMergePaletteColors(issue.colors[0], issue.colors[1])}
                      onReviewColor={issue => {
                        const colorIndex = imagePaletteColors.indexOf(issue.color);
                        if (colorIndex >= 0) handleStartImagePaletteSample(colorIndex);
                      }}
                      onAssignColor={issue => handleAssignPaletteColor(issue.color)}
                      onToggleLayerColor={handleToggleLayerPaletteColor}
                    />
                  </div>
                ) : advancedMode === 'boxes' ? (
                  canAnnotate && captionParse.kind === 'ideogram' ? (
                    <>
                      <div className="flex h-[301px] flex-none flex-col overflow-hidden">
                        <StandaloneBoxesPanel
                          elements={captionParse.elements}
                          boxes={boxes}
                          selectedElementIndex={selectedElementIndex}
                          hiddenElementIndexes={hiddenLayerIndexes}
                          lockedElementIndexes={lockedLayerIndexes}
                          onSelect={setSelectedElementIndex}
                          onToggleHidden={handleToggleLayerHidden}
                          onToggleLocked={handleToggleLayerLocked}
                          onDuplicate={handleDuplicateElement}
                          onDelete={handleDeleteElement}
                          onAddBox={
                            layerStructureDisabledReason
                              ? undefined
                              : () => {
                                  setSelectedElementIndex(null);
                                  setActiveTool('box');
                                }
                          }
                          onReorderBox={layerStructureDisabledReason ? undefined : handleReorderLayer}
                        />
                      </div>
                      <StandaloneBoxDetailsPanel
                        selectedElement={selectedElement}
                        selectedElementIndex={selectedElementIndex}
                        selectedLayerColor={selectedLayerColor}
                        selectedRect={selectedRect}
                        selectedLocked={selectedElementIndex != null && lockedLayerIndexes.has(selectedElementIndex)}
                        mutationDisabledReason={layerStructureDisabledReason}
                        autoBoxesOpen={autoBoxesPanelOpen}
                        selectedImageSizeLabel={
                          selectedImageSize
                            ? `${selectedImageSize.width} × ${selectedImageSize.height}`
                            : 'Image size pending'
                        }
                        canGenerateAutoBoxes={canGenerateAutoBoxes}
                        autoBoxDisabledReason={autoBoxDisabledReason}
                        autoBoxProvider={autoBoxProvider}
                        autoBoxProviderLabel={autoBoxProviderLabel}
                        autoBoxModel={autoBoxModel}
                        autoBoxMode={autoBoxMode}
                        remoteWorkerId={remoteOllamaWorkerId}
                        remoteWorkerOptions={remoteWorkerOptions}
                        autoBoxRefine={autoBoxRefine}
                        isGeneratingBoxes={isGeneratingBoxes}
                        autoBoxMessage={autoBoxMessage}
                        onSelectedFieldChange={handleSelectedFieldChange}
                        onSelectedTypeChange={handleSelectedTypeChange}
                        onChangeBox={handleChangeBox}
                        onToggleLocked={handleToggleLayerLocked}
                        onAutoBoxesOpenChange={setAutoBoxesPanelOpen}
                        onGenerateAutoBoxes={() => void handleGenerateAutoBoxes()}
                        onAutoBoxProviderChange={handleAutoBoxProviderChange}
                        onAutoBoxModelChange={setAutoBoxModel}
                        onAutoBoxModeChange={setAutoBoxMode}
                        onRemoteWorkerChange={setRemoteOllamaWorkerId}
                        onAutoBoxRefineChange={setAutoBoxRefine}
                      />
                    </>
                  ) : (
                    <div className="flex min-h-0 flex-1 flex-col items-center justify-center gap-3 px-8 text-center text-xs leading-5 text-gray-500">
                      <Braces className="h-6 w-6 text-gray-600" />
                      <span>{layerStructureDisabledReason || 'Boxes are unavailable for this asset.'}</span>
                      {!isPlainTextItem && selectedKind === 'image' ? (
                        <div className="flex w-full max-w-[260px] flex-col gap-2">
                          <button
                            type="button"
                            disabled={!canBootstrapIdeogram || isGeneratingBoxes}
                            onClick={() => void handleGenerateAutoBoxes('bootstrap_ideogram')}
                            className="inline-flex h-9 items-center justify-center gap-1.5 rounded-[4px] border border-brand-600/60 bg-brand-500/20 px-3 text-xs font-semibold text-brand-100 hover:bg-brand-500/30 disabled:cursor-not-allowed disabled:opacity-45"
                          >
                            {isGeneratingBoxes ? (
                              <Loader2 className="h-3.5 w-3.5 animate-spin" />
                            ) : (
                              <WandSparkles className="h-3.5 w-3.5" />
                            )}
                            Bootstrap Ideogram + Regions
                          </button>
                          <button
                            type="button"
                            onClick={handleCreateBlankIdeogram}
                            className="inline-flex h-8 items-center justify-center gap-1.5 rounded-[4px] border border-gray-800 bg-gray-900 px-3 text-xs text-gray-200 hover:border-gray-700 hover:text-white"
                          >
                            <FilePlus2 className="h-3.5 w-3.5" />
                            Create Blank Ideogram JSON
                          </button>
                        </div>
                      ) : null}
                      {autoBoxMessage ? <span className="text-[11px] text-gray-400">{autoBoxMessage}</span> : null}
                      {canConvertDataset ? (
                        <button
                          type="button"
                          onClick={onConvertDatasetToJson}
                          className="h-9 rounded-[4px] border border-brand-800 bg-brand-950/20 px-3 text-xs text-brand-200 hover:bg-brand-950/40"
                        >
                          Convert dataset to JSON
                        </button>
                      ) : null}
                    </div>
                  )
                ) : (
                  <>
                    {canAnnotate && captionParse.kind === 'ideogram' ? (
                      <div className="flex h-[280px] flex-none flex-col overflow-hidden">
                        <LayersPanel
                          presentation="standalone"
                          elements={captionParse.elements}
                          boxes={boxes}
                          selectedElementIndex={selectedElementIndex}
                          hiddenElementIndexes={hiddenLayerIndexes}
                          lockedElementIndexes={lockedLayerIndexes}
                          onSelect={setSelectedElementIndex}
                          onToggleHidden={handleToggleLayerHidden}
                          onToggleLocked={handleToggleLayerLocked}
                          onDuplicate={handleDuplicateElement}
                          onDelete={handleDeleteElement}
                          onAddLayer={layerStructureDisabledReason ? undefined : () => void handleAddLayer()}
                          onReorderLayer={layerStructureDisabledReason ? undefined : handleReorderLayer}
                        />
                      </div>
                    ) : (
                      <div className="flex min-h-[220px] flex-col items-center justify-center gap-3 border-b border-gray-800 px-6 text-center text-xs leading-5 text-gray-500">
                        <span>{layerStructureDisabledReason || 'Layers are unavailable for this asset.'}</span>
                        {!isPlainTextItem && selectedKind === 'image' ? (
                          <div className="flex w-full max-w-[260px] flex-col gap-2">
                            <button
                              type="button"
                              disabled={!canBootstrapIdeogram || isGeneratingBoxes}
                              onClick={() => void handleGenerateAutoBoxes('bootstrap_ideogram')}
                              className="inline-flex h-8 items-center justify-center gap-1.5 rounded-[4px] border border-brand-600/60 bg-brand-500/20 px-3 text-xs font-semibold text-brand-100 hover:bg-brand-500/30 disabled:cursor-not-allowed disabled:opacity-45"
                            >
                              {isGeneratingBoxes ? (
                                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                              ) : (
                                <WandSparkles className="h-3.5 w-3.5" />
                              )}
                              Bootstrap Ideogram + Regions
                            </button>
                            <button
                              type="button"
                              onClick={handleCreateBlankIdeogram}
                              className="inline-flex h-8 items-center justify-center gap-1.5 rounded-[4px] border border-gray-800 bg-gray-900 px-3 text-xs text-gray-200 hover:border-gray-700 hover:text-white"
                            >
                              <FilePlus2 className="h-3.5 w-3.5" />
                              Create Blank Ideogram JSON
                            </button>
                          </div>
                        ) : null}
                      </div>
                    )}
                    <StandaloneLayerDetailsPanel
                      selectedElement={selectedElement}
                      selectedElementIndex={selectedElementIndex}
                      selectedLayerColor={selectedLayerColor}
                      selectedRect={selectedRect}
                      selectedLocked={selectedElementIndex != null && lockedLayerIndexes.has(selectedElementIndex)}
                      selectedPalette={selectedPalette}
                      mutationDisabledReason={layerStructureDisabledReason}
                      layerCaptionStatus={layerCaptionStatus}
                      selectedLayerIsCaptioning={selectedLayerIsCaptioning}
                      canCaptionSelectedLayer={canCaptionSelectedLayer}
                      layerCaptionDisabledReason={layerCaptionDisabledReason}
                      overwriteLayerText={overwriteLayerText}
                      autoBoxProvider={autoBoxProvider}
                      autoBoxModel={autoBoxModel}
                      remoteWorkerId={remoteOllamaWorkerId}
                      remoteWorkerOptions={remoteWorkerOptions}
                      isBatchCaptioningLayers={isBatchCaptioningLayers}
                      batchLayerCaptionProgress={batchLayerCaptionProgress}
                      canBatchCaptionLayers={
                        canAnnotate &&
                        !isGeneratingBoxes &&
                        !isBatchCaptioningLayers &&
                        !hasCurrentImageCaptioningLayer &&
                        !isAutoCaptioning &&
                        !(autoBoxProvider === 'remote_ollama' && !remoteOllamaWorkerId)
                      }
                      onSelectedFieldChange={handleSelectedFieldChange}
                      onSelectedTypeChange={handleSelectedTypeChange}
                      onChangeBox={handleChangeBox}
                      onToggleLocked={handleToggleLayerLocked}
                      onSelectedPaletteChange={handleSelectedPaletteChange}
                      onOverwriteLayerTextChange={setOverwriteLayerText}
                      onAutoBoxProviderChange={handleAutoBoxProviderChange}
                      onAutoBoxModelChange={setAutoBoxModel}
                      onRemoteWorkerChange={setRemoteOllamaWorkerId}
                      onCaptionSelectedLayer={() => void handleCaptionSelectedLayer()}
                      onBatchCaptionLayers={onlyEmpty => void handleBatchCaptionLayers(onlyEmpty)}
                      onCancelBatchCaptionLayers={handleCancelBatchCaptionLayers}
                    />
                  </>
                )}
              </aside>
            </div>

            <section
              ref={advancedCaptionRef}
              className={classNames(
                'flex flex-none border-t border-gray-800 bg-gray-950',
                advancedStyles.captionWorkbench,
                advancedMode === 'json' ? 'h-[174px]' : 'h-[203px]',
              )}
              aria-label={
                advancedMode === 'boxes'
                  ? 'Box caption workbench'
                  : advancedMode === 'layers'
                    ? 'Layer caption workbench'
                    : advancedMode === 'palettes'
                      ? 'Palette caption workbench'
                      : 'JSON caption workbench'
              }
            >
              <button
                type="button"
                onClick={closeAdvancedMode}
                className={classNames(
                  'flex flex-none items-center justify-center border-r border-gray-800 text-gray-500 hover:bg-gray-950 hover:text-gray-100',
                  advancedMode === 'json' ? 'w-[27px]' : 'w-[30px]',
                )}
                title="Return to gallery"
                aria-label="Return to gallery"
              >
                <ChevronDown className="h-4 w-4" />
              </button>

              <div
                className={classNames(
                  'operator-scrollbar-none min-w-0 flex-1 overflow-x-auto',
                  advancedStyles.captionScroll,
                )}
              >
                <div
                  className={classNames(
                    'grid h-full py-3',
                    advancedStyles.captionGrid,
                    advancedMode === 'palettes'
                      ? 'min-w-[1320px] grid-cols-[320px_572px_minmax(454px,1fr)] gap-[15px] pl-[17px] pr-4'
                      : advancedMode === 'json'
                        ? 'min-w-[1386px] grid-cols-[308px_587px_minmax(456px,1fr)] gap-4 pl-[13px] pr-[17px]'
                        : 'min-w-[1320px] grid-cols-[337px_591px_minmax(420px,1fr)] gap-[17px] px-4',
                  )}
                >
                  <div
                    className={classNames(
                      'flex min-w-0 overflow-hidden',
                      advancedStyles.metadata,
                      advancedMode === 'palettes' ? 'gap-5' : advancedMode === 'json' ? 'gap-3' : 'gap-4',
                    )}
                  >
                    <div
                      className={classNames(
                        'h-full flex-none overflow-hidden rounded-[4px] border border-gray-800 bg-gray-950',
                        advancedMode === 'json' ? 'w-[98px]' : 'w-[126px]',
                      )}
                    >
                      <PlainThumb
                        path={selectedItem.path}
                        mediaUrl={selectedItem.mediaUrl}
                        alt={selectedName}
                        onNaturalSizeChange={setSelectedImageSize}
                      />
                    </div>
                    <div className="min-w-0 flex-1 py-1">
                      <h2 className="truncate text-[17px] font-semibold text-gray-100" title={selectedName}>
                        {selectedName}
                      </h2>
                      <div className="mt-2 text-xs tabular-nums text-gray-500">
                        {selectedImageSize
                          ? `${selectedImageSize.width} × ${selectedImageSize.height}`
                          : 'Dimensions pending'}
                      </div>
                      <div className="mt-3 flex items-center gap-2 text-xs">
                        <span
                          className={classNames('h-2 w-2 rounded-full', {
                            'bg-emerald-400': selectedApproved,
                            'bg-amber-300': !selectedApproved && captionText.trim(),
                            'bg-rose-400': !captionText.trim(),
                          })}
                        />
                        <span className={selectedApproved ? 'text-emerald-800 dark:text-emerald-300' : 'text-gray-400'}>
                          {selectedApproved ? 'Approved' : captionText.trim() ? 'Captioned' : 'Missing caption'}
                        </span>
                      </div>
                      {advancedMode === 'json' ? (
                        <dl className="mt-3 grid grid-cols-[54px_1fr] gap-x-2 gap-y-1.5 text-[10px] text-gray-600">
                          <dt>Added</dt>
                          <dd className="truncate text-gray-400">{selectedAddedDateLabel}</dd>
                          <dt>Modified</dt>
                          <dd className="truncate text-gray-400">{selectedDateLabel}</dd>
                          <dt>File size</dt>
                          <dd className="text-gray-400">{formatByteSize(selectedSizeBytes)}</dd>
                        </dl>
                      ) : (
                        <dl className="mt-5 grid grid-cols-[60px_1fr] gap-x-2 gap-y-2 text-[10px] text-gray-600">
                          <dt>Modified</dt>
                          <dd className="truncate text-gray-400">{selectedDateLabel}</dd>
                          <dt>File size</dt>
                          <dd className="text-gray-400">{formatByteSize(selectedSizeBytes)}</dd>
                        </dl>
                      )}
                    </div>
                  </div>

                  <div
                    className={classNames(
                      'flex min-w-0 flex-col overflow-hidden rounded-[4px] border border-gray-800 bg-gray-950',
                      advancedStyles.captionEditor,
                    )}
                  >
                    <div className="flex h-10 flex-none items-center border-b border-gray-800 px-3">
                      <button
                        type="button"
                        onClick={() => setCaptionTab('caption')}
                        className={classNames('mr-4 h-10 border-b-2 text-xs font-medium', {
                          'border-brand-400 text-gray-100': advancedMode === 'json' || captionTab === 'caption',
                          'border-transparent text-gray-500 hover:text-gray-200':
                            advancedMode !== 'json' && captionTab !== 'caption',
                        })}
                      >
                        <span className={classNames('mr-2 inline-block h-2 w-2 rounded-full', captionStatus.dot)} />
                        Caption
                      </button>
                      {!isPlainTextItem ? (
                        <button
                          type="button"
                          onClick={() => switchAdvancedMode('json')}
                          className="h-10 border-b-2 border-transparent text-xs font-medium text-gray-500 hover:text-gray-200"
                        >
                          JSON
                        </button>
                      ) : null}
                      <span className="ml-auto text-[10px] text-gray-600">
                        {isSaving ? 'Saving…' : hasUnsavedChanges ? 'Unsaved changes' : 'Saved'}
                      </span>
                    </div>
                    <textarea
                      value={highLevelDescription}
                      onChange={event => handleCaptionDescriptionChange(event.target.value)}
                      disabled={!isCaptionLoaded || isAutoCaptioning || (advancedMode === 'json' && jsonDraftDirty)}
                      className="min-h-0 flex-1 resize-none bg-transparent px-4 py-3 text-sm leading-6 text-gray-100 outline-none disabled:opacity-50"
                      aria-label="Image caption"
                    />
                    <div className="flex h-7 flex-none items-center border-t border-gray-800 px-3 text-[10px] text-gray-600">
                      {captionWordCount.toLocaleString()} words
                      <span className="ml-auto">{hasUnsavedChanges ? 'Unsaved' : 'Saved just now'}</span>
                    </div>
                  </div>

                  <div
                    className={classNames(
                      'relative grid',
                      advancedStyles.actions,
                      advancedMode === 'palettes'
                        ? 'min-w-[454px] grid-cols-[134px_40px_minmax(0,1fr)] grid-rows-[42px_41px_47px_1fr] gap-x-0 gap-y-[7px]'
                        : advancedMode === 'json'
                          ? 'min-w-[456px] grid-cols-[141px_66px_minmax(0,1fr)] grid-rows-[38px_37px_41px_1fr] gap-x-0 gap-y-[7px]'
                          : 'min-w-[420px] grid-cols-2 grid-rows-[44px_42px_46px_1fr] gap-2',
                    )}
                  >
                    <button
                      type="button"
                      onClick={() => void (advancedMode === 'json' ? saveJsonAndNext() : saveAndNext())}
                      disabled={
                        !isCaptionLoaded ||
                        isAutoCaptioning ||
                        isSaving ||
                        (advancedMode === 'json' && jsonDraftAnalysis.validity !== 'valid')
                      }
                      className={classNames(
                        'relative inline-flex items-center justify-center rounded-[4px] bg-brand-500 px-3 text-sm font-semibold text-[var(--brand-ink)] hover:bg-brand-600 disabled:cursor-not-allowed disabled:opacity-45',
                        advancedMode === 'palettes' || advancedMode === 'json' ? 'col-span-3' : 'col-span-2',
                      )}
                    >
                      <span className="inline-flex items-center gap-2">
                        {isSaving ? <Loader2 className="h-4 w-4 animate-spin" /> : <Save className="h-4 w-4" />}
                        Save & Next
                      </span>
                      <span aria-hidden="true" className="absolute right-3 text-[10px] font-medium text-brand-950/70">
                        Ctrl + Enter
                      </span>
                    </button>

                    <div className="relative min-w-0">
                      <button
                        ref={toolsButtonRef}
                        type="button"
                        onClick={() => {
                          if (!toolsMenuOpen) updateToolsMenuPosition();
                          setToolsMenuOpen(open => !open);
                        }}
                        className="inline-flex h-full w-full items-center justify-center gap-2 rounded-[4px] border border-gray-800 bg-gray-950 text-xs text-gray-200 hover:bg-gray-950"
                        aria-expanded={toolsMenuOpen}
                        aria-haspopup="menu"
                        aria-controls="caption-studio-workspace-tools"
                      >
                        <Settings2 className="h-4 w-4" /> Tools
                        {toolsMenuOpen ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
                      </button>

                      {toolsMenuOpen && typeof document !== 'undefined'
                        ? createPortal(
                            <div
                              ref={toolsMenuRef}
                              id="caption-studio-workspace-tools"
                              role="menu"
                              aria-label="Workspace tools"
                              className="fixed z-[100] w-[190px] overflow-hidden rounded-[4px] border border-gray-800 bg-gray-900 p-1 shadow-xl shadow-black/50"
                              style={{ left: toolsMenuPosition.left, top: toolsMenuPosition.top }}
                            >
                              {ADVANCED_WORKSPACE_TOOLS.map(tool => {
                                const Icon = tool.icon;
                                return (
                                  <button
                                    key={tool.value}
                                    type="button"
                                    role="menuitem"
                                    onClick={() => switchAdvancedMode(tool.value)}
                                    className={classNames(
                                      'flex h-8 w-full items-center gap-2 rounded-[3px] px-2 text-left text-xs hover:bg-gray-800',
                                      tool.value === advancedMode ? 'text-brand-300' : 'text-gray-300',
                                    )}
                                  >
                                    <Icon className="h-4 w-4" /> {tool.label}
                                  </button>
                                );
                              })}
                              <button
                                type="button"
                                role="menuitem"
                                onClick={closeAdvancedMode}
                                className="mt-1 flex h-8 w-full items-center gap-2 border-t border-gray-800 px-2 pt-1 text-left text-xs text-gray-400 hover:text-white"
                              >
                                <X className="h-4 w-4" /> Return to gallery
                              </button>
                            </div>,
                            document.body,
                          )
                        : null}
                    </div>
                    <button
                      type="button"
                      onClick={() => void (advancedMode === 'json' ? toggleJsonApproval() : toggleSelectedApproval())}
                      disabled={!isCaptionLoaded || !captionText.trim()}
                      className={classNames(
                        'inline-flex items-center justify-center gap-2 rounded-[4px] border text-xs font-medium',
                        (advancedMode === 'palettes' || advancedMode === 'json') && 'col-span-2',
                        selectedApproved
                          ? 'border-emerald-500/70 bg-emerald-950/40 text-emerald-300'
                          : 'border-gray-800 bg-gray-950 text-gray-200 hover:text-emerald-300',
                      )}
                    >
                      <Check className="h-4 w-4" /> {selectedApproved ? 'Approved' : 'Approve'}
                    </button>

                    <button
                      type="button"
                      onClick={() =>
                        void (advancedMode === 'json'
                          ? selectJsonIndex(selectedIndex - 1)
                          : selectIndex(selectedIndex - 1))
                      }
                      disabled={selectedIndex === 0}
                      className={classNames(
                        'inline-flex items-center justify-center gap-2 rounded-[4px] border border-gray-800 bg-gray-950 text-xs text-gray-300 hover:bg-gray-950 disabled:opacity-35',
                        (advancedMode === 'palettes' || advancedMode === 'json') && 'col-span-2',
                      )}
                    >
                      <ChevronLeft className="h-4 w-4" /> Previous
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        void (advancedMode === 'json'
                          ? selectJsonIndex(selectedIndex + 1)
                          : selectIndex(selectedIndex + 1))
                      }
                      disabled={selectedIndex >= items.length - 1}
                      className={classNames(
                        'inline-flex items-center justify-center gap-2 rounded-[4px] border border-gray-800 bg-gray-950 text-xs text-gray-300 hover:bg-gray-950 disabled:opacity-35',
                        advancedMode === 'palettes' && 'ml-[9px]',
                        advancedMode === 'json' && 'ml-[10px]',
                      )}
                    >
                      Next <ChevronRight className="h-4 w-4" />
                    </button>
                    <div
                      className={classNames(
                        'flex items-start justify-center pt-1 text-[10px] tabular-nums text-gray-600',
                        advancedMode === 'palettes' || advancedMode === 'json' ? 'col-span-3' : 'col-span-2',
                      )}
                    >
                      {selectedIndex + 1} of {items.length.toLocaleString()}
                    </div>
                  </div>
                </div>
              </div>
            </section>
            {advancedMode === 'palettes' ? (
              <div className="h-[15px] flex-none bg-gray-950" />
            ) : advancedMode === 'json' ? (
              <div className="h-[18px] flex-none bg-gray-950" />
            ) : null}
          </section>
        )}
      </div>

      <RecaptionSettingsModal
        isOpen={isRecaptionModalOpen}
        provider={recaptionProvider}
        outputFormat={recaptionOutputFormat}
        model={recaptionModel}
        modelOptions={recaptionModelOptions}
        maxNewTokens={recaptionMaxNewTokens}
        prompt={recaptionPrompt}
        systemPrompt={recaptionSystemPrompt}
        rootPrompt={recaptionRootPrompt}
        rootPromptStatus={recaptionRootPromptStatus}
        remoteWorkerId={recaptionRemoteWorkerId}
        remoteWorkerOptions={remoteWorkerOptions}
        remoteModelOptions={recaptionRemoteModelOptions}
        remoteModelStatus={recaptionRemoteModelStatus}
        remoteModelError={recaptionRemoteModelError}
        message={recaptionMessage}
        isRecaptioning={isRecaptioning}
        canQueueSelectedRecaption={canQueueSelectedRecaption}
        selectedRecaptionIsRunning={selectedRecaptionIsRunning}
        selectedRecaptionIsQueued={selectedRecaptionIsQueued}
        hasPendingRecaptions={hasPendingRecaptions}
        onClose={() => setIsRecaptionModalOpen(false)}
        onSubmit={queueSelectedRecaption}
        onProviderChange={handleRecaptionProviderChange}
        onOutputFormatChange={handleRecaptionOutputFormatChange}
        onModelChange={setRecaptionModel}
        onMaxNewTokensChange={setRecaptionMaxNewTokens}
        onPromptChange={setRecaptionPrompt}
        onSystemPromptChange={handleRecaptionSystemPromptChange}
        onUseRootPrompt={useRecaptionRootPrompt}
        onRemoteWorkerChange={setRecaptionRemoteWorkerId}
        onLoadRemoteModels={() => void loadRecaptionRemoteModels()}
      />
    </>
  );
}
