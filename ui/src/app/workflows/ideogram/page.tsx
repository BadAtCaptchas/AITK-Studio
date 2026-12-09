'use client';

import useScopedState from '@/hooks/useScopedState';
import { useCallback, useEffect, useMemo, useRef, useState, type Ref } from 'react';
import classNames from 'classnames';
import {
  ArrowDown,
  ArrowUp,
  Clipboard,
  Code2,
  Copy,
  Download,
  ExternalLink,
  Eye,
  EyeOff,
  FileJson2,
  History,
  Image as ImageIcon,
  Loader2,
  Lock,
  MousePointer2,
  Move,
  Pipette,
  Plus,
  RefreshCw,
  Save,
  Send,
  Sparkles,
  Square,
  Star,
  Trash2,
  Unlock,
  WandSparkles,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { TopBar, MainContent } from '@/components/layout';
import { ProgressBar, StatusBadge } from '@/components/OperatorPrimitives';
import {
  AUTO_BOX_PROVIDERS,
  DEFAULT_OPENROUTER_BOX_MODEL,
  OLLAMA_VISION_MODELS,
  OPENROUTER_BOX_MODELS,
} from '@/components/dataset-image-studio/constants';
import {
  nextAutoBoxModelForProvider,
  type StudioBoxProvider,
} from '@/components/dataset-image-studio/recaption';
import useRemoteOllamaWorkers from '@/hooks/useRemoteOllamaWorkers';
import useSettings from '@/hooks/useSettings';
import { apiClient } from '@/utils/api';
import {
  IDEOGRAM_MEDIUM_OPTIONS,
  resolveCanonicalIdeogramMedium,
  type NormalizedBox,
} from '@/utils/ideogramCaption';
import { extractPaletteFromImage } from '@/utils/imagePalette';
import {
  addIdeogramWorkflowElement,
  buildIdeogramComfyWorkflow,
  cloneIdeogramWorkflowState,
  DEFAULT_IDEOGRAM_WORKFLOW_STATE,
  closestIdeogramAspectRatio,
  duplicateIdeogramWorkflowElement,
  IDEOGRAM_ASPECT_RATIOS,
  IDEOGRAM4_QUALITY_PRESETS,
  moveIdeogramWorkflowElement,
  parseIdeogramAspectRatio,
  parseIdeogramComfyWorkflow,
  serializeIdeogramWorkflowPrompt,
  updateIdeogramWorkflowElementBox,
  type IdeogramImportResult,
  type IdeogramQualityPreset,
  type IdeogramWorkflowElement,
  type IdeogramWorkflowLora,
  type IdeogramWorkflowState,
} from '@/utils/ideogramWorkflow';

type PanelTab = 'preview' | 'json' | 'comfy';
type ToolMode = 'select' | 'move' | 'object' | 'text';
type BoxDragMode =
  | 'move'
  | 'resize-n'
  | 'resize-e'
  | 'resize-s'
  | 'resize-w'
  | 'resize-ne'
  | 'resize-se'
  | 'resize-sw'
  | 'resize-nw';
type PreflightStatus = 'found' | 'missing' | 'unknown';

type PreflightItem = {
  id: string;
  label: string;
  status: PreflightStatus;
  detail: string;
};

type PreflightResult = {
  ok: boolean;
  serverUrl: string;
  connected: boolean;
  nodes: PreflightItem[];
  models: PreflightItem[];
  error: string | null;
};

type ComfyImageRef = {
  filename: string;
  subfolder: string;
  type: string;
};

type PreviewImageSource = 'imported' | 'result';

type PreviewImage = {
  id: string;
  objectUrl: string;
  filename: string;
  source: PreviewImageSource;
};

type ResultImage = ComfyImageRef &
  PreviewImage & {
    source: 'result';
  };

type ToolkitLoraSummary = {
  id: string;
  label: string;
  path: string;
  filename: string;
  source: 'job' | 'uploaded';
  sizeBytes: number;
  updatedAt: string;
  triggerWords: string[];
};

type ImportedCanvasImage = PreviewImage & {
  source: 'imported';
  width: number;
  height: number;
  aspectRatio: string;
};

type WorkflowHistoryEntry = {
  id: string;
  title: string;
  promptId: string;
  serverUrl: string;
  state: IdeogramWorkflowState;
  workflow: Record<string, unknown>;
  images: ComfyImageRef[];
  favorite: boolean;
  status: 'queued' | 'completed' | 'error' | 'imported' | 'canceled';
  createdAt: string;
  updatedAt: string;
  aspectRatio: string;
  seed: number;
  steps: number;
  cfg: number;
};

type GenerationState = {
  status: 'idle' | 'connecting' | 'queued' | 'executing' | 'completed' | 'error' | 'canceled';
  promptId: string;
  clientId: string;
  queuePosition: string;
  executingNode: string;
  step: number;
  maxStep: number;
  message: string;
  elapsedStart: number | null;
  error: string;
};

const DEFAULT_EXTERNAL_COMFY_URL = 'http://127.0.0.1:8188';

const QUALITY_OPTIONS: IdeogramQualityPreset[] = ['Turbo', 'Default', 'Quality'];

const EMPTY_GENERATION: GenerationState = {
  status: 'idle',
  promptId: '',
  clientId: '',
  queuePosition: '-',
  executingNode: '-',
  step: 0,
  maxStep: 0,
  message: 'Ready',
  elapsedStart: null,
  error: '',
};

function isRecord(value: unknown): value is Record<string, any> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function shortText(value: string, max = 76) {
  const trimmed = value.trim().replace(/\s+/g, ' ');
  return trimmed.length > max ? `${trimmed.slice(0, max - 1)}...` : trimmed;
}

function normalizedWsUrl(serverUrl: string, clientId: string) {
  const url = new URL(serverUrl);
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
  url.pathname = `${url.pathname.replace(/\/+$/, '')}/ws`;
  url.search = '';
  url.searchParams.set('clientId', clientId);
  return url.toString();
}

function clientUrlLooksLocalPrivate(value: string) {
  try {
    const hostname = new URL(value).hostname.toLowerCase().replace(/^\[|\]$/g, '');
    if (hostname === 'localhost' || hostname.endsWith('.localhost')) return true;
    if (
      hostname.includes(':') &&
      (hostname === '::1' || hostname.startsWith('fe80:') || hostname.startsWith('fc') || hostname.startsWith('fd'))
    ) {
      return true;
    }

    const parts = hostname.split('.').map(part => Number(part));
    if (parts.length !== 4 || parts.some(part => !Number.isInteger(part) || part < 0 || part > 255)) return false;
    const [first, second] = parts;
    return (
      first === 127 ||
      first === 10 ||
      (first === 172 && second >= 16 && second <= 31) ||
      (first === 192 && second === 168) ||
      (first === 169 && second === 254)
    );
  } catch {
    return false;
  }
}

function generationStatusLabel(status: GenerationState['status']) {
  if (status === 'connecting') return 'Connecting';
  if (status === 'queued') return 'Queued';
  if (status === 'executing') return 'Executing';
  if (status === 'completed') return 'Completed';
  if (status === 'error') return 'Error';
  if (status === 'canceled') return 'Canceled';
  return 'Idle';
}

function generationBadgeStatus(status: GenerationState['status']) {
  if (status === 'completed') return 'completed';
  if (status === 'error') return 'error';
  if (status === 'canceled') return 'stopped';
  if (status === 'idle') return 'stopped';
  return 'running';
}

function formatElapsed(start: number | null, nowTick: number) {
  if (!start) return '-';
  const seconds = Math.max(0, Math.floor((nowTick - start) / 1000));
  const minutes = Math.floor(seconds / 60);
  return `${minutes}:${String(seconds % 60).padStart(2, '0')}`;
}

function Field({ label, children, detail }: { label: string; children: React.ReactNode; detail?: string }) {
  return (
    <label className="block">
      <div className="mb-1 flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-gray-300">{label}</span>
        {detail ? <span className="truncate text-[11px] text-gray-500">{detail}</span> : null}
      </div>
      {children}
    </label>
  );
}

function TextInput({
  value,
  onChange,
  placeholder,
  type = 'text',
  inputRef,
  list,
}: {
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
  type?: string;
  inputRef?: Ref<HTMLInputElement>;
  list?: string;
}) {
  return (
    <input
      ref={inputRef}
      type={type}
      list={list}
      value={value}
      onChange={event => onChange(event.target.value)}
      placeholder={placeholder}
      className="h-9 w-full rounded-md border border-gray-800 bg-gray-950 px-3 text-sm text-gray-100 outline-none placeholder:text-gray-600 focus:border-brand-700"
    />
  );
}

function NumberInput({
  value,
  onChange,
  min,
  max,
  step = 1,
}: {
  value: number;
  onChange: (value: number) => void;
  min?: number;
  max?: number;
  step?: number;
}) {
  return (
    <input
      type="number"
      value={Number.isFinite(value) ? value : ''}
      min={min}
      max={max}
      step={step}
      onChange={event => {
        const next = Number(event.target.value);
        if (Number.isFinite(next)) onChange(next);
      }}
      className="h-9 w-full rounded-md border border-gray-800 bg-gray-950 px-3 text-sm text-gray-100 outline-none focus:border-brand-700"
    />
  );
}

function Select({ value, onChange, options }: { value: string; onChange: (value: string) => void; options: string[] }) {
  return (
    <select
      value={value}
      onChange={event => onChange(event.target.value)}
      className="h-9 w-full rounded-md border border-gray-800 bg-gray-950 px-3 text-sm text-gray-100 outline-none focus:border-brand-700"
    >
      {options.map(option => (
        <option key={option} value={option}>
          {option}
        </option>
      ))}
    </select>
  );
}

function IconButton({
  title,
  children,
  onClick,
  disabled,
  active,
  danger,
}: {
  title: string;
  children: React.ReactNode;
  onClick?: () => void;
  disabled?: boolean;
  active?: boolean;
  danger?: boolean;
}) {
  return (
    <button
      type="button"
      title={title}
      aria-label={title}
      disabled={disabled}
      onClick={onClick}
      className={classNames(
        'inline-flex h-8 w-8 items-center justify-center rounded-md border text-gray-300 transition-colors disabled:cursor-not-allowed disabled:opacity-45',
        active
          ? 'border-brand-500/70 bg-brand-500/15 text-brand-100'
          : danger
            ? 'border-rose-900 bg-rose-950/15 text-rose-200 hover:bg-rose-950/35'
            : 'border-gray-800 bg-gray-950 hover:border-gray-700 hover:bg-gray-900 hover:text-gray-100',
      )}
    >
      {children}
    </button>
  );
}

function ActionButton({
  children,
  onClick,
  disabled,
  tone = 'neutral',
  type = 'button',
}: {
  children: React.ReactNode;
  onClick?: () => void;
  disabled?: boolean;
  tone?: 'neutral' | 'cyan' | 'emerald' | 'rose';
  type?: 'button' | 'submit';
}) {
  const toneClass = {
    neutral: 'border-gray-800 bg-gray-950 text-gray-200 hover:bg-gray-900',
    cyan: 'border-brand-700 bg-brand-500 text-[var(--brand-ink)] hover:bg-brand-400',
    emerald: 'border-emerald-800 bg-emerald-950/50 text-emerald-100 hover:bg-emerald-900',
    rose: 'border-rose-800 bg-rose-950/40 text-rose-100 hover:bg-rose-900/80',
  }[tone];
  return (
    <button
      type={type}
      onClick={onClick}
      disabled={disabled}
      className={classNames(
        'inline-flex h-9 items-center justify-center gap-2 rounded-md border px-3 text-sm font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50',
        toneClass,
      )}
    >
      {children}
    </button>
  );
}

function elementLabel(element: IdeogramWorkflowElement) {
  return element.type === 'text' ? element.text || element.desc || 'Text layer' : element.desc || 'Object layer';
}

function boxStyle(element: IdeogramWorkflowElement) {
  const [y1, x1, y2, x2] = element.bbox;
  return {
    left: `${x1 / 10}%`,
    top: `${y1 / 10}%`,
    width: `${Math.max(1, x2 - x1) / 10}%`,
    height: `${Math.max(1, y2 - y1) / 10}%`,
  };
}

function filenameBase(filename: string) {
  return filename.split(/[\\/]/).pop() || filename;
}

function formatHistoryDate(value: string) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return 'Unknown time';
  return date.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
  });
}

function historyStatusLabel(status: WorkflowHistoryEntry['status']) {
  if (status === 'queued') return 'Queued';
  if (status === 'error') return 'Error';
  if (status === 'imported') return 'Imported';
  if (status === 'canceled') return 'Canceled';
  return 'Completed';
}

function historyImageUrl(entry: WorkflowHistoryEntry) {
  const image = entry.images?.[0];
  if (!image || !entry.serverUrl) return '';
  const params = new URLSearchParams({
    server_url: entry.serverUrl,
    filename: image.filename,
    subfolder: image.subfolder || '',
    type: image.type || 'output',
  });
  return `/api/comfy/external/view?${params.toString()}`;
}

function clampZoom(value: number) {
  return Math.max(0.45, Math.min(1.2, Number(value.toFixed(2))));
}

function clampNormRange(value: number, min: number, max: number) {
  if (!Number.isFinite(value)) return min;
  return Math.max(min, Math.min(max, value));
}

const MIN_BOX_SPAN = 20;

const BOX_RESIZE_HANDLES: Array<{ mode: Exclude<BoxDragMode, 'move'>; title: string; className: string }> = [
  {
    mode: 'resize-n',
    title: 'Resize from top',
    className: 'left-1/2 -top-1.5 h-3 w-9 -translate-x-1/2 cursor-ns-resize rounded-md',
  },
  {
    mode: 'resize-e',
    title: 'Resize from right',
    className: '-right-1.5 top-1/2 h-9 w-3 -translate-y-1/2 cursor-ew-resize rounded-md',
  },
  {
    mode: 'resize-s',
    title: 'Resize from bottom',
    className: '-bottom-1.5 left-1/2 h-3 w-9 -translate-x-1/2 cursor-ns-resize rounded-md',
  },
  {
    mode: 'resize-w',
    title: 'Resize from left',
    className: '-left-1.5 top-1/2 h-9 w-3 -translate-y-1/2 cursor-ew-resize rounded-md',
  },
  { mode: 'resize-nw', title: 'Resize from top left', className: '-left-1.5 -top-1.5 h-3 w-3 cursor-nwse-resize' },
  { mode: 'resize-ne', title: 'Resize from top right', className: '-right-1.5 -top-1.5 h-3 w-3 cursor-nesw-resize' },
  {
    mode: 'resize-sw',
    title: 'Resize from bottom left',
    className: '-bottom-1.5 -left-1.5 h-3 w-3 cursor-nesw-resize',
  },
  {
    mode: 'resize-se',
    title: 'Resize from bottom right',
    className: '-bottom-1.5 -right-1.5 h-3 w-3 cursor-nwse-resize',
  },
];

function normalizeHexColorInput(value: string) {
  const compact = value.trim().replace(/\s+/g, '').replace(/^#/, '');
  if (/^[0-9a-fA-F]{3}$/.test(compact)) {
    return `#${compact
      .split('')
      .map(char => `${char}${char}`)
      .join('')
      .toUpperCase()}`;
  }
  if (/^[0-9a-fA-F]{6}$/.test(compact)) {
    return `#${compact.toUpperCase()}`;
  }
  return null;
}

const PALETTE_FALLBACKS = ['#22D3EE', '#F59E0B', '#EF4444', '#E5E7EB', '#64748B'];

function PaletteColorRow({
  color,
  index,
  onChange,
  onDelete,
}: {
  color: string;
  index: number;
  onChange: (value: string) => void;
  onDelete: () => void;
}) {
  const normalizedColor = normalizeHexColorInput(color) || '#64748B';
  const [draft, setDraft] = useScopedState(normalizedColor, normalizedColor);

  const updateDraft = (value: string) => {
    setDraft(value);
    const normalized = normalizeHexColorInput(value);
    if (normalized) onChange(normalized);
  };

  return (
    <div className="grid grid-cols-[2.25rem_1fr_auto] items-center gap-2 rounded-md border border-gray-800 bg-gray-950 p-1.5">
      <input
        type="color"
        aria-label={`Palette color ${index + 1}`}
        value={normalizedColor}
        onChange={event => updateDraft(event.target.value)}
        className="h-8 w-8 rounded-md border border-gray-700 bg-gray-900 p-0.5"
      />
      <input
        type="text"
        value={draft}
        spellCheck={false}
        onChange={event => updateDraft(event.target.value)}
        onBlur={() => setDraft(normalizeHexColorInput(draft) || normalizedColor)}
        onPaste={event => {
          const pasted = event.clipboardData.getData('text');
          const normalized = normalizeHexColorInput(pasted);
          if (!normalized) return;
          event.preventDefault();
          updateDraft(normalized);
        }}
        className="h-8 min-w-0 rounded-md border border-gray-800 bg-gray-950 px-2 font-mono text-xs uppercase text-gray-100 outline-none placeholder:text-gray-600 focus:border-brand-700"
        placeholder="#22D3EE"
      />
      <IconButton title="Delete color" danger onClick={onDelete}>
        <Trash2 className="h-4 w-4" />
      </IconButton>
    </div>
  );
}

function PaletteEditor({
  colors,
  onChange,
  label = 'Palette',
}: {
  colors: string[];
  onChange: (colors: string[]) => void;
  label?: string;
}) {
  const normalizedColors = colors
    .map(color => normalizeHexColorInput(color))
    .filter((color): color is string => Boolean(color));
  const addColor = () => {
    const nextColor = PALETTE_FALLBACKS.find(color => !normalizedColors.includes(color)) || '#64748B';
    onChange([...normalizedColors, nextColor]);
  };

  return (
    <div>
      <div className="mb-2 flex items-center justify-between">
        <span className="text-xs font-medium text-gray-300">{label}</span>
        <button
          type="button"
          onClick={addColor}
          className="inline-flex items-center gap-1 text-xs font-medium text-brand-300 hover:text-brand-100"
        >
          <Plus className="h-3.5 w-3.5" />
          Add color
        </button>
      </div>
      <div className="mb-2 flex flex-wrap gap-2">
        {normalizedColors.map((color, index) => (
          <input
            key={index}
            type="color"
            aria-label={`${label} swatch ${index + 1}`}
            value={color}
            className="h-9 w-9 rounded-md border border-gray-700 bg-gray-950 p-0.5"
            onChange={event =>
              onChange(normalizedColors.map((current, at) => (at === index ? event.target.value : current)))
            }
          />
        ))}
      </div>
      <details>
        <summary className="mb-2 cursor-pointer text-xs text-gray-400">Edit palette values</summary>
        <div className="space-y-2">
          {normalizedColors.length === 0 ? (
            <button
              type="button"
              onClick={addColor}
              className="flex h-10 w-full items-center justify-center gap-2 rounded-md border border-dashed border-gray-800 bg-gray-950 text-xs text-gray-500 hover:border-brand-900 hover:text-brand-200"
            >
              <Plus className="h-4 w-4" />
              Add a palette color
            </button>
          ) : (
            normalizedColors.map((color, index) => (
              <PaletteColorRow
                key={`${color}-${index}`}
                color={color}
                index={index}
                onChange={value => {
                  const next = [...normalizedColors];
                  next[index] = value;
                  onChange(next);
                }}
                onDelete={() => onChange(normalizedColors.filter((_, colorIndex) => colorIndex !== index))}
              />
            ))
          )}
        </div>
      </details>
    </div>
  );
}

function abortableDelay(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.resolve();
  return new Promise(resolve => {
    const timer = window.setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      window.clearTimeout(timer);
      resolve();
    };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

async function loadHtmlImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new window.Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Could not load canvas image for inspection.'));
    img.src = src;
  });
}

async function objectUrlToJpegDataUrl(src: string, maxDimension = 1536): Promise<string> {
  const img = await loadHtmlImage(src);
  const naturalW = img.naturalWidth || img.width;
  const naturalH = img.naturalHeight || img.height;
  if (!naturalW || !naturalH) {
    throw new Error('Image has invalid dimensions.');
  }
  const scale = Math.min(1, maxDimension / Math.max(naturalW, naturalH));
  const width = Math.max(1, Math.round(naturalW * scale));
  const height = Math.max(1, Math.round(naturalH * scale));
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D context is unavailable.');
  ctx.drawImage(img, 0, 0, width, height);
  return canvas.toDataURL('image/jpeg', 0.92);
}

function remapIndexSetOnRemove(set: Set<number>, removedIndex: number): Set<number> {
  const next = new Set<number>();
  set.forEach(idx => {
    if (idx < removedIndex) next.add(idx);
    else if (idx > removedIndex) next.add(idx - 1);
  });
  return next;
}

function remapIndexSetOnInsert(set: Set<number>, insertedIndex: number): Set<number> {
  const next = new Set<number>();
  set.forEach(idx => {
    next.add(idx >= insertedIndex ? idx + 1 : idx);
  });
  return next;
}

function remapIndexSetOnMove(set: Set<number>, fromIndex: number, toIndex: number): Set<number> {
  if (fromIndex === toIndex) return set;
  const next = new Set<number>();
  set.forEach(idx => {
    if (idx === fromIndex) {
      next.add(toIndex);
    } else if (fromIndex < toIndex && idx > fromIndex && idx <= toIndex) {
      next.add(idx - 1);
    } else if (fromIndex > toIndex && idx >= toIndex && idx < fromIndex) {
      next.add(idx + 1);
    } else {
      next.add(idx);
    }
  });
  return next;
}

export default function IdeogramWorkflowBuilderPage() {
  const { settings } = useSettings();
  const { workers: remoteOllamaWorkers } = useRemoteOllamaWorkers();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const imageInputRef = useRef<HTMLInputElement | null>(null);
  const historyInputRef = useRef<HTMLInputElement | null>(null);
  const canvasViewportRef = useRef<HTMLDivElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const activeGenerationRunIdRef = useRef(0);
  const generationAbortControllerRef = useRef<AbortController | null>(null);
  const objectUrlsRef = useRef<string[]>([]);
  const importedImageUrlRef = useRef<string>('');

  const [state, setState] = useState<IdeogramWorkflowState>(() => cloneIdeogramWorkflowState());
  const [serverUrl, setServerUrl] = useState(DEFAULT_EXTERNAL_COMFY_URL);
  const [serverUrlDraft, setServerUrlDraft] = useState(DEFAULT_EXTERNAL_COMFY_URL);
  const [loraDir, setLoraDir] = useState('');
  const [loraDirDraft, setLoraDirDraft] = useState('');
  const [externalLoras, setExternalLoras] = useState<string[]>([]);
  const [externalLoraSource, setExternalLoraSource] = useState('');
  const [toolkitLoras, setToolkitLoras] = useState<ToolkitLoraSummary[]>([]);
  const [copyToolkitPath, setCopyToolkitPath] = useState('');
  const [loraStatus, setLoraStatus] = useState<'idle' | 'loading' | 'copying' | 'error'>('idle');
  const [loraMessage, setLoraMessage] = useState('');
  const [settingsStatus, setSettingsStatus] = useState<'idle' | 'saving' | 'error'>('idle');
  const [settingsMessage, setSettingsMessage] = useState('');
  const [activeTab, setActiveTab] = useState<PanelTab>('preview');
  const [activeTool, setActiveTool] = useState<ToolMode>('select');
  const [selectedElementIndex, setSelectedElementIndex] = useState(0);
  const [zoom, setZoom] = useState(0.72);
  const [canvasPan, setCanvasPan] = useState({ x: 0, y: 0 });
  const [isCanvasPanning, setIsCanvasPanning] = useState(false);
  const [preflight, setPreflight] = useState<PreflightResult | null>(null);
  const [isPreflighting, setIsPreflighting] = useState(false);
  const [importPromptId, setImportPromptId] = useState('');
  const [importMessage, setImportMessage] = useState('');
  const [generation, setGeneration] = useState<GenerationState>(EMPTY_GENERATION);
  const [results, setResults] = useState<ResultImage[]>([]);
  const [importedImage, setImportedImage] = useState<ImportedCanvasImage | null>(null);
  const [canvasImage, setCanvasImage] = useState<PreviewImage | null>(null);
  const [lightboxImage, setLightboxImage] = useState<PreviewImage | null>(null);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [historyEntries, setHistoryEntries] = useState<WorkflowHistoryEntry[]>([]);
  const [historyStatus, setHistoryStatus] = useState<'idle' | 'loading' | 'saving' | 'error'>('idle');
  const [historyMessage, setHistoryMessage] = useState('');
  const [activeHistoryId, setActiveHistoryId] = useState('');
  const [nowTick, setNowTick] = useState(Date.now());
  const [hiddenElementIndexes, setHiddenElementIndexes] = useState<Set<number>>(() => new Set());
  const [lockedElementIndexes, setLockedElementIndexes] = useState<Set<number>>(() => new Set());
  const [draftDrawBox, setDraftDrawBox] = useState<NormalizedBox | null>(null);
  const [deconstructProvider, setDeconstructProvider] = useState<StudioBoxProvider>('openrouter');
  const [deconstructModel, setDeconstructModel] = useState(DEFAULT_OPENROUTER_BOX_MODEL);
  const [deconstructRemoteWorkerId, setDeconstructRemoteWorkerId] = useState('');
  const [isDeconstructing, setIsDeconstructing] = useState(false);
  const [isExtractingPalette, setIsExtractingPalette] = useState(false);
  const [deconstructMessage, setDeconstructMessage] = useState('');

  const remoteWorkerOptions = useMemo(
    () => remoteOllamaWorkers.filter(worker => worker.enabled).map(worker => ({ value: worker.id, label: worker.name })),
    [remoteOllamaWorkers],
  );
  const canonicalStyleMedium = useMemo(
    () =>
      resolveCanonicalIdeogramMedium(state.style.medium) ??
      (state.style.artStyle?.trim() && !state.style.photo.trim() ? 'illustration' : 'photograph'),
    [state.style.artStyle, state.style.medium, state.style.photo],
  );

  const workflow = useMemo(() => buildIdeogramComfyWorkflow(state), [state]);
  const workflowJson = useMemo(() => JSON.stringify(workflow, null, 2), [workflow]);
  const promptJson = useMemo(() => serializeIdeogramWorkflowPrompt(state), [state]);
  const selectedElement = state.elements[selectedElementIndex] || null;
  const selectedPreset = IDEOGRAM4_QUALITY_PRESETS[state.qualityPreset];
  const canvasAspect = parseIdeogramAspectRatio(state.aspectRatio);
  const isGenerationRunning =
    generation.status === 'connecting' || generation.status === 'queued' || generation.status === 'executing';
  const canGenerate = Boolean(serverUrl && preflight?.ok && !isGenerationRunning);
  const offlineModeEnabled = settings.OFFLINE_MODE === 'true';
  const stepPercent = generation.maxStep > 0 ? Math.round((generation.step / generation.maxStep) * 100) : 0;
  const externalLoraSet = useMemo(() => new Set(externalLoras), [externalLoras]);
  const missingLoras = useMemo(
    () =>
      state.loras.filter(lora => {
        const name = lora.loraName.trim();
        return name && externalLoras.length > 0 && !externalLoraSet.has(name);
      }),
    [externalLoraSet, externalLoras.length, state.loras],
  );
  const favoriteHistoryEntries = useMemo(() => historyEntries.filter(entry => entry.favorite), [historyEntries]);
  const recentHistoryEntries = useMemo(() => historyEntries.filter(entry => !entry.favorite), [historyEntries]);
  const activeHistoryEntry = useMemo(
    () =>
      historyEntries.find(
        entry => entry.id === activeHistoryId || (!!generation.promptId && entry.promptId === generation.promptId),
      ) || null,
    [activeHistoryId, generation.promptId, historyEntries],
  );
  const suppressCanvasImageClickRef = useRef(false);

  const clearResultObjectUrls = useCallback(() => {
    objectUrlsRef.current.forEach(url => URL.revokeObjectURL(url));
    objectUrlsRef.current = [];
  }, []);

  const clearImportedImage = useCallback(() => {
    const objectUrl = importedImageUrlRef.current;
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    importedImageUrlRef.current = '';
    setImportedImage(null);
    setCanvasImage(current => (current?.source === 'imported' ? null : current));
    setLightboxImage(current => (current?.source === 'imported' && current.objectUrl === objectUrl ? null : current));
  }, []);

  const refreshLoras = useCallback(
    async (urlOverride?: string) => {
      const url = urlOverride || serverUrl;
      if (!url) return;
      setLoraStatus('loading');
      setLoraMessage('');
      try {
        const response = await apiClient.get('/api/comfy/external/loras', { params: { server_url: url } });
        const nextExternalLoras = Array.isArray(response.data?.externalLoras)
          ? response.data.externalLoras.map(String)
          : [];
        const nextToolkitLoras = Array.isArray(response.data?.toolkitLoras) ? response.data.toolkitLoras : [];
        setExternalLoras(nextExternalLoras);
        setExternalLoraSource(response.data?.externalSource || '');
        setToolkitLoras(nextToolkitLoras);
        if (typeof response.data?.loraDir === 'string') {
          setLoraDir(response.data.loraDir);
          setLoraDirDraft(response.data.loraDir);
        }
        setCopyToolkitPath(current => current || nextToolkitLoras[0]?.path || '');
        setLoraStatus('idle');
        setLoraMessage(
          nextExternalLoras.length > 0
            ? `${nextExternalLoras.length} external LoRAs found.`
            : 'No external LoRAs reported by ComfyUI.',
        );
      } catch (error: any) {
        setLoraStatus('error');
        setLoraMessage(error.response?.data?.error || 'Could not refresh external LoRAs.');
      }
    },
    [serverUrl],
  );

  const refreshWorkflowHistory = useCallback(async () => {
    setHistoryStatus('loading');
    setHistoryMessage('');
    try {
      const response = await apiClient.get('/api/workflows/ideogram/history');
      setHistoryEntries(Array.isArray(response.data?.entries) ? response.data.entries : []);
      setHistoryStatus('idle');
    } catch (error: any) {
      setHistoryStatus('error');
      setHistoryMessage(error.response?.data?.error || 'Could not load workflow history.');
    }
  }, []);

  const saveWorkflowHistoryEntry = useCallback(
    async ({
      stateSnapshot,
      workflowSnapshot,
      serverUrlSnapshot,
      promptId,
      images = [],
      status = 'completed',
    }: {
      stateSnapshot: IdeogramWorkflowState;
      workflowSnapshot: Record<string, unknown>;
      serverUrlSnapshot: string;
      promptId?: string;
      images?: ComfyImageRef[];
      status?: WorkflowHistoryEntry['status'];
    }) => {
      setHistoryStatus('saving');
      try {
        const response = await apiClient.post('/api/workflows/ideogram/history', {
          promptId,
          serverUrl: serverUrlSnapshot,
          state: stateSnapshot,
          workflow: workflowSnapshot,
          images,
          status,
        });
        const entries = Array.isArray(response.data?.entries) ? response.data.entries : [];
        setHistoryEntries(entries);
        if (response.data?.entry?.id) setActiveHistoryId(response.data.entry.id);
        setHistoryStatus('idle');
        return response.data?.entry as WorkflowHistoryEntry | undefined;
      } catch (error: any) {
        setHistoryStatus('error');
        setHistoryMessage(error.response?.data?.error || 'Could not save workflow history.');
        return undefined;
      }
    },
    [],
  );

  useEffect(() => {
    apiClient
      .get('/api/comfy/external/settings')
      .then(response => {
        const nextUrl = response.data?.serverUrl || '';
        setServerUrl(nextUrl || DEFAULT_EXTERNAL_COMFY_URL);
        setServerUrlDraft(nextUrl || DEFAULT_EXTERNAL_COMFY_URL);
        setLoraDir(response.data?.loraDir || '');
        setLoraDirDraft(response.data?.loraDir || '');
      })
      .catch(error => {
        setSettingsStatus('error');
        setSettingsMessage(error.response?.data?.error || 'Could not load external ComfyUI settings.');
      });
  }, []);

  useEffect(() => {
    void refreshWorkflowHistory();
  }, [refreshWorkflowHistory]);

  useEffect(() => {
    const interval = window.setInterval(() => setNowTick(Date.now()), 1000);
    return () => window.clearInterval(interval);
  }, []);

  useEffect(() => {
    return () => {
      activeGenerationRunIdRef.current += 1;
      generationAbortControllerRef.current?.abort();
      wsRef.current?.close();
      clearResultObjectUrls();
      if (importedImageUrlRef.current) URL.revokeObjectURL(importedImageUrlRef.current);
    };
  }, [clearResultObjectUrls]);

  const updateState = useCallback((updater: (current: IdeogramWorkflowState) => IdeogramWorkflowState) => {
    setState(current => updater(cloneIdeogramWorkflowState(current)));
  }, []);

  const saveServerUrl = useCallback(async () => {
    setSettingsStatus('saving');
    setSettingsMessage('');
    try {
      const response = await apiClient.post('/api/comfy/external/settings', {
        server_url: serverUrlDraft,
        lora_dir: loraDirDraft,
      });
      const nextUrl = response.data?.serverUrl || '';
      const nextLoraDir = response.data?.loraDir || '';
      setServerUrl(nextUrl || DEFAULT_EXTERNAL_COMFY_URL);
      setServerUrlDraft(nextUrl || DEFAULT_EXTERNAL_COMFY_URL);
      setLoraDir(nextLoraDir);
      setLoraDirDraft(nextLoraDir);
      setSettingsStatus('idle');
      setSettingsMessage('External ComfyUI settings saved.');
      setPreflight(null);
      void refreshLoras(nextUrl || DEFAULT_EXTERNAL_COMFY_URL);
    } catch (error: any) {
      setSettingsStatus('error');
      setSettingsMessage(error.response?.data?.error || 'Failed to save external ComfyUI settings.');
    }
  }, [loraDirDraft, refreshLoras, serverUrlDraft]);

  const runPreflight = useCallback(async () => {
    if (!serverUrl) {
      setPreflight({
        ok: false,
        serverUrl: '',
        connected: false,
        nodes: [],
        models: [],
        error: 'External ComfyUI URL is not configured.',
      });
      return;
    }
    setIsPreflighting(true);
    try {
      const [response] = await Promise.all([
        apiClient.post('/api/comfy/external/preflight', { server_url: serverUrl, state, workflow }),
        refreshLoras(serverUrl),
      ]);
      setPreflight(response.data);
    } catch (error: any) {
      setPreflight({
        ok: false,
        serverUrl,
        connected: false,
        nodes: [],
        models: [],
        error: error.response?.data?.error || 'External ComfyUI preflight failed.',
      });
    } finally {
      setIsPreflighting(false);
    }
  }, [refreshLoras, serverUrl, state, workflow]);

  useEffect(() => {
    if (!serverUrl || preflight) return;
    void runPreflight();
  }, [preflight, runPreflight, serverUrl]);

  const setStyleField = (field: keyof IdeogramWorkflowState['style'], value: string | string[]) => {
    updateState(current => {
      current.style = { ...current.style, [field]: value };
      return current;
    });
  };

  const setStyleMedium = (medium: string) => {
    const canonicalNext = resolveCanonicalIdeogramMedium(medium) ?? 'photograph';
    updateState(current => {
      const canonicalPrev =
        resolveCanonicalIdeogramMedium(current.style.medium) ??
        (current.style.artStyle?.trim() && !current.style.photo.trim() ? 'illustration' : 'photograph');
      const nextStyle = { ...current.style, medium: canonicalNext };
      if (canonicalNext === 'photograph' && canonicalPrev !== 'photograph') {
        if (!nextStyle.photo.trim() && nextStyle.artStyle?.trim()) {
          nextStyle.photo = nextStyle.artStyle;
        }
      } else if (canonicalNext !== 'photograph' && canonicalPrev === 'photograph') {
        if (!nextStyle.artStyle?.trim() && nextStyle.photo.trim()) {
          nextStyle.artStyle = nextStyle.photo;
        }
      }
      current.style = nextStyle;
      return current;
    });
  };

  const updateSelectedElement = (updater: (element: IdeogramWorkflowElement) => IdeogramWorkflowElement) => {
    if (lockedElementIndexes.has(selectedElementIndex)) return;
    updateState(current => {
      if (!current.elements[selectedElementIndex]) return current;
      current.elements[selectedElementIndex] = updater({ ...current.elements[selectedElementIndex] });
      return current;
    });
  };

  const addElement = (type: 'obj' | 'text', box?: NormalizedBox) => {
    updateState(current => {
      const added = addIdeogramWorkflowElement(current, type, box);
      setSelectedElementIndex(added.index);
      return added.state;
    });
    setActiveTool('select');
  };

  const deleteElementAt = useCallback(
    (targetIndex: number) => {
      if (lockedElementIndexes.has(targetIndex)) return;
      updateState(current => {
        if (!current.elements[targetIndex]) return current;
        current.elements.splice(targetIndex, 1);
        setSelectedElementIndex(index => {
          if (current.elements.length === 0) return 0;
          if (index === targetIndex) return Math.max(0, Math.min(index, current.elements.length - 1));
          if (index > targetIndex) return index - 1;
          return index;
        });
        return current;
      });
      setHiddenElementIndexes(prev => remapIndexSetOnRemove(prev, targetIndex));
      setLockedElementIndexes(prev => remapIndexSetOnRemove(prev, targetIndex));
    },
    [lockedElementIndexes, updateState],
  );

  const deleteSelectedElement = useCallback(() => {
    deleteElementAt(selectedElementIndex);
  }, [deleteElementAt, selectedElementIndex]);

  const duplicateElementAt = useCallback(
    (targetIndex: number) => {
      updateState(current => {
        if (!current.elements[targetIndex]) return current;
        const duplicated = duplicateIdeogramWorkflowElement(current, targetIndex);
        setSelectedElementIndex(duplicated.index);
        return duplicated.state;
      });
      const insertAt = targetIndex + 1;
      setHiddenElementIndexes(prev => remapIndexSetOnInsert(prev, insertAt));
      setLockedElementIndexes(prev => remapIndexSetOnInsert(prev, insertAt));
    },
    [updateState],
  );

  const moveElementAt = useCallback(
    (fromIndex: number, toIndex: number) => {
      if (fromIndex === toIndex || toIndex < 0 || toIndex >= state.elements.length) return;
      setState(current => moveIdeogramWorkflowElement(current, fromIndex, toIndex));
      setHiddenElementIndexes(prev => remapIndexSetOnMove(prev, fromIndex, toIndex));
      setLockedElementIndexes(prev => remapIndexSetOnMove(prev, fromIndex, toIndex));
      setSelectedElementIndex(current => {
        if (current === fromIndex) return toIndex;
        if (fromIndex < toIndex && current > fromIndex && current <= toIndex) return current - 1;
        if (fromIndex > toIndex && current >= toIndex && current < fromIndex) return current + 1;
        return current;
      });
    },
    [state.elements.length],
  );

  const toggleElementHidden = useCallback((targetIndex: number) => {
    setHiddenElementIndexes(prev => {
      const next = new Set(prev);
      if (next.has(targetIndex)) next.delete(targetIndex);
      else next.add(targetIndex);
      return next;
    });
  }, []);

  const toggleElementLocked = useCallback((targetIndex: number) => {
    setLockedElementIndexes(prev => {
      const next = new Set(prev);
      if (next.has(targetIndex)) next.delete(targetIndex);
      else next.add(targetIndex);
      return next;
    });
  }, []);

  const randomSeed = () => {
    updateState(current => {
      current.seed = Math.floor(Math.random() * 999999999999);
      return current;
    });
  };

  const addLora = () => {
    updateState(current => {
      current.loras = [
        ...(current.loras || []),
        {
          loraName: externalLoras[0] || '',
          strengthModel: 1,
          strengthClip: 1,
        },
      ];
      return current;
    });
    setPreflight(null);
  };

  const updateLora = (index: number, patch: Partial<IdeogramWorkflowLora>) => {
    updateState(current => {
      const loras = [...(current.loras || [])];
      while (loras.length <= index) {
        loras.push({ loraName: '', strengthModel: 1, strengthClip: 1 });
      }
      loras[index] = {
        loraName: loras[index]?.loraName || '',
        strengthModel: loras[index]?.strengthModel ?? 1,
        strengthClip: loras[index]?.strengthClip ?? 1,
        ...patch,
      };
      current.loras = loras;
      return current;
    });
    setPreflight(null);
  };

  const removeLora = (index: number) => {
    updateState(current => {
      current.loras = (current.loras || []).filter((_, loraIndex) => loraIndex !== index);
      return current;
    });
    setPreflight(null);
  };

  const copyToolkitLora = async () => {
    if (!copyToolkitPath) {
      setLoraStatus('error');
      setLoraMessage('Select a Toolkit LoRA to copy.');
      return;
    }
    setLoraStatus('copying');
    setLoraMessage('');
    try {
      const response = await apiClient.post('/api/comfy/external/loras/copy', {
        toolkitPath: copyToolkitPath,
        loraDir: loraDirDraft || loraDir,
      });
      const filename = response.data?.filename || filenameBase(copyToolkitPath);
      updateState(current => {
        const existing = (current.loras || []).some(lora => lora.loraName === filename);
        if (!existing) {
          current.loras = [
            ...(current.loras || []),
            {
              loraName: filename,
              strengthModel: 1,
              strengthClip: 1,
              toolkitPath: copyToolkitPath,
            },
          ];
        }
        return current;
      });
      setPreflight(null);
      setLoraStatus('idle');
      setLoraMessage(`${filename} copied to external ComfyUI.`);
      void refreshLoras(serverUrl);
    } catch (error: any) {
      setLoraStatus('error');
      setLoraMessage(error.response?.data?.error || 'Failed to copy Toolkit LoRA.');
    }
  };

  const exportJson = () => {
    const blob = new Blob([workflowJson], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${state.filenamePrefix || 'ideogram4_fp8_workflow'}.json`.replace(/[^\w.-]+/g, '_');
    link.click();
    URL.revokeObjectURL(url);
  };

  const copyText = async (value: string, message: string) => {
    await navigator.clipboard.writeText(value);
    setImportMessage(message);
  };

  const applyImportedWorkflow = (result: IdeogramImportResult, message: string) => {
    setState(result.state);
    setPreflight(null);
    setSelectedElementIndex(0);
    setHiddenElementIndexes(new Set());
    setLockedElementIndexes(new Set());
    setImportMessage(result.warnings.length > 0 ? `${message} Warnings: ${result.warnings.join(' ')}` : message);
  };

  const importWorkflowObject = (raw: unknown, message: string) => {
    const imported = parseIdeogramComfyWorkflow(raw);
    applyImportedWorkflow(imported, message);
  };

  const handleJsonFile = async (file: File) => {
    try {
      importWorkflowObject(JSON.parse(await file.text()), `Imported ${file.name}.`);
    } catch (error) {
      setImportMessage(error instanceof Error ? error.message : 'Failed to import workflow JSON.');
    } finally {
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleImageFile = (file: File) => {
    const objectUrl = URL.createObjectURL(file);
    const image = new window.Image();
    image.onload = () => {
      if (importedImageUrlRef.current) URL.revokeObjectURL(importedImageUrlRef.current);
      importedImageUrlRef.current = objectUrl;
      const aspectRatio = closestIdeogramAspectRatio(image.naturalWidth, image.naturalHeight);
      const imported: ImportedCanvasImage = {
        id: `imported:${objectUrl}`,
        filename: file.name,
        objectUrl,
        source: 'imported',
        width: image.naturalWidth,
        height: image.naturalHeight,
        aspectRatio,
      };
      setImportedImage(imported);
      setCanvasImage(imported);
      updateState(current => ({ ...current, aspectRatio }));
      if (imageInputRef.current) imageInputRef.current.value = '';
    };
    image.onerror = () => {
      URL.revokeObjectURL(objectUrl);
      setImportMessage('Could not import that image.');
      if (imageInputRef.current) imageInputRef.current.value = '';
    };
    image.src = objectUrl;
  };

  const extractCanvasPalette = useCallback(async () => {
    if (!canvasImage || isExtractingPalette) return;
    setIsExtractingPalette(true);
    setDeconstructMessage('');
    try {
      const img = await loadHtmlImage(canvasImage.objectUrl);
      const extraction = extractPaletteFromImage(img, 8);
      const colors = extraction.swatches.map(swatch => swatch.color);
      if (colors.length === 0) {
        setDeconstructMessage('No dominant colors could be extracted from the canvas image.');
        return;
      }
      setStyleField('colorPalette', colors);
      setDeconstructMessage(`Extracted ${colors.length} CIELAB palette colors from ${filenameBase(canvasImage.filename)}.`);
    } catch (error) {
      setDeconstructMessage(error instanceof Error ? error.message : 'Palette extraction failed.');
    } finally {
      setIsExtractingPalette(false);
    }
  }, [canvasImage, isExtractingPalette]);

  const deconstructCanvasImage = useCallback(async () => {
    if (!canvasImage || isDeconstructing) return;
    setIsDeconstructing(true);
    setDeconstructMessage('');
    try {
      const imageDataUrl = await objectUrlToJpegDataUrl(canvasImage.objectUrl, 1536);
      const response = await apiClient.post(
        '/api/workflows/ideogram/deconstruct',
        {
          imageDataUrl,
          provider: deconstructProvider,
          model: deconstructModel,
          remoteWorkerId: deconstructRemoteWorkerId,
        },
        { timeout: 0 },
      );
      if (!isRecord(response.data?.state)) {
        throw new Error('Deconstruct endpoint did not return a valid workflow state.');
      }
      const nextState = cloneIdeogramWorkflowState(response.data.state as IdeogramWorkflowState);
      if (nextState.style.colorPalette.length === 0) {
        try {
          const img = await loadHtmlImage(canvasImage.objectUrl);
          const extraction = extractPaletteFromImage(img, 8);
          if (extraction.swatches.length > 0) {
            nextState.style.colorPalette = extraction.swatches.map(swatch => swatch.color);
          }
        } catch {
          // Non-fatal fallback
        }
      }
      setState(nextState);
      setPreflight(null);
      setSelectedElementIndex(0);
      setHiddenElementIndexes(new Set());
      setLockedElementIndexes(new Set());
      setDeconstructMessage(
        `Deconstructed ${nextState.elements.length} region${nextState.elements.length === 1 ? '' : 's'} with ${response.data?.model || deconstructModel}.`,
      );
    } catch (error: any) {
      setDeconstructMessage(
        error?.response?.data?.error || (error instanceof Error ? error.message : 'Auto deconstruction failed.'),
      );
    } finally {
      setIsDeconstructing(false);
    }
  }, [canvasImage, deconstructModel, deconstructProvider, deconstructRemoteWorkerId, isDeconstructing]);

  const fetchResultImages = useCallback(
    async (images: ComfyImageRef[], serverUrlOverride?: string) => {
      const imageServerUrl = serverUrlOverride || serverUrl;
      setCanvasImage(current => (current?.source === 'result' ? null : current));
      setLightboxImage(current => (current?.source === 'result' ? null : current));
      clearResultObjectUrls();
      const loaded: ResultImage[] = [];
      for (const image of images) {
        const response = await apiClient.get('/api/comfy/external/view', {
          responseType: 'blob',
          params: {
            server_url: imageServerUrl,
            filename: image.filename,
            subfolder: image.subfolder,
            type: image.type,
          },
        });
        const objectUrl = URL.createObjectURL(response.data as Blob);
        objectUrlsRef.current.push(objectUrl);
        loaded.push({
          ...image,
          id: `${image.type}:${image.subfolder}:${image.filename}`,
          objectUrl,
          source: 'result',
        });
      }
      setResults(loaded);
      if (loaded[0]) {
        setCanvasImage(loaded[0]);
      }
    },
    [clearResultObjectUrls, serverUrl],
  );

  const importHistory = useCallback(
    async (promptId: string, options: { applyWorkflow?: boolean; quietNotFound?: boolean } = {}) => {
      try {
        const response = await apiClient.post('/api/comfy/external/import', { server_url: serverUrl, promptId });
        if (options.applyWorkflow) {
          applyImportedWorkflow(response.data, `Imported ComfyUI history ${promptId}.`);
        }
        if (Array.isArray(response.data?.images) && response.data.images.length > 0) {
          await fetchResultImages(response.data.images);
        }
        if (options.applyWorkflow && isRecord(response.data?.state)) {
          await saveWorkflowHistoryEntry({
            stateSnapshot: response.data.state as IdeogramWorkflowState,
            workflowSnapshot: isRecord(response.data?.workflow)
              ? response.data.workflow
              : buildIdeogramComfyWorkflow(response.data.state),
            serverUrlSnapshot: serverUrl,
            promptId,
            images: Array.isArray(response.data?.images) ? response.data.images : [],
            status: 'imported',
          });
        }
        return response.data;
      } catch (error: any) {
        if (!options.quietNotFound || error.response?.status !== 404) {
          setImportMessage(error.response?.data?.error || 'Failed to import ComfyUI history.');
        }
        throw error;
      }
    },
    [fetchResultImages, saveWorkflowHistoryEntry, serverUrl],
  );

  const pollHistoryUntilComplete = useCallback(
    async (
      promptId: string,
      snapshot: {
        stateSnapshot: IdeogramWorkflowState;
        workflowSnapshot: Record<string, unknown>;
        serverUrlSnapshot: string;
      },
      runId: number,
      signal: AbortSignal,
    ) => {
      for (let attempt = 0; attempt < 240; attempt += 1) {
        if (signal.aborted || activeGenerationRunIdRef.current !== runId) return;
        try {
          const result = await importHistory(promptId, { quietNotFound: true });
          if (signal.aborted || activeGenerationRunIdRef.current !== runId) return;
          const images = Array.isArray(result?.images) ? result.images : [];
          const status = isRecord(result?.status) ? result.status : {};
          if (status.status_str === 'error') {
            await saveWorkflowHistoryEntry({
              ...snapshot,
              promptId,
              images,
              status: 'error',
            });
            if (signal.aborted || activeGenerationRunIdRef.current !== runId) return;
            setGeneration(current => ({
              ...current,
              status: 'error',
              error: 'ComfyUI prompt failed.',
              message: 'ComfyUI prompt failed.',
            }));
            return;
          }
          if (images.length > 0) {
            await saveWorkflowHistoryEntry({
              ...snapshot,
              promptId,
              images,
              status: 'completed',
            });
            if (signal.aborted || activeGenerationRunIdRef.current !== runId) return;
            setGeneration(current => ({
              ...current,
              status: 'completed',
              step: current.maxStep || current.step,
              message: 'Generation completed.',
            }));
            return;
          }
        } catch (error: any) {
          if (signal.aborted || activeGenerationRunIdRef.current !== runId) return;
          if (error.response?.status !== 404) {
            setGeneration(current => ({
              ...current,
              status: 'error',
              error: error.response?.data?.error || 'Could not read ComfyUI history.',
              message: 'Could not read ComfyUI history.',
            }));
            return;
          }
        }
        await abortableDelay(1500, signal);
      }
      if (signal.aborted || activeGenerationRunIdRef.current !== runId) return;
      await saveWorkflowHistoryEntry({
        ...snapshot,
        promptId,
        images: [],
        status: 'error',
      });
      if (signal.aborted || activeGenerationRunIdRef.current !== runId) return;
      setGeneration(current => ({
        ...current,
        status: 'error',
        error: 'Timed out waiting for ComfyUI history outputs.',
        message: 'Timed out waiting for ComfyUI history outputs.',
      }));
    },
    [importHistory, saveWorkflowHistoryEntry],
  );

  const connectProgressSocket = useCallback(
    (clientId: string, runId: number) =>
      new Promise<void>(resolve => {
        if (!serverUrl || activeGenerationRunIdRef.current !== runId) {
          resolve();
          return;
        }
        if (offlineModeEnabled && !clientUrlLooksLocalPrivate(serverUrl)) {
          resolve();
          return;
        }
        try {
          wsRef.current?.close();
          const socket = new WebSocket(normalizedWsUrl(serverUrl, clientId));
          wsRef.current = socket;
          const fallback = window.setTimeout(resolve, 1200);
          socket.onopen = () => {
            window.clearTimeout(fallback);
            resolve();
          };
          socket.onerror = () => {
            window.clearTimeout(fallback);
            resolve();
          };
          socket.onmessage = event => {
            if (activeGenerationRunIdRef.current !== runId) return;
            try {
              const payload = JSON.parse(event.data);
              const type = payload?.type;
              const data = payload?.data || {};
              if (type === 'status') {
                const remaining = data?.status?.exec_info?.queue_remaining;
                setGeneration(current => ({
                  ...current,
                  queuePosition: typeof remaining === 'number' ? String(remaining) : current.queuePosition,
                }));
              }
              if (type === 'progress') {
                setGeneration(current => ({
                  ...current,
                  status: 'executing',
                  step: Number(data.value || current.step || 0),
                  maxStep: Number(data.max || current.maxStep || 0),
                  message: 'Generating image',
                }));
              }
              if (type === 'executing') {
                setGeneration(current => ({
                  ...current,
                  status: data.node ? 'executing' : current.status,
                  executingNode: data.node ? String(data.node) : current.executingNode,
                  message: data.node ? `Executing node ${data.node}` : current.message,
                }));
              }
              if (type === 'execution_error') {
                setGeneration(current => ({
                  ...current,
                  status: 'error',
                  error: data?.exception_message || 'ComfyUI execution failed.',
                  message: 'ComfyUI execution failed.',
                }));
              }
            } catch {
              // Ignore non-JSON socket frames.
            }
          };
        } catch {
          resolve();
        }
      }),
    [offlineModeEnabled, serverUrl],
  );

  const generate = useCallback(async () => {
    if (!serverUrl) {
      setSettingsMessage('External ComfyUI URL is required.');
      return;
    }
    activeGenerationRunIdRef.current += 1;
    const runId = activeGenerationRunIdRef.current;
    generationAbortControllerRef.current?.abort();
    const abortController = new AbortController();
    generationAbortControllerRef.current = abortController;

    const clientId = crypto.randomUUID();
    const stateSnapshot = cloneIdeogramWorkflowState(state);
    const workflowSnapshot = buildIdeogramComfyWorkflow(stateSnapshot);
    const serverUrlSnapshot = serverUrl;
    setCanvasImage(current => (current?.source === 'result' ? null : current));
    setLightboxImage(current => (current?.source === 'result' ? null : current));
    clearResultObjectUrls();
    setResults([]);
    setGeneration({
      ...EMPTY_GENERATION,
      status: 'connecting',
      clientId,
      elapsedStart: Date.now(),
      message: 'Connecting to ComfyUI progress stream',
    });
    await connectProgressSocket(clientId, runId);
    if (abortController.signal.aborted || activeGenerationRunIdRef.current !== runId) return;
    try {
      const response = await apiClient.post('/api/comfy/external/prompt', {
        server_url: serverUrlSnapshot,
        state: stateSnapshot,
        workflow: workflowSnapshot,
        clientId,
      });
      if (abortController.signal.aborted || activeGenerationRunIdRef.current !== runId) return;
      const promptId = response.data?.promptId || '';
      await saveWorkflowHistoryEntry({
        stateSnapshot,
        workflowSnapshot,
        serverUrlSnapshot,
        promptId,
        images: [],
        status: 'queued',
      });
      if (abortController.signal.aborted || activeGenerationRunIdRef.current !== runId) return;
      setGeneration(current => ({
        ...current,
        status: 'queued',
        promptId,
        queuePosition: response.data?.queueNumber == null ? current.queuePosition : String(response.data.queueNumber),
        message: 'Queued in ComfyUI',
      }));
      void pollHistoryUntilComplete(
        promptId,
        { stateSnapshot, workflowSnapshot, serverUrlSnapshot },
        runId,
        abortController.signal,
      );
    } catch (error: any) {
      if (abortController.signal.aborted || activeGenerationRunIdRef.current !== runId) return;
      const preflightResult = error.response?.data?.preflight;
      if (preflightResult) setPreflight(preflightResult);
      setGeneration(current => ({
        ...current,
        status: 'error',
        error: error.response?.data?.error || 'Failed to queue ComfyUI prompt.',
        message: 'Failed to queue prompt.',
      }));
    }
  }, [
    clearResultObjectUrls,
    connectProgressSocket,
    pollHistoryUntilComplete,
    saveWorkflowHistoryEntry,
    serverUrl,
    state,
  ]);

  const cancelGeneration = useCallback(async () => {
    activeGenerationRunIdRef.current += 1;
    generationAbortControllerRef.current?.abort();
    wsRef.current?.close();
    const promptId = generation.promptId;
    const stateSnapshot = activeHistoryEntry?.state
      ? cloneIdeogramWorkflowState(activeHistoryEntry.state)
      : cloneIdeogramWorkflowState(state);
    const workflowSnapshot = isRecord(activeHistoryEntry?.workflow)
      ? activeHistoryEntry.workflow
      : buildIdeogramComfyWorkflow(stateSnapshot);
    const serverUrlSnapshot = activeHistoryEntry?.serverUrl || serverUrl;
    const images = activeHistoryEntry?.images || [];
    try {
      await apiClient.post('/api/comfy/external/interrupt', { server_url: serverUrl });
    } catch {
      // Ignore interrupt failures; the UI still exits the local wait state.
    }
    if (promptId) {
      await saveWorkflowHistoryEntry({
        stateSnapshot,
        workflowSnapshot,
        serverUrlSnapshot,
        promptId,
        images,
        status: 'canceled',
      });
    }
    setGeneration(current => ({
      ...current,
      status: 'canceled',
      message: 'Generation canceled.',
    }));
  }, [activeHistoryEntry, generation.promptId, saveWorkflowHistoryEntry, serverUrl, state]);

  const loadWorkflowHistoryEntry = useCallback(
    async (entry: WorkflowHistoryEntry) => {
      const restoredState = cloneIdeogramWorkflowState(entry.state);
      setState(restoredState);
      setPreflight(null);
      setSelectedElementIndex(0);
      setActiveHistoryId(entry.id);
      setActiveTab('preview');
      setHistoryOpen(false);
      if (entry.serverUrl) {
        setServerUrl(entry.serverUrl);
        setServerUrlDraft(entry.serverUrl);
      }
      setGeneration({
        ...EMPTY_GENERATION,
        status:
          entry.status === 'error'
            ? 'error'
            : entry.status === 'queued'
              ? 'queued'
              : entry.status === 'canceled'
                ? 'canceled'
                : 'completed',
        promptId: entry.promptId,
        clientId: '',
        queuePosition: '-',
        executingNode: '-',
        step: entry.steps,
        maxStep: entry.steps,
        message:
          entry.status === 'queued'
            ? 'Loaded queued workflow.'
            : entry.status === 'canceled'
              ? 'Loaded canceled generation.'
              : 'Loaded workflow history.',
        error: entry.status === 'error' ? 'This saved generation ended with an error.' : '',
      });
      if (entry.images.length > 0) {
        try {
          await fetchResultImages(entry.images, entry.serverUrl || serverUrl);
        } catch (error: any) {
          setHistoryMessage(
            error.response?.data?.error || 'Workflow loaded, but its saved result image could not be restored.',
          );
        }
      } else {
        setCanvasImage(current => (current?.source === 'result' ? null : current));
        setLightboxImage(current => (current?.source === 'result' ? null : current));
        clearResultObjectUrls();
        setResults([]);
      }
    },
    [clearResultObjectUrls, fetchResultImages, serverUrl],
  );

  const toggleHistoryFavorite = useCallback(async (entry: WorkflowHistoryEntry) => {
    setHistoryStatus('saving');
    setHistoryMessage('');
    try {
      const response = await apiClient.patch('/api/workflows/ideogram/history', {
        id: entry.id,
        favorite: !entry.favorite,
      });
      setHistoryEntries(Array.isArray(response.data?.entries) ? response.data.entries : []);
      setHistoryStatus('idle');
    } catch (error: any) {
      setHistoryStatus('error');
      setHistoryMessage(error.response?.data?.error || 'Could not update favorite.');
    }
  }, []);

  const deleteWorkflowHistoryEntry = useCallback(
    async (entry: WorkflowHistoryEntry) => {
      setHistoryStatus('saving');
      setHistoryMessage('');
      try {
        const response = await apiClient.delete('/api/workflows/ideogram/history', { params: { id: entry.id } });
        setHistoryEntries(Array.isArray(response.data?.entries) ? response.data.entries : []);
        if (activeHistoryId === entry.id) setActiveHistoryId('');
        setHistoryStatus('idle');
      } catch (error: any) {
        setHistoryStatus('error');
        setHistoryMessage(error.response?.data?.error || 'Could not delete history entry.');
      }
    },
    [activeHistoryId],
  );

  const onCanvasPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    if (activeTool !== 'object' && activeTool !== 'text') return;
    if (event.button !== 0) return;
    event.preventDefault();
    event.stopPropagation();

    const canvas = event.currentTarget;
    const rect = canvas.getBoundingClientRect();
    const pointerId = event.pointerId;
    const drawType: 'obj' | 'text' = activeTool === 'text' ? 'text' : 'obj';
    const startX = clampNormRange(((event.clientX - rect.left) / rect.width) * 1000, 0, 1000);
    const startY = clampNormRange(((event.clientY - rect.top) / rect.height) * 1000, 0, 1000);

    canvas.setPointerCapture(pointerId);
    let latestBox: NormalizedBox | null = null;

    const onMove = (moveEvent: PointerEvent) => {
      const curX = clampNormRange(((moveEvent.clientX - rect.left) / rect.width) * 1000, 0, 1000);
      const curY = clampNormRange(((moveEvent.clientY - rect.top) / rect.height) * 1000, 0, 1000);
      const x1 = Math.round(Math.min(startX, curX));
      const y1 = Math.round(Math.min(startY, curY));
      const x2 = Math.round(Math.max(startX, curX));
      const y2 = Math.round(Math.max(startY, curY));
      if (x2 - x1 >= MIN_BOX_SPAN && y2 - y1 >= MIN_BOX_SPAN) {
        latestBox = { y1, x1, y2, x2 };
        setDraftDrawBox(latestBox);
      } else {
        latestBox = null;
        setDraftDrawBox(null);
      }
    };

    const finishDraw = () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', finishDraw);
      window.removeEventListener('pointercancel', finishDraw);
      if (canvas.hasPointerCapture(pointerId)) {
        canvas.releasePointerCapture(pointerId);
      }
      setDraftDrawBox(null);

      const fallbackBox: NormalizedBox =
        drawType === 'text'
          ? {
              y1: Math.round(clampNormRange(startY - 60, 0, 900)),
              x1: Math.round(clampNormRange(startX - 180, 0, 640)),
              y2: Math.round(clampNormRange(startY + 40, 100, 1000)),
              x2: Math.round(clampNormRange(startX + 180, 360, 1000)),
            }
          : {
              y1: Math.round(clampNormRange(startY - 100, 0, 740)),
              x1: Math.round(clampNormRange(startX - 140, 0, 720)),
              y2: Math.round(clampNormRange(startY + 160, 260, 1000)),
              x2: Math.round(clampNormRange(startX + 140, 280, 1000)),
            };
      addElement(drawType, latestBox ?? fallbackBox);
    };

    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', finishDraw, { once: true });
    window.addEventListener('pointercancel', finishDraw, { once: true });
  };

  const nudgeSelectedElement = useCallback(
    (dx: number, dy: number) => {
      const element = state.elements[selectedElementIndex];
      if (!element || lockedElementIndexes.has(selectedElementIndex)) return;
      const [y1, x1, y2, x2] = element.bbox;
      const spanX = x2 - x1;
      const spanY = y2 - y1;
      const nextX1 = Math.max(0, Math.min(1000 - spanX, x1 + dx));
      const nextY1 = Math.max(0, Math.min(1000 - spanY, y1 + dy));
      setState(current =>
        updateIdeogramWorkflowElementBox(current, selectedElementIndex, {
          y1: nextY1,
          x1: nextX1,
          y2: nextY1 + spanY,
          x2: nextX1 + spanX,
        }),
      );
    },
    [lockedElementIndexes, selectedElementIndex, state.elements],
  );

  const handleCanvasWheel = useCallback((event: WheelEvent) => {
    if (event.deltaY === 0) return;
    event.preventDefault();
    event.stopPropagation();
    const direction = event.deltaY < 0 ? 1 : -1;
    const increment = event.shiftKey ? 0.04 : 0.08;
    setZoom(value => clampZoom(value + direction * increment));
  }, []);

  const startCanvasPan = useCallback(
    (event: React.PointerEvent<HTMLDivElement>) => {
      if (event.button !== 0 && event.button !== 1) return;
      if (activeTool === 'object' || activeTool === 'text') return;

      const target = event.target as HTMLElement | null;
      if (target?.closest('[data-canvas-ui="true"], [data-canvas-footer="true"], [data-box-node="true"]')) return;

      const viewport = event.currentTarget;
      const startX = event.clientX;
      const startY = event.clientY;
      const startPan = canvasPan;
      const pointerId = event.pointerId;
      let didMove = false;

      viewport.setPointerCapture(pointerId);
      setIsCanvasPanning(true);

      const onMove = (moveEvent: PointerEvent) => {
        const dx = moveEvent.clientX - startX;
        const dy = moveEvent.clientY - startY;
        if (!didMove && Math.hypot(dx, dy) > 3) {
          didMove = true;
          suppressCanvasImageClickRef.current = true;
        }
        if (didMove) {
          moveEvent.preventDefault();
          setCanvasPan({ x: startPan.x + dx, y: startPan.y + dy });
        }
      };

      const finishPan = () => {
        setIsCanvasPanning(false);
        window.removeEventListener('pointermove', onMove);
        window.removeEventListener('pointerup', finishPan);
        window.removeEventListener('pointercancel', finishPan);
        if (viewport.hasPointerCapture(pointerId)) {
          viewport.releasePointerCapture(pointerId);
        }
        if (didMove) {
          window.setTimeout(() => {
            suppressCanvasImageClickRef.current = false;
          }, 0);
        }
      };

      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', finishPan, { once: true });
      window.addEventListener('pointercancel', finishPan, { once: true });
    },
    [activeTool, canvasPan],
  );

  useEffect(() => {
    const viewport = canvasViewportRef.current;
    if (!viewport) return;
    viewport.addEventListener('wheel', handleCanvasWheel, { passive: false });
    return () => viewport.removeEventListener('wheel', handleCanvasWheel);
  }, [handleCanvasWheel]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      const tagName = target?.tagName;
      const isTyping = tagName === 'INPUT' || tagName === 'TEXTAREA' || target?.isContentEditable;
      if (lightboxImage) return;
      if (isTyping) return;
      if (event.key === 'Delete' || event.key === 'Backspace') {
        if (!state.elements[selectedElementIndex]) return;
        event.preventDefault();
        deleteSelectedElement();
        return;
      }
      const isArrowKey =
        event.key === 'ArrowLeft' || event.key === 'ArrowRight' || event.key === 'ArrowUp' || event.key === 'ArrowDown';
      if (!isArrowKey) return;
      event.preventDefault();
      const step = event.shiftKey ? 20 : 5;
      const dx = event.key === 'ArrowLeft' ? -step : event.key === 'ArrowRight' ? step : 0;
      const dy = event.key === 'ArrowUp' ? -step : event.key === 'ArrowDown' ? step : 0;
      nudgeSelectedElement(dx, dy);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [deleteSelectedElement, lightboxImage, nudgeSelectedElement, selectedElementIndex, state.elements]);

  useEffect(() => {
    if (!lightboxImage) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setLightboxImage(null);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [lightboxImage]);

  useEffect(() => {
    if (!historyOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setHistoryOpen(false);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [historyOpen]);

  const startBoxDrag = (event: React.PointerEvent<HTMLElement>, elementIndex: number, mode: BoxDragMode) => {
    event.preventDefault();
    event.stopPropagation();
    const canvas = event.currentTarget.closest('[data-composition-canvas="true"]') as HTMLDivElement | null;
    const startElement = state.elements[elementIndex];
    if (!canvas || !startElement) return;
    setSelectedElementIndex(elementIndex);
    if (lockedElementIndexes.has(elementIndex)) return;
    const canvasRect = canvas.getBoundingClientRect();
    const startX = event.clientX;
    const startY = event.clientY;
    const [y1, x1, y2, x2] = startElement.bbox;
    const pointerId = event.pointerId;
    const captureTarget = event.currentTarget;
    const startWidth = x2 - x1;
    const startHeight = y2 - y1;
    captureTarget.setPointerCapture(pointerId);

    const onMove = (moveEvent: PointerEvent) => {
      const dx = ((moveEvent.clientX - startX) / canvasRect.width) * 1000;
      const dy = ((moveEvent.clientY - startY) / canvasRect.height) * 1000;
      if (mode === 'move') {
        const nextX1 = clampNormRange(x1 + dx, 0, 1000 - startWidth);
        const nextY1 = clampNormRange(y1 + dy, 0, 1000 - startHeight);
        setState(current =>
          updateIdeogramWorkflowElementBox(current, elementIndex, {
            y1: nextY1,
            x1: nextX1,
            y2: nextY1 + startHeight,
            x2: nextX1 + startWidth,
          }),
        );
        return;
      }

      const resizeDirection = mode.replace('resize-', '');
      const resizingNorth = resizeDirection.includes('n');
      const resizingEast = resizeDirection.includes('e');
      const resizingSouth = resizeDirection.includes('s');
      const resizingWest = resizeDirection.includes('w');
      const nextBox = {
        y1: resizingNorth ? clampNormRange(y1 + dy, 0, y2 - MIN_BOX_SPAN) : y1,
        x1: resizingWest ? clampNormRange(x1 + dx, 0, x2 - MIN_BOX_SPAN) : x1,
        y2: resizingSouth ? clampNormRange(y2 + dy, y1 + MIN_BOX_SPAN, 1000) : y2,
        x2: resizingEast ? clampNormRange(x2 + dx, x1 + MIN_BOX_SPAN, 1000) : x2,
      };
      setState(current => updateIdeogramWorkflowElementBox(current, elementIndex, nextBox));
    };

    const finishDrag = () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', finishDrag);
      window.removeEventListener('pointercancel', finishDrag);
      if (captureTarget.hasPointerCapture(pointerId)) {
        captureTarget.releasePointerCapture(pointerId);
      }
    };

    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', finishDrag, { once: true });
    window.addEventListener('pointercancel', finishDrag, { once: true });
  };

  const renderHistoryEntry = (entry: WorkflowHistoryEntry) => {
    const thumbnailUrl = historyImageUrl(entry);
    const active = activeHistoryId === entry.id || (!!generation.promptId && generation.promptId === entry.promptId);
    return (
      <article
        key={entry.id}
        className={classNames(
          'overflow-hidden rounded-md border bg-gray-950 transition-colors',
          active
            ? 'border-brand-800 shadow-[0_0_0_1px_rgb(var(--brand-400)/0.16)]'
            : 'border-gray-800 hover:border-gray-700',
        )}
      >
        <div className="grid grid-cols-[5.25rem_1fr] gap-3 p-2.5">
          <div className="relative flex aspect-square items-center justify-center overflow-hidden rounded-md border border-gray-800 bg-gray-950">
            {thumbnailUrl ? (
              <img src={thumbnailUrl} alt={entry.title} className="h-full w-full object-contain" />
            ) : (
              <Sparkles className="h-5 w-5 text-gray-600" />
            )}
            <span
              className={classNames(
                'absolute bottom-1 left-1 rounded-md border px-1.5 py-0.5 text-[10px] font-semibold',
                entry.status === 'completed'
                  ? 'border-emerald-900 bg-emerald-950/80 text-emerald-200'
                  : entry.status === 'error'
                    ? 'border-rose-900 bg-rose-950/80 text-rose-200'
                    : entry.status === 'canceled'
                      ? 'border-amber-900 bg-amber-950/75 text-amber-200'
                      : 'border-gray-700 bg-gray-950/85 text-gray-300',
              )}
            >
              {historyStatusLabel(entry.status)}
            </span>
          </div>
          <div className="min-w-0">
            <div className="flex items-start gap-2">
              <button
                type="button"
                onClick={() => void toggleHistoryFavorite(entry)}
                title={entry.favorite ? 'Remove favorite' : 'Favorite workflow'}
                className={classNames(
                  'mt-0.5 flex h-7 w-7 flex-none items-center justify-center rounded-md border transition-colors',
                  entry.favorite
                    ? 'border-amber-700 bg-amber-950/35 text-amber-200'
                    : 'border-gray-800 bg-gray-950 text-gray-500 hover:border-gray-700 hover:text-gray-200',
                )}
              >
                <Star className={classNames('h-4 w-4', entry.favorite ? 'fill-current' : '')} />
              </button>
              <div className="min-w-0 flex-1">
                <h3 className="line-clamp-2 text-sm font-semibold leading-5 text-gray-100">{entry.title}</h3>
                <div className="mt-1 text-xs text-gray-500">{formatHistoryDate(entry.updatedAt)}</div>
              </div>
            </div>
            <div className="mt-2 grid grid-cols-3 gap-1 text-[11px] text-gray-500">
              <span className="truncate rounded-md border border-gray-900 bg-gray-950 px-1.5 py-1">
                {entry.aspectRatio.split(' ')[0]}
              </span>
              <span className="truncate rounded-md border border-gray-900 bg-gray-950 px-1.5 py-1">
                {entry.steps} steps
              </span>
              <span className="truncate rounded-md border border-gray-900 bg-gray-950 px-1.5 py-1">
                CFG {entry.cfg}
              </span>
            </div>
            {entry.promptId ? (
              <div className="mt-2 truncate font-mono text-[11px] text-gray-600">{entry.promptId}</div>
            ) : null}
            <div className="mt-3 flex gap-2">
              <ActionButton onClick={() => void loadWorkflowHistoryEntry(entry)} tone={active ? 'cyan' : 'neutral'}>
                <History className="h-4 w-4" />
                Load
              </ActionButton>
              <IconButton title="Delete history entry" danger onClick={() => void deleteWorkflowHistoryEntry(entry)}>
                <Trash2 className="h-4 w-4" />
              </IconButton>
            </div>
          </div>
        </div>
      </article>
    );
  };

  const renderGenerationProgressPanel = () => (
    <section className="rounded-md border border-gray-800 bg-gray-950 p-3">
      <div className="mb-3 flex items-center justify-between">
        <h2 className="text-sm font-semibold text-gray-100">Generation Progress</h2>
        <StatusBadge
          status={generationBadgeStatus(generation.status)}
          label={generationStatusLabel(generation.status)}
        />
      </div>
      <div className="grid grid-cols-[7rem_1fr] gap-y-3 text-xs">
        <span className="text-gray-500">Prompt ID</span>
        <span className="truncate text-gray-300">{generation.promptId || '-'}</span>
        <span className="text-gray-500">Queue</span>
        <span className="text-gray-300">{generation.queuePosition}</span>
        <span className="text-gray-500">Executing</span>
        <span className="truncate text-gray-300">{generation.executingNode}</span>
        <span className="text-gray-500">Step</span>
        <span className="text-gray-300">{generation.maxStep ? `${generation.step} / ${generation.maxStep}` : '-'}</span>
        <span className="text-gray-500">Elapsed</span>
        <span className="text-gray-300">{formatElapsed(generation.elapsedStart, nowTick)}</span>
      </div>
      <ProgressBar
        value={stepPercent}
        className="mt-4"
        tone={generation.status === 'error' ? 'danger' : generation.status === 'completed' ? 'success' : 'info'}
      />
      <div className="mt-3 text-xs text-gray-400">{generation.error || generation.message}</div>
      {isGenerationRunning && (
        <div className="mt-4 flex justify-end">
          <ActionButton tone="rose" onClick={cancelGeneration}>
            <X className="h-4 w-4" />
            Cancel
          </ActionButton>
        </div>
      )}
    </section>
  );

  return (
    <>
      <TopBar className="ideogram-topbar">
        <div className="flex w-full min-w-0 flex-none items-center gap-3">
          <h1 className="truncate text-lg font-semibold text-gray-100">Ideogram Workflow Builder</h1>
          <button
            type="button"
            onClick={() => {
              if (serverUrl) {
                void runPreflight();
              } else {
                setActiveTab('comfy');
              }
            }}
            disabled={isPreflighting}
            title={serverUrl ? `External ComfyUI: ${serverUrl}` : 'Configure external ComfyUI'}
            className={classNames(
              'hidden min-w-0 items-center gap-2 rounded-md border px-2.5 py-1 text-xs transition-colors disabled:cursor-wait disabled:opacity-70 lg:inline-flex',
              preflight?.ok
                ? 'border-emerald-700/50 bg-emerald-950/25 text-emerald-200'
                : serverUrl
                  ? 'border-amber-700/50 bg-amber-950/20 text-amber-200'
                  : 'border-gray-800 bg-transparent text-gray-400 hover:border-gray-700 hover:text-gray-200',
            )}
          >
            {isPreflighting ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <span className={classNames('h-2 w-2 rounded-full', preflight?.ok ? 'bg-emerald-400' : 'bg-amber-300')} />
            )}
            <span>
              {isPreflighting
                ? 'Checking Comfy'
                : preflight?.ok
                  ? 'Comfy ready'
                  : serverUrl
                    ? 'Check Comfy'
                    : 'Set Comfy URL'}
            </span>
          </button>
        </div>

        <input
          ref={fileInputRef}
          type="file"
          accept=".json,application/json"
          className="hidden"
          onChange={event => {
            const file = event.target.files?.[0];
            if (file) void handleJsonFile(file);
          }}
        />

        <input
          ref={imageInputRef}
          type="file"
          accept="image/*"
          className="hidden"
          onChange={event => {
            const file = event.target.files?.[0];
            if (file) handleImageFile(file);
          }}
        />

        <div className="flex flex-wrap items-center gap-2">
          <ActionButton onClick={() => imageInputRef.current?.click()}>
            <ImageIcon className="h-4 w-4" />
            <span>Import Image</span>
          </ActionButton>
          <ActionButton onClick={() => historyInputRef.current?.focus()}>
            <History className="h-4 w-4" />
            <span>Import History</span>
          </ActionButton>
          <ActionButton onClick={() => setHistoryOpen(true)}>
            <History className="h-4 w-4" />
            <span>Generation History</span>
          </ActionButton>
          <ActionButton onClick={exportJson}>
            <Code2 className="h-4 w-4" />
            <span>Export JSON</span>
          </ActionButton>
          <ActionButton onClick={generate} disabled={!canGenerate}>
            <Send className="h-4 w-4" />
            <span>Send to Comfy</span>
          </ActionButton>
          <ActionButton
            onClick={isGenerationRunning ? cancelGeneration : generate}
            disabled={!isGenerationRunning && !canGenerate}
            tone={isGenerationRunning ? 'rose' : 'cyan'}
          >
            {isGenerationRunning ? <X className="h-4 w-4" /> : <Sparkles className="h-4 w-4" />}
            {isGenerationRunning ? 'Cancel' : 'Generate'}
          </ActionButton>
        </div>
      </TopBar>

      <MainContent className="ideogram-content">
        <div className="ideogram-workspace">
          <aside className="operator-panel flex min-h-0 flex-col overflow-hidden">
            <div className="operator-panel-header">
              <span>Prompt Structure</span>
              <button
                type="button"
                onClick={() => {
                  setState(cloneIdeogramWorkflowState(DEFAULT_IDEOGRAM_WORKFLOW_STATE));
                  setPreflight(null);
                }}
                className="text-xs text-gray-400 hover:text-gray-100"
              >
                Reset
              </button>
            </div>
            <div className="operator-scrollbar-none min-h-0 flex-1 space-y-4 overflow-y-auto p-3">
              <Field label="Global Prompt" detail={`${state.highLevelDescription.length} chars`}>
                <textarea
                  value={state.highLevelDescription}
                  onChange={event => updateState(current => ({ ...current, highLevelDescription: event.target.value }))}
                  rows={3}
                  className="w-full resize-none rounded-md border border-gray-800 bg-gray-950 px-3 py-2 text-sm leading-5 text-gray-100 outline-none placeholder:text-gray-600 focus:border-brand-700"
                />
              </Field>

              <Field label="Style / Aesthetic">
                <TextInput value={state.style.aesthetics} onChange={value => setStyleField('aesthetics', value)} />
              </Field>
              <Field label="Medium">
                <Select
                  value={canonicalStyleMedium}
                  onChange={setStyleMedium}
                  options={[...IDEOGRAM_MEDIUM_OPTIONS]}
                />
              </Field>
              {canonicalStyleMedium === 'photograph' ? (
                <Field label="Photographic Qualities (photo)">
                  <TextInput
                    value={state.style.photo}
                    onChange={value => setStyleField('photo', value)}
                    placeholder="35mm lens, shallow depth of field, natural film grain"
                  />
                </Field>
              ) : (
                <Field label="Art Style (art_style)">
                  <TextInput
                    value={state.style.artStyle || ''}
                    onChange={value => setStyleField('artStyle', value)}
                    placeholder="Clean vector shapes, painterly brushwork, octane shader..."
                  />
                </Field>
              )}
              <Field label="Lighting">
                <TextInput value={state.style.lighting} onChange={value => setStyleField('lighting', value)} />
              </Field>
              <Field label="Background">
                <textarea
                  value={state.background}
                  onChange={event => updateState(current => ({ ...current, background: event.target.value }))}
                  rows={3}
                  className="w-full resize-none rounded-md border border-gray-800 bg-gray-950 px-3 py-2 text-sm leading-5 text-gray-100 outline-none focus:border-brand-700"
                />
              </Field>

              <PaletteEditor
                colors={state.style.colorPalette}
                onChange={colors => setStyleField('colorPalette', colors)}
              />

              {canvasImage ? (
                <section className="space-y-2 rounded-md border border-brand-900/60 bg-brand-950/15 p-2.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate text-xs font-semibold text-brand-100">
                      Reference: {filenameBase(canvasImage.filename)}
                    </span>
                    <button
                      type="button"
                      disabled={isExtractingPalette}
                      onClick={() => void extractCanvasPalette()}
                      className="inline-flex items-center gap-1 rounded border border-gray-800 bg-gray-950 px-2 py-1 text-[11px] text-brand-200 hover:border-brand-700 disabled:opacity-50"
                    >
                      {isExtractingPalette ? <Loader2 className="h-3 w-3 animate-spin" /> : <Pipette className="h-3 w-3" />}
                      Extract Palette
                    </button>
                  </div>
                  <div className="grid grid-cols-2 gap-1.5">
                    <select
                      value={deconstructProvider}
                      onChange={event => {
                        const nextProvider = event.target.value as StudioBoxProvider;
                        setDeconstructProvider(nextProvider);
                        setDeconstructModel(current => nextAutoBoxModelForProvider(nextProvider, current));
                      }}
                      className="h-8 rounded border border-gray-800 bg-gray-950 px-2 text-xs text-gray-100 outline-none focus:border-brand-700"
                    >
                      {AUTO_BOX_PROVIDERS.map(provider => (
                        <option key={provider.value} value={provider.value}>
                          {provider.label}
                        </option>
                      ))}
                    </select>
                    <input
                      value={deconstructModel}
                      list={`workflow-deconstruct-models-${deconstructProvider}`}
                      onChange={event => setDeconstructModel(event.target.value)}
                      className="h-8 rounded border border-gray-800 bg-gray-950 px-2 text-xs text-gray-100 outline-none focus:border-brand-700"
                    />
                    <datalist id={`workflow-deconstruct-models-${deconstructProvider}`}>
                      {(deconstructProvider === 'openrouter' ? OPENROUTER_BOX_MODELS : OLLAMA_VISION_MODELS).map(model => (
                        <option key={model.value} value={model.value}>
                          {model.label}
                        </option>
                      ))}
                    </datalist>
                  </div>
                  {deconstructProvider === 'remote_ollama' ? (
                    <select
                      value={deconstructRemoteWorkerId}
                      onChange={event => setDeconstructRemoteWorkerId(event.target.value)}
                      className="h-8 w-full rounded border border-gray-800 bg-gray-950 px-2 text-xs text-gray-100 outline-none focus:border-brand-700"
                    >
                      <option value="">Select Remote Ollama endpoint…</option>
                      {remoteWorkerOptions.map(worker => (
                        <option key={worker.value} value={worker.value}>
                          {worker.label}
                        </option>
                      ))}
                    </select>
                  ) : null}
                  <ActionButton
                    tone="cyan"
                    disabled={isDeconstructing || (deconstructProvider === 'remote_ollama' && !deconstructRemoteWorkerId)}
                    onClick={() => void deconstructCanvasImage()}
                  >
                    {isDeconstructing ? <Loader2 className="h-4 w-4 animate-spin" /> : <WandSparkles className="h-4 w-4" />}
                    {isDeconstructing ? 'Deconstructing…' : 'Auto Deconstruct Image'}
                  </ActionButton>
                  {deconstructMessage ? (
                    <div className="text-[11px] leading-4 text-gray-300">{deconstructMessage}</div>
                  ) : null}
                </section>
              ) : null}

              <Field label="Quality Preset" detail={`default ${selectedPreset.steps} steps`}>
                <div className="grid grid-cols-3 overflow-hidden rounded-md border border-gray-800">
                  {QUALITY_OPTIONS.map(option => (
                    <button
                      key={option}
                      type="button"
                      onClick={() =>
                        updateState(current => ({
                          ...current,
                          qualityPreset: option,
                          steps: IDEOGRAM4_QUALITY_PRESETS[option].steps,
                        }))
                      }
                      className={classNames(
                        'h-9 border-r border-gray-800 px-2 text-xs last:border-r-0',
                        state.qualityPreset === option
                          ? 'bg-brand-500/15 text-brand-100'
                          : 'bg-gray-950 text-gray-400 hover:bg-gray-900',
                      )}
                    >
                      {option}
                    </button>
                  ))}
                </div>
              </Field>

              <div className="grid grid-cols-2 gap-3">
                <Field label="Aspect">
                  <Select
                    value={state.aspectRatio}
                    onChange={value => updateState(current => ({ ...current, aspectRatio: value }))}
                    options={IDEOGRAM_ASPECT_RATIOS}
                  />
                </Field>
                <Field label="Megapixels">
                  <NumberInput
                    value={state.megapixels}
                    min={0.25}
                    max={4}
                    step={0.25}
                    onChange={value => updateState(current => ({ ...current, megapixels: value }))}
                  />
                </Field>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <Field label="Steps">
                  <NumberInput
                    value={state.steps}
                    min={1}
                    max={120}
                    step={1}
                    onChange={value => updateState(current => ({ ...current, steps: Math.max(1, Math.round(value)) }))}
                  />
                </Field>
                <Field label="CFG">
                  <NumberInput
                    value={state.guiderCfg}
                    min={0}
                    max={20}
                    step={0.1}
                    onChange={value => updateState(current => ({ ...current, guiderCfg: value }))}
                  />
                </Field>
              </div>

              <div className="grid grid-cols-[1fr_auto] gap-2">
                <Field label="Seed">
                  <NumberInput
                    value={state.seed}
                    onChange={value => updateState(current => ({ ...current, seed: value }))}
                  />
                </Field>
                <div className="pt-5">
                  <ActionButton onClick={randomSeed}>
                    <RefreshCw className="h-4 w-4" />
                  </ActionButton>
                </div>
              </div>

              <section className="border-t border-gray-900 pt-3">
                <div className="mb-2 flex items-center justify-between gap-2">
                  <div>
                    <h2 className="text-xs font-semibold uppercase tracking-wide text-gray-300">LoRAs</h2>
                    <div className="mt-1 text-[11px] text-gray-500">
                      {externalLoras.length > 0
                        ? `${externalLoras.length} external${externalLoraSource ? ` via ${externalLoraSource}` : ''}`
                        : 'External choices load on Check Comfy'}
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={addLora}
                    className="text-xs font-medium text-brand-300 hover:text-brand-100"
                  >
                    Add
                  </button>
                </div>

                <datalist id="external-comfy-lora-options">
                  {externalLoras.map(name => (
                    <option key={name} value={name} />
                  ))}
                </datalist>

                <div className="space-y-2">
                  {(state.loras || []).length === 0 ? (
                    <div className="rounded-md border border-dashed border-gray-800 bg-gray-950 px-3 py-3 text-xs text-gray-500">
                      No LoRAs selected.
                    </div>
                  ) : (
                    state.loras.map((lora, index) => {
                      const name = lora.loraName.trim();
                      const missing = Boolean(name && externalLoras.length > 0 && !externalLoraSet.has(name));
                      return (
                        <div key={`lora-${index}`} className="rounded-md border border-gray-800 bg-gray-950 p-2">
                          <div className="grid grid-cols-[1fr_auto] gap-2">
                            <TextInput
                              value={lora.loraName}
                              onChange={value => updateLora(index, { loraName: value })}
                              placeholder="filename.safetensors"
                              list="external-comfy-lora-options"
                            />
                            <IconButton title="Remove LoRA" danger onClick={() => removeLora(index)}>
                              <Trash2 className="h-4 w-4" />
                            </IconButton>
                          </div>
                          <div className="mt-2 grid grid-cols-2 gap-2">
                            <Field label="Model">
                              <NumberInput
                                value={lora.strengthModel}
                                min={-10}
                                max={10}
                                step={0.05}
                                onChange={value => updateLora(index, { strengthModel: value })}
                              />
                            </Field>
                            <Field label="CLIP">
                              <NumberInput
                                value={lora.strengthClip}
                                min={-10}
                                max={10}
                                step={0.05}
                                onChange={value => updateLora(index, { strengthClip: value })}
                              />
                            </Field>
                          </div>
                          {missing ? (
                            <div className="mt-2 text-xs text-amber-300">Missing in external ComfyUI.</div>
                          ) : null}
                        </div>
                      );
                    })
                  )}
                </div>

                {missingLoras.length > 0 ? (
                  <div className="mt-2 rounded-md border border-amber-900/70 bg-amber-950/20 px-3 py-2 text-xs text-amber-200">
                    {missingLoras.length} selected LoRA{missingLoras.length === 1 ? '' : 's'} need to be installed in
                    external ComfyUI.
                  </div>
                ) : null}

                <div className="mt-3 rounded-md border border-gray-800 bg-gray-950 p-2">
                  <div className="mb-2 flex items-center justify-between text-xs">
                    <span className="font-medium text-gray-300">Copy Toolkit LoRA</span>
                    <button
                      type="button"
                      disabled={!serverUrl || loraStatus === 'loading'}
                      onClick={() => void refreshLoras(serverUrl)}
                      className="text-brand-300 hover:text-brand-100 disabled:text-gray-600"
                    >
                      Refresh
                    </button>
                  </div>
                  <div className="grid grid-cols-[1fr_auto] gap-2">
                    <select
                      value={copyToolkitPath}
                      onChange={event => setCopyToolkitPath(event.target.value)}
                      className="h-9 min-w-0 rounded-md border border-gray-800 bg-gray-950 px-2 text-xs text-gray-100 outline-none focus:border-brand-700"
                    >
                      {toolkitLoras.length === 0 ? <option value="">No Toolkit LoRAs found</option> : null}
                      {toolkitLoras.map(lora => (
                        <option key={lora.id} value={lora.path}>
                          {lora.label}
                        </option>
                      ))}
                    </select>
                    <ActionButton
                      onClick={() => void copyToolkitLora()}
                      disabled={!copyToolkitPath || loraStatus === 'copying'}
                      tone={loraStatus === 'copying' ? 'neutral' : 'emerald'}
                    >
                      {loraStatus === 'copying' ? (
                        <Loader2 className="h-4 w-4 animate-spin" />
                      ) : (
                        <Copy className="h-4 w-4" />
                      )}
                      Copy
                    </ActionButton>
                  </div>
                  {loraMessage ? (
                    <div
                      className={classNames('mt-2 text-xs', loraStatus === 'error' ? 'text-rose-300' : 'text-gray-400')}
                    >
                      {loraMessage}
                    </div>
                  ) : null}
                </div>
              </section>
            </div>
          </aside>

          <main className="flex min-h-[780px] min-w-0 flex-col gap-3 overflow-hidden xl:min-h-0">
            <section className="operator-panel flex min-h-0 flex-1 flex-col overflow-hidden">
              <div className="operator-panel-header">
                <span>Composition Canvas</span>
                <div className="flex items-center gap-1">
                  <IconButton title="Zoom out" onClick={() => setZoom(value => clampZoom(value - 0.08))}>
                    <ZoomOut className="h-4 w-4" />
                  </IconButton>
                  <span className="w-12 text-center text-xs text-gray-400">{Math.round(zoom * 100)}%</span>
                  <IconButton title="Zoom in" onClick={() => setZoom(value => clampZoom(value + 0.08))}>
                    <ZoomIn className="h-4 w-4" />
                  </IconButton>
                </div>
              </div>

              <div
                ref={canvasViewportRef}
                onPointerDown={startCanvasPan}
                className={classNames(
                  'operator-scrollbar-none relative flex min-h-[480px] flex-1 items-center justify-center overflow-hidden bg-gray-950 px-4 pb-4 pt-16',
                  activeTool === 'object' || activeTool === 'text'
                    ? 'cursor-crosshair'
                    : isCanvasPanning
                      ? 'cursor-grabbing'
                      : 'cursor-grab',
                )}
              >
                <div
                  data-canvas-ui="true"
                  className="absolute left-3 right-3 top-3 z-10 flex flex-wrap gap-2 rounded-md border border-gray-800 bg-gray-950/90 p-2"
                >
                  <IconButton title="Select" active={activeTool === 'select'} onClick={() => setActiveTool('select')}>
                    <MousePointer2 className="h-4 w-4" />
                  </IconButton>
                  <IconButton title="Pan canvas" active={activeTool === 'move'} onClick={() => setActiveTool('move')}>
                    <Move className="h-4 w-4" />
                  </IconButton>
                  <IconButton
                    title="Add object"
                    active={activeTool === 'object'}
                    onClick={() => setActiveTool('object')}
                  >
                    <Square className="h-4 w-4" />
                  </IconButton>
                  <IconButton title="Add text" active={activeTool === 'text'} onClick={() => setActiveTool('text')}>
                    <span className="text-sm font-semibold">T</span>
                  </IconButton>
                  <IconButton
                    title="Delete selected"
                    danger
                    disabled={!selectedElement}
                    onClick={deleteSelectedElement}
                  >
                    <Trash2 className="h-4 w-4" />
                  </IconButton>
                </div>

                <div
                  className="flex flex-col items-center gap-3"
                  style={{
                    transform: `translate3d(${canvasPan.x}px, ${canvasPan.y}px, 0) scale(${zoom})`,
                    transformOrigin: 'center',
                  }}
                >
                  <div className="flex w-full items-center justify-between text-xs text-gray-500">
                    <span>
                      {canvasAspect.width}:{canvasAspect.height}
                    </span>
                    <span>{state.aspectRatio}</span>
                  </div>
                  <div
                    data-composition-canvas="true"
                    onPointerDown={onCanvasPointerDown}
                    className={classNames(
                      'relative overflow-hidden border border-gray-700 bg-gray-950 shadow-[0_0_0_1px_rgb(var(--brand-400)/0.06)]',
                      activeTool === 'object' || activeTool === 'text'
                        ? 'cursor-crosshair'
                        : isCanvasPanning
                          ? 'cursor-grabbing'
                          : 'cursor-grab',
                    )}
                    style={{
                      aspectRatio: canvasAspect.css,
                      width: canvasAspect.ratio >= 1 ? 820 : 460,
                      maxWidth: 'calc(100vw - 4rem)',
                      backgroundImage:
                        'linear-gradient(rgba(148,163,184,0.08) 1px, transparent 1px), linear-gradient(90deg, rgba(148,163,184,0.08) 1px, transparent 1px)',
                      backgroundSize: '38px 38px',
                    }}
                  >
                    <div className="absolute inset-5 border border-dashed border-gray-700/70" />
                    {canvasImage ? (
                      <>
                        <button
                          type="button"
                          aria-label={`Open ${canvasImage.filename}`}
                          onClick={event => {
                            if (suppressCanvasImageClickRef.current) {
                              event.preventDefault();
                              event.stopPropagation();
                              return;
                            }
                            if (activeTool !== 'select') return;
                            event.stopPropagation();
                            setLightboxImage(canvasImage);
                          }}
                          className="absolute inset-0 cursor-zoom-in"
                        >
                          <img
                            src={canvasImage.objectUrl}
                            alt={canvasImage.filename}
                            draggable={false}
                            className="h-full w-full object-contain"
                          />
                        </button>
                      </>
                    ) : null}
                    {draftDrawBox ? (
                      <div
                        className="pointer-events-none absolute z-30 border-2 border-dashed border-brand-300 bg-brand-400/15"
                        style={{
                          left: `${draftDrawBox.x1 / 10}%`,
                          top: `${draftDrawBox.y1 / 10}%`,
                          width: `${Math.max(1, draftDrawBox.x2 - draftDrawBox.x1) / 10}%`,
                          height: `${Math.max(1, draftDrawBox.y2 - draftDrawBox.y1) / 10}%`,
                        }}
                      />
                    ) : null}
                    {state.elements.map((element, index) => {
                      if (hiddenElementIndexes.has(index)) return null;
                      const selected = index === selectedElementIndex;
                      const locked = lockedElementIndexes.has(index);
                      const color = element.color_palette?.[0] || (element.type === 'text' ? '#22D3EE' : '#F59E0B');
                      return (
                        <div
                          key={`${element.type}-${index}`}
                          data-box-node="true"
                          className={classNames(
                            'absolute select-none border-2',
                            locked ? 'cursor-default' : 'cursor-move',
                            selected ? 'z-20' : 'z-10',
                          )}
                          style={{ ...boxStyle(element), borderColor: selected ? color : `${color}B8` }}
                          onPointerDown={event => startBoxDrag(event, index, 'move')}
                        >
                          <button
                            type="button"
                            title={elementLabel(element)}
                            onClick={event => {
                              event.stopPropagation();
                              setSelectedElementIndex(index);
                            }}
                            className={classNames(
                              'absolute -left-0.5 -top-7 flex max-w-[95%] items-center gap-1.5 rounded-md border bg-gray-950 px-2 py-1 text-left text-xs font-semibold text-gray-50 shadow-[0_1px_3px_rgba(0,0,0,0.75)]',
                              selected ? 'border-brand-300' : 'border-gray-500',
                            )}
                          >
                            <span
                              className="h-1.5 w-1.5 flex-none rounded-full ring-1 ring-white/25"
                              style={{ backgroundColor: color }}
                            />
                            <span className="truncate">{element.type === 'text' ? 'Text' : 'Object'}</span>
                            {locked ? <Lock className="h-3 w-3 flex-none text-amber-300" /> : null}
                          </button>
                          {selected && !locked ? (
                            <>
                              {BOX_RESIZE_HANDLES.map(handle => (
                                <button
                                  key={handle.mode}
                                  type="button"
                                  aria-label={handle.title}
                                  title={handle.title}
                                  onPointerDown={event => startBoxDrag(event, index, handle.mode)}
                                  className={classNames(
                                    'absolute z-30 border border-gray-950 p-0 shadow-[0_0_0_1px_rgba(255,255,255,0.18)] transition-transform hover:scale-110 focus:outline-none focus:ring-1 focus:ring-brand-200',
                                    handle.className,
                                  )}
                                  style={{ backgroundColor: color }}
                                />
                              ))}
                            </>
                          ) : null}
                        </div>
                      );
                    })}
                  </div>
                  <div data-canvas-footer="true" className="flex items-center gap-2 text-xs text-gray-500">
                    <span>Normalized bbox grid</span>
                    {canvasImage ? (
                      <IconButton title="Open canvas image" onClick={() => setLightboxImage(canvasImage)}>
                        <ZoomIn className="h-4 w-4" />
                      </IconButton>
                    ) : null}
                    {canvasImage?.source === 'imported' ? (
                      <button
                        type="button"
                        onClick={clearImportedImage}
                        className="text-brand-300 hover:text-brand-100"
                      >
                        Clear image
                      </button>
                    ) : null}
                    {canvasImage?.source === 'result' ? (
                      <button
                        type="button"
                        onClick={() => setCanvasImage(importedImage)}
                        className="text-brand-300 hover:text-brand-100"
                      >
                        Clear preview
                      </button>
                    ) : null}
                  </div>
                </div>
              </div>
            </section>

            <section className="operator-panel flex min-h-[245px] flex-col overflow-hidden">
              <div className="operator-panel-header ideogram-results-header">
                <div className="flex items-center gap-2">
                  <span>Results</span>
                  <span className="rounded-md border border-gray-800 bg-gray-950 px-2 py-0.5 text-[11px] text-gray-400">
                    {results.length} completed
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setHistoryOpen(true)}
                    className="inline-flex h-8 items-center gap-2 rounded-md border border-gray-800 bg-gray-950 px-2.5 text-xs font-medium text-gray-300 transition-colors hover:border-brand-800 hover:text-brand-100"
                  >
                    <History className="h-3.5 w-3.5" />
                    Generation History
                    <span className="rounded-md border border-gray-800 bg-gray-950 px-1.5 py-0.5 text-[10px] text-gray-500">
                      {historyEntries.length}
                    </span>
                  </button>
                  <div className="hidden text-xs text-gray-500 lg:block">
                    {generation.promptId ? `Prompt ${generation.promptId}` : 'No active prompt'}
                  </div>
                </div>
              </div>
              <div className="ideogram-results-grid min-h-0 flex-1 overflow-auto p-3">
                <div className="grid grid-cols-4 gap-2">
                  {[0, 1, 2, 3].map(index => {
                    const image = results[index];
                    return image ? (
                      <button
                        key={image.id}
                        type="button"
                        onClick={() => {
                          setCanvasImage(image);
                          setLightboxImage(image);
                        }}
                        className="relative overflow-hidden rounded-md border border-gray-800 bg-gray-950 text-left transition-colors hover:border-brand-700 focus:border-brand-600 focus:outline-none"
                      >
                        <div className="flex h-24 w-full items-center justify-center bg-gray-950">
                          <img src={image.objectUrl} alt={image.filename} className="h-full w-full object-contain" />
                        </div>
                        <div className="truncate border-t border-gray-800 px-2 py-1 text-xs text-gray-400">
                          {filenameBase(image.filename)}
                        </div>
                      </button>
                    ) : (
                      <div
                        key={index}
                        className="flex min-h-24 flex-col items-center justify-center rounded-md border border-dashed border-gray-800 bg-gray-950 text-center text-xs text-gray-500"
                      >
                        <Sparkles className="mb-3 h-5 w-5" />
                        Waiting
                      </div>
                    );
                  })}
                </div>
                <details className="rounded-md border border-gray-800 bg-gray-950 p-3 text-xs text-gray-400">
                  <summary className="cursor-pointer font-medium text-gray-200">Run details & actions</summary>
                  <div className="mt-3 grid grid-cols-[6rem_minmax(0,1fr)] gap-y-2">
                    <span className="text-gray-500">Prompt ID</span>
                    <span className="truncate text-gray-300">{generation.promptId || '-'}</span>
                    <span className="text-gray-500">Filename</span>
                    <span className="truncate text-gray-300">{results[0]?.filename || '-'}</span>
                    <span className="text-gray-500">Seed</span>
                    <span className="text-gray-300">{state.seed}</span>
                    <span className="text-gray-500">Steps</span>
                    <span className="text-gray-300">{state.steps}</span>
                    <span className="text-gray-500">CFG</span>
                    <span className="text-gray-300">{state.guiderCfg}</span>
                  </div>
                  <div className="mt-4 flex gap-2">
                    <IconButton
                      title={activeHistoryEntry?.favorite ? 'Remove favorite' : 'Favorite workflow'}
                      disabled={!activeHistoryEntry}
                      active={Boolean(activeHistoryEntry?.favorite)}
                      onClick={() => {
                        if (activeHistoryEntry) void toggleHistoryFavorite(activeHistoryEntry);
                      }}
                    >
                      <Star className={classNames('h-4 w-4', activeHistoryEntry?.favorite ? 'fill-current' : '')} />
                    </IconButton>
                    <IconButton
                      title="Copy prompt ID"
                      disabled={!generation.promptId}
                      onClick={() => void copyText(generation.promptId, 'Prompt ID copied.')}
                    >
                      <Copy className="h-4 w-4" />
                    </IconButton>
                    <IconButton title="Download JSON" onClick={exportJson}>
                      <Download className="h-4 w-4" />
                    </IconButton>
                    <IconButton
                      title="Open external ComfyUI"
                      disabled={!serverUrl}
                      onClick={() => window.open(serverUrl, '_blank', 'noopener,noreferrer')}
                    >
                      <ExternalLink className="h-4 w-4" />
                    </IconButton>
                  </div>
                </details>
              </div>
            </section>
          </main>

          <aside className="operator-panel flex min-h-[760px] min-w-0 flex-col overflow-hidden xl:min-h-0">
            <div className="flex h-12 flex-none items-center border-b border-gray-800 px-3">
              {(['preview', 'json', 'comfy'] as PanelTab[]).map(tab => (
                <button
                  key={tab}
                  type="button"
                  onClick={() => setActiveTab(tab)}
                  className={classNames('mr-5 h-12 border-b-2 text-sm font-semibold capitalize', {
                    'border-brand-400 text-brand-100': activeTab === tab,
                    'border-transparent text-gray-400 hover:text-gray-200': activeTab !== tab,
                  })}
                >
                  {tab}
                </button>
              ))}
            </div>
            <div className="operator-scrollbar-none min-h-0 flex-1 overflow-y-auto p-3">
              {activeTab === 'preview' && (
                <div className="space-y-3">
                  {selectedElement ? (
                    <section className="rounded-md border border-gray-800 bg-gray-950 p-3">
                      <div className="mb-3 flex items-center justify-between gap-2">
                        <h2 className="text-sm font-semibold text-gray-100">Selected Element</h2>
                        <span className="rounded-md border border-gray-800 bg-gray-900 px-2 py-0.5 text-[11px] uppercase tracking-wide text-gray-400">
                          {selectedElement.type === 'text' ? 'Text' : 'Object'}
                        </span>
                      </div>
                      <div className="space-y-3">
                        {selectedElement.type === 'text' ? (
                          <Field label="Text">
                            <TextInput
                              value={selectedElement.text || ''}
                              onChange={value =>
                                updateSelectedElement(element => ({
                                  ...element,
                                  text: value,
                                  desc: element.desc || value,
                                }))
                              }
                            />
                          </Field>
                        ) : null}
                        <Field label="Description" detail={`${selectedElement.desc.length} chars`}>
                          <textarea
                            value={selectedElement.desc}
                            onChange={event =>
                              updateSelectedElement(element => ({
                                ...element,
                                desc: event.target.value,
                              }))
                            }
                            rows={4}
                            className="w-full resize-none rounded-md border border-gray-800 bg-gray-950 px-3 py-2 text-sm leading-5 text-gray-100 outline-none placeholder:text-gray-600 focus:border-brand-700"
                          />
                        </Field>
                        <PaletteEditor
                          label="Element Palette"
                          colors={selectedElement.color_palette || []}
                          onChange={colors =>
                            updateSelectedElement(element => ({
                              ...element,
                              color_palette: colors,
                            }))
                          }
                        />
                      </div>
                    </section>
                  ) : null}
                  <details className="rounded-md border border-gray-800 bg-gray-950 p-3">
                    <summary className="cursor-pointer text-sm font-semibold text-gray-100">
                      Ideogram Prompt JSON
                    </summary>
                    <pre className="operator-scrollbar-none max-h-[360px] overflow-auto whitespace-pre-wrap font-mono text-xs leading-relaxed text-gray-300">
                      {promptJson}
                    </pre>
                  </details>
                  <section className="rounded-md border border-gray-800 bg-gray-950 p-3">
                    <h2 className="mb-2 text-sm font-semibold text-gray-100">Elements ({state.elements.length})</h2>
                    <div className="divide-y divide-gray-900">
                      {state.elements.map((element, index) => {
                        const hidden = hiddenElementIndexes.has(index);
                        const locked = lockedElementIndexes.has(index);
                        return (
                          <div
                            key={`${element.type}-${index}`}
                            className={classNames(
                              'flex items-center gap-1 py-1.5 text-xs',
                              hidden && 'opacity-50',
                            )}
                          >
                            <button
                              type="button"
                              title={hidden ? 'Show element' : 'Hide element'}
                              onClick={() => toggleElementHidden(index)}
                              className="flex h-6 w-6 flex-none items-center justify-center rounded text-gray-400 hover:bg-gray-900 hover:text-gray-100"
                            >
                              {hidden ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
                            </button>
                            <button
                              type="button"
                              onClick={() => setSelectedElementIndex(index)}
                              className={classNames(
                                'flex min-w-0 flex-1 items-center gap-2 px-1 py-1 text-left',
                                index === selectedElementIndex ? 'font-medium text-brand-100' : 'text-gray-400 hover:text-gray-200',
                              )}
                            >
                              <span
                                className="h-2.5 w-2.5 flex-none rounded-full"
                                style={{ backgroundColor: element.color_palette?.[0] || '#64748B' }}
                              />
                              <span className="min-w-0 flex-1 truncate">
                                {element.type}: {elementLabel(element)}
                              </span>
                            </button>
                            <button
                              type="button"
                              title={locked ? 'Unlock element' : 'Lock element'}
                              onClick={() => toggleElementLocked(index)}
                              className={classNames(
                                'flex h-6 w-6 flex-none items-center justify-center rounded hover:bg-gray-900',
                                locked ? 'text-amber-300' : 'text-gray-500 hover:text-gray-200',
                              )}
                            >
                              {locked ? <Lock className="h-3.5 w-3.5" /> : <Unlock className="h-3.5 w-3.5" />}
                            </button>
                            <button
                              type="button"
                              title="Move up"
                              disabled={index === 0}
                              onClick={() => moveElementAt(index, index - 1)}
                              className="flex h-6 w-6 flex-none items-center justify-center rounded text-gray-500 hover:bg-gray-900 hover:text-gray-200 disabled:opacity-30"
                            >
                              <ArrowUp className="h-3.5 w-3.5" />
                            </button>
                            <button
                              type="button"
                              title="Move down"
                              disabled={index >= state.elements.length - 1}
                              onClick={() => moveElementAt(index, index + 1)}
                              className="flex h-6 w-6 flex-none items-center justify-center rounded text-gray-500 hover:bg-gray-900 hover:text-gray-200 disabled:opacity-30"
                            >
                              <ArrowDown className="h-3.5 w-3.5" />
                            </button>
                            <button
                              type="button"
                              title="Duplicate element"
                              onClick={() => duplicateElementAt(index)}
                              className="flex h-6 w-6 flex-none items-center justify-center rounded text-gray-500 hover:bg-gray-900 hover:text-gray-200"
                            >
                              <Copy className="h-3.5 w-3.5" />
                            </button>
                            <button
                              type="button"
                              title="Delete element"
                              disabled={locked}
                              onClick={() => deleteElementAt(index)}
                              className="flex h-6 w-6 flex-none items-center justify-center rounded text-gray-500 hover:bg-rose-950/40 hover:text-rose-300 disabled:opacity-30"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </button>
                          </div>
                        );
                      })}
                    </div>
                    <div className="mt-3 flex gap-2">
                      <ActionButton onClick={() => addElement('obj')}>
                        <Plus className="h-4 w-4" />
                        Object
                      </ActionButton>
                      <ActionButton onClick={() => addElement('text')}>
                        <Plus className="h-4 w-4" />
                        Text
                      </ActionButton>
                    </div>
                  </section>
                </div>
              )}

              {activeTab === 'json' && (
                <div className="space-y-3">
                  <section className="rounded-md border border-gray-800 bg-gray-950 p-3">
                    <div className="mb-2 flex items-center justify-between gap-2">
                      <h2 className="text-sm font-semibold text-gray-100">Workflow JSON (ComfyUI API)</h2>
                      <div className="flex gap-1">
                        <IconButton
                          title="Copy JSON"
                          onClick={() => void copyText(workflowJson, 'Workflow JSON copied.')}
                        >
                          <Clipboard className="h-4 w-4" />
                        </IconButton>
                        <IconButton title="Import JSON file" onClick={() => fileInputRef.current?.click()}>
                          <FileJson2 className="h-4 w-4" />
                        </IconButton>
                        <IconButton title="Download JSON" onClick={exportJson}>
                          <Download className="h-4 w-4" />
                        </IconButton>
                      </div>
                    </div>
                    <textarea
                      value={workflowJson}
                      readOnly
                      rows={24}
                      className="operator-scrollbar-none h-[340px] w-full resize-none rounded-md border border-gray-800 bg-gray-950 p-3 font-mono text-xs leading-relaxed text-brand-50 outline-none"
                    />
                    {importMessage ? (
                      <div className="mt-2 rounded-md border border-gray-800 bg-gray-900 px-3 py-2 text-xs text-gray-300">
                        {importMessage}
                      </div>
                    ) : null}
                  </section>
                  {renderGenerationProgressPanel()}
                </div>
              )}

              {activeTab === 'comfy' && (
                <div className="space-y-3">
                  <section className="rounded-md border border-gray-800 bg-gray-950 p-3">
                    <h2 className="mb-3 text-sm font-semibold text-gray-100">External ComfyUI</h2>
                    <Field label="Server URL">
                      <div className="grid grid-cols-[1fr_auto] gap-2">
                        <TextInput
                          value={serverUrlDraft}
                          onChange={setServerUrlDraft}
                          placeholder="http://127.0.0.1:8188"
                        />
                        <ActionButton onClick={saveServerUrl} disabled={settingsStatus === 'saving'}>
                          {settingsStatus === 'saving' ? (
                            <Loader2 className="h-4 w-4 animate-spin" />
                          ) : (
                            <Save className="h-4 w-4" />
                          )}
                          Save
                        </ActionButton>
                      </div>
                    </Field>
                    <div className="mt-3">
                      <Field label="LoRA Folder" detail="external models/loras">
                        <TextInput
                          value={loraDirDraft}
                          onChange={setLoraDirDraft}
                          placeholder="E:\\ComfyUI\\models\\loras"
                        />
                      </Field>
                    </div>
                    {settingsMessage ? (
                      <div
                        className={classNames(
                          'mt-2 rounded-md border px-3 py-2 text-xs',
                          settingsStatus === 'error'
                            ? 'border-rose-900 bg-rose-950/20 text-rose-200'
                            : 'border-gray-800 bg-gray-900 text-gray-300',
                        )}
                      >
                        {settingsMessage}
                      </div>
                    ) : null}
                  </section>
                  <section className="rounded-md border border-gray-800 bg-gray-950 p-3">
                    <h2 className="mb-3 text-sm font-semibold text-gray-100">Import From History</h2>
                    <div className="grid grid-cols-[1fr_auto] gap-2">
                      <TextInput
                        value={importPromptId}
                        onChange={setImportPromptId}
                        placeholder="ComfyUI prompt_id"
                        inputRef={historyInputRef}
                      />
                      <ActionButton
                        onClick={() => {
                          if (importPromptId.trim()) void importHistory(importPromptId.trim(), { applyWorkflow: true });
                        }}
                        disabled={!serverUrl || !importPromptId.trim()}
                      >
                        <History className="h-4 w-4" />
                        Import
                      </ActionButton>
                    </div>
                  </section>

                  {renderGenerationProgressPanel()}
                </div>
              )}
            </div>
          </aside>
        </div>
      </MainContent>
      {historyOpen ? (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Generation history"
          className="fixed inset-0 z-[90] flex justify-end bg-black/70 backdrop-blur-sm"
          onMouseDown={() => setHistoryOpen(false)}
        >
          <aside
            className="flex h-full w-full max-w-xl flex-col border-l border-gray-800 bg-gray-950 shadow-2xl"
            onMouseDown={event => event.stopPropagation()}
          >
            <div className="flex h-14 flex-none items-center justify-between gap-3 border-b border-gray-800 px-4">
              <div className="min-w-0">
                <h2 className="truncate text-base font-semibold text-gray-100">Generation History</h2>
                <p className="mt-0.5 text-xs text-gray-500">Load prior Ideogram generations or pin favorites.</p>
              </div>
              <div className="flex flex-none items-center gap-2">
                <IconButton
                  title="Refresh generation history"
                  disabled={historyStatus === 'loading'}
                  onClick={() => void refreshWorkflowHistory()}
                >
                  {historyStatus === 'loading' ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <RefreshCw className="h-4 w-4" />
                  )}
                </IconButton>
                <IconButton title="Close generation history" onClick={() => setHistoryOpen(false)}>
                  <X className="h-4 w-4" />
                </IconButton>
              </div>
            </div>

            <div className="operator-scrollbar-none min-h-0 flex-1 overflow-y-auto p-4">
              <section className="mb-4 rounded-md border border-gray-800 bg-gray-950 p-3">
                <div className="grid grid-cols-3 gap-2 text-center text-xs">
                  <div className="rounded-md border border-gray-800 bg-gray-950 px-2 py-2">
                    <div className="text-lg font-semibold text-gray-100">{historyEntries.length}</div>
                    <div className="text-gray-500">Generations</div>
                  </div>
                  <div className="rounded-md border border-gray-800 bg-gray-950 px-2 py-2">
                    <div className="text-lg font-semibold text-amber-200">{favoriteHistoryEntries.length}</div>
                    <div className="text-gray-500">Favorites</div>
                  </div>
                  <div className="rounded-md border border-gray-800 bg-gray-950 px-2 py-2">
                    <div className="text-lg font-semibold text-brand-100">{recentHistoryEntries.length}</div>
                    <div className="text-gray-500">Recent</div>
                  </div>
                </div>
                {historyMessage ? (
                  <div
                    className={classNames(
                      'mt-3 rounded-md border px-3 py-2 text-xs',
                      historyStatus === 'error'
                        ? 'border-rose-900 bg-rose-950/20 text-rose-200'
                        : 'border-gray-800 bg-gray-900 text-gray-300',
                    )}
                  >
                    {historyMessage}
                  </div>
                ) : null}
              </section>

              {historyEntries.length === 0 ? (
                <section className="flex min-h-64 flex-col items-center justify-center rounded-md border border-dashed border-gray-800 bg-gray-950 p-6 text-center">
                  <History className="mb-3 h-7 w-7 text-gray-600" />
                  <h2 className="text-sm font-semibold text-gray-200">No generation history yet</h2>
                  <p className="mt-1 max-w-sm text-xs leading-5 text-gray-500">
                    Generated workflows will appear here with their settings, prompt ID, result refs, and favorite
                    state.
                  </p>
                </section>
              ) : null}

              {favoriteHistoryEntries.length > 0 ? (
                <section className="mb-5">
                  <div className="mb-2 flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-amber-200">
                    <Star className="h-3.5 w-3.5 fill-current" />
                    Favorites
                  </div>
                  <div className="space-y-2">{favoriteHistoryEntries.map(renderHistoryEntry)}</div>
                </section>
              ) : null}

              {recentHistoryEntries.length > 0 ? (
                <section>
                  <div className="mb-2 text-xs font-semibold uppercase tracking-wide text-gray-400">
                    Recent Generations
                  </div>
                  <div className="space-y-2">{recentHistoryEntries.map(renderHistoryEntry)}</div>
                </section>
              ) : null}
            </div>
          </aside>
        </div>
      ) : null}
      {lightboxImage ? (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={lightboxImage.filename}
          className="fixed inset-0 z-[100] flex items-center justify-center bg-black/85 p-4 backdrop-blur-sm"
          onMouseDown={() => setLightboxImage(null)}
        >
          <div
            className="flex max-h-[92dvh] w-full max-w-6xl flex-col overflow-hidden rounded-md border border-gray-800 bg-gray-950 shadow-2xl"
            onMouseDown={event => event.stopPropagation()}
          >
            <div className="flex h-12 flex-none items-center justify-between gap-3 border-b border-gray-800 px-3">
              <div className="min-w-0">
                <div className="truncate text-sm font-semibold text-gray-100">
                  {filenameBase(lightboxImage.filename)}
                </div>
                <div className="text-xs capitalize text-gray-500">{lightboxImage.source}</div>
              </div>
              <div className="flex items-center gap-2">
                <IconButton
                  title="Use on canvas"
                  onClick={() => {
                    setCanvasImage(lightboxImage);
                    setLightboxImage(null);
                  }}
                >
                  <ImageIcon className="h-4 w-4" />
                </IconButton>
                <IconButton
                  title="Open image in new tab"
                  onClick={() => window.open(lightboxImage.objectUrl, '_blank', 'noopener,noreferrer')}
                >
                  <ExternalLink className="h-4 w-4" />
                </IconButton>
                <IconButton title="Close preview" onClick={() => setLightboxImage(null)}>
                  <X className="h-4 w-4" />
                </IconButton>
              </div>
            </div>
            <div className="flex min-h-0 flex-1 items-center justify-center bg-black p-3">
              <img
                src={lightboxImage.objectUrl}
                alt={lightboxImage.filename}
                className="max-h-[calc(92dvh-4.5rem)] max-w-full object-contain"
              />
            </div>
          </div>
        </div>
      ) : null}
    </>
  );
}
