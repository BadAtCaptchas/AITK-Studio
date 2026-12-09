export const MIN_BOX_SPAN = 8;
export const MAX_HISTORY = 50;
export const THUMB_WINDOW = 11;
export const CLICK_DRAG_TOLERANCE = 4;
export const BOX_COLORS = ['#22D3EE', '#F59E0B', '#A3E635', '#FB7185', '#818CF8', '#34D399'];
export const HEX_COLOR_PATTERN = /^#[0-9A-F]{6}$/;
export const DEFAULT_OPENROUTER_BOX_MODEL = 'x-ai/grok-4.7';
export const DEFAULT_OLLAMA_VISION_MODEL = 'AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF';
export const AUTO_BOX_PROVIDERS = [
  { value: 'openrouter', label: 'OpenRouter' },
  { value: 'ollama', label: 'Ollama' },
  { value: 'remote_ollama', label: 'Remote Ollama' },
] as const;
export const AUTO_BOX_MODES = [
  'fill_missing',
  'redetect_unlocked',
  'discover_additional',
  'bootstrap_ideogram',
] as const;
export type StudioAutoBoxMode = (typeof AUTO_BOX_MODES)[number];
export const AUTO_BOX_MODE_OPTIONS: ReadonlyArray<{
  value: StudioAutoBoxMode;
  label: string;
  description: string;
}> = [
  {
    value: 'fill_missing',
    label: 'Fill Missing Boxes',
    description: 'Localize only unboxed layers; keep existing & locked boxes intact.',
  },
  {
    value: 'redetect_unlocked',
    label: 'Redetect Unlocked',
    description: 'Re-localize unlocked layers while preserving locked layers.',
  },
  {
    value: 'discover_additional',
    label: 'Discover New Regions',
    description: 'Find unannotated foreground objects & readable text without duplicating existing regions.',
  },
  {
    value: 'bootstrap_ideogram',
    label: 'Bootstrap Ideogram + Regions',
    description: 'Convert plain/empty caption into full Ideogram 4 JSON with detected regions & palettes.',
  },
];
export const OPENROUTER_BOX_MODELS = [
  { value: DEFAULT_OPENROUTER_BOX_MODEL, label: 'x-ai/grok-4.7 (recommended)' },
  { value: 'google/gemini-2.5-pro', label: 'google/gemini-2.5-pro (high precision boxes & OCR)' },
  { value: 'google/gemini-2.5-flash', label: 'google/gemini-2.5-flash (fast vision & boxes)' },
  { value: 'openai/gpt-4.1', label: 'openai/gpt-4.1' },
  { value: 'anthropic/claude-sonnet-4', label: 'anthropic/claude-sonnet-4' },
  { value: 'qwen/qwen2.5-vl-72b-instruct', label: 'qwen/qwen2.5-vl-72b-instruct' },
];
export const OLLAMA_VISION_MODELS = [
  { value: DEFAULT_OLLAMA_VISION_MODEL, label: 'AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF (recommended)' },
  { value: 'qwen3.5:122b', label: 'qwen3.5:122b (best quality, high VRAM)' },
  { value: 'qwen3.5:35b', label: 'qwen3.5:35b' },
  { value: 'qwen3.5:27b', label: 'qwen3.5:27b (backup)' },
  { value: 'qwen3.5:9b', label: 'qwen3.5:9b (small backup)' },
  { value: 'gemma4:31b', label: 'gemma4:31b' },
  { value: 'gemma4:26b', label: 'gemma4:26b' },
];
