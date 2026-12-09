'use client';

import useScopedState from '@/hooks/useScopedState';
import classNames from 'classnames';
import {
  CheckCircle2,
  FilePlus2,
  Loader2,
  Sparkles,
  TriangleAlert,
  WandSparkles,
} from 'lucide-react';
import {
  IDEOGRAM_MEDIUM_OPTIONS,
  resolveCanonicalIdeogramMedium,
  type IdeogramMedium,
} from '@/utils/ideogramCaption';
import { AUTO_BOX_PROVIDERS, OLLAMA_VISION_MODELS, OPENROUTER_BOX_MODELS } from './constants';
import type { CaptionJsonIssue } from './StandaloneJsonWorkspace';

export type StandaloneStyleBackgroundPanelProps = {
  selectedKey: string;
  isIdeogram: boolean;
  isPlainTextItem: boolean;
  isCaptionLoaded: boolean;
  highLevelDescription: string;
  styleDescription: Record<string, unknown> | null;
  background: string;
  schemaWarnings: readonly CaptionJsonIssue[];
  mutationDisabledReason: string;
  autoBoxProvider: string;
  autoBoxProviderLabel: string;
  autoBoxModel: string;
  remoteWorkerId: string;
  remoteWorkerOptions: Array<{ value: string; label: string }>;
  isGeneratingBoxes: boolean;
  canBootstrapIdeogram: boolean;
  autoBoxMessage: string;
  onUpdateStyle: (patch: {
    medium?: string;
    aesthetics?: string;
    lighting?: string;
    photo?: string;
    art_style?: string;
  }) => void;
  onUpdateBackground: (background: string) => void;
  onNormalizeSchema: () => void;
  onBootstrapIdeogram: () => void;
  onCreateBlankIdeogram: () => void;
  onAutoBoxProviderChange: (provider: string) => void;
  onAutoBoxModelChange: (model: string) => void;
  onRemoteWorkerChange: (workerId: string) => void;
};

function cleanStr(value: unknown): string {
  return typeof value === 'string' ? value : '';
}

function wordCount(value: string): number {
  const trimmed = value.trim();
  return trimmed ? trimmed.split(/\s+/).length : 0;
}

const MEDIUM_LABELS: Record<IdeogramMedium, string> = {
  photograph: 'Photograph (photo)',
  illustration: 'Illustration (art_style)',
  '3d_render': '3D Render (art_style)',
  painting: 'Painting (art_style)',
  graphic_design: 'Graphic Design (art_style)',
};

export function StandaloneStyleBackgroundPanel({
  selectedKey,
  isIdeogram,
  isPlainTextItem,
  isCaptionLoaded,
  highLevelDescription,
  styleDescription,
  background,
  schemaWarnings,
  mutationDisabledReason,
  autoBoxProvider,
  autoBoxProviderLabel,
  autoBoxModel,
  remoteWorkerId,
  remoteWorkerOptions,
  isGeneratingBoxes,
  canBootstrapIdeogram,
  autoBoxMessage,
  onUpdateStyle,
  onUpdateBackground,
  onNormalizeSchema,
  onBootstrapIdeogram,
  onCreateBlankIdeogram,
  onAutoBoxProviderChange,
  onAutoBoxModelChange,
  onRemoteWorkerChange,
}: StandaloneStyleBackgroundPanelProps) {
  const rawMedium = cleanStr(styleDescription?.medium);
  const canonicalMedium: IdeogramMedium =
    resolveCanonicalIdeogramMedium(rawMedium) ??
    (cleanStr(styleDescription?.art_style).trim() && !cleanStr(styleDescription?.photo).trim()
      ? 'illustration'
      : 'photograph');
  const isPhoto = canonicalMedium === 'photograph';

  const aesthetics = cleanStr(styleDescription?.aesthetics);
  const lighting = cleanStr(styleDescription?.lighting);
  const photo = cleanStr(styleDescription?.photo);
  const artStyle = cleanStr(styleDescription?.art_style);

  const scopeKey = JSON.stringify([selectedKey, canonicalMedium, aesthetics, lighting, photo, artStyle, background]);
  const [aestheticsDraft, setAestheticsDraft] = useScopedState(scopeKey, aesthetics);
  const [lightingDraft, setLightingDraft] = useScopedState(scopeKey, lighting);
  const [photoDraft, setPhotoDraft] = useScopedState(scopeKey, photo);
  const [artStyleDraft, setArtStyleDraft] = useScopedState(scopeKey, artStyle);
  const [backgroundDraft, setBackgroundDraft] = useScopedState(scopeKey, background);

  const disabled = Boolean(mutationDisabledReason);
  const hldWords = wordCount(highLevelDescription);
  const bgWords = wordCount(backgroundDraft);
  const autoBoxModels = autoBoxProvider === 'openrouter' ? OPENROUTER_BOX_MODELS : OLLAMA_VISION_MODELS;
  const modelListId = `style-bootstrap-models-${autoBoxProvider}`;

  return (
    <section className="flex h-full min-h-0 flex-col bg-gray-950 text-gray-100" aria-label="Scene and Style">
      <div className="flex h-9 flex-none items-center justify-between border-b border-gray-800 px-3">
        <div className="flex items-center gap-2">
          <Sparkles className="h-3.5 w-3.5 text-brand-300" />
          <h3 className="text-sm font-semibold tracking-tight text-gray-100">Scene & Style</h3>
        </div>
        {isIdeogram ? (
          <div className="flex items-center gap-2">
            <span
              className={classNames(
                'inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-medium',
                schemaWarnings.length === 0
                  ? 'bg-emerald-950/40 text-emerald-300'
                  : 'bg-amber-950/40 text-amber-300',
              )}
            >
              {schemaWarnings.length === 0 ? (
                <>
                  <CheckCircle2 className="h-3 w-3" />
                  Verified
                </>
              ) : (
                <>
                  <TriangleAlert className="h-3 w-3" />
                  {schemaWarnings.length} {schemaWarnings.length === 1 ? 'lint' : 'lints'}
                </>
              )}
            </span>
            <button
              type="button"
              disabled={disabled}
              onClick={onNormalizeSchema}
              title="Normalize Ideogram 4 schema key ordering, medium token, palette hexes, and bboxes"
              className="inline-flex h-6 items-center gap-1 rounded-[3px] border border-gray-800 bg-gray-900 px-2 text-[10px] font-medium text-gray-200 hover:border-brand-700 hover:text-brand-100 disabled:opacity-45"
            >
              <WandSparkles className="h-3 w-3" />
              Normalize
            </button>
          </div>
        ) : null}
      </div>

      <div className="operator-scrollbar-none min-h-0 flex-1 space-y-3 overflow-y-auto p-3">
        {!isCaptionLoaded ? (
          <div className="flex items-center gap-2 py-6 text-xs text-gray-400">
            <Loader2 className="h-4 w-4 animate-spin" />
            Loading caption…
          </div>
        ) : isPlainTextItem ? (
          <div className="rounded-[4px] border border-dashed border-gray-800 px-3 py-4 text-xs leading-5 text-gray-500">
            Scene & Style structured editing is available for image assets using Ideogram 4 JSON captions.
          </div>
        ) : !isIdeogram ? (
          <div className="space-y-3 rounded-[4px] border border-brand-900/60 bg-brand-950/10 p-3">
            <div className="text-xs font-medium text-gray-200">Convert this image to Ideogram 4 JSON</div>
            <p className="text-[11px] leading-4 text-gray-400">
              Bootstrap a complete Ideogram 4 structured caption with detected foreground/text regions, canonical medium
              branching, and color palettes, or start from a clean JSON scaffold.
            </p>
            <div className="grid grid-cols-2 gap-2">
              <label>
                <span className="mb-1 block text-[10px] text-gray-500">Provider</span>
                <select
                  value={autoBoxProvider}
                  onChange={event => onAutoBoxProviderChange(event.target.value)}
                  className="h-8 w-full rounded-[4px] border border-gray-800 bg-gray-950 px-2 text-[11px] text-gray-100 outline-none focus:border-brand-600"
                >
                  {AUTO_BOX_PROVIDERS.map(provider => (
                    <option key={provider.value} value={provider.value}>
                      {provider.label}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                <span className="mb-1 block text-[10px] text-gray-500">Model</span>
                <input
                  value={autoBoxModel}
                  list={modelListId}
                  onChange={event => onAutoBoxModelChange(event.target.value)}
                  className="h-8 w-full rounded-[4px] border border-gray-800 bg-gray-950 px-2 text-[11px] text-gray-100 outline-none focus:border-brand-600"
                />
                <datalist id={modelListId}>
                  {autoBoxModels.map(model => (
                    <option key={model.value} value={model.value}>
                      {model.label}
                    </option>
                  ))}
                </datalist>
              </label>
            </div>
            {autoBoxProvider === 'remote_ollama' ? (
              <label className="block">
                <span className="mb-1 block text-[10px] text-gray-500">Remote Ollama</span>
                <select
                  value={remoteWorkerId}
                  onChange={event => onRemoteWorkerChange(event.target.value)}
                  className="h-8 w-full rounded-[4px] border border-gray-800 bg-gray-950 px-2 text-[11px] text-gray-100 outline-none focus:border-brand-600"
                >
                  <option value="">Select endpoint…</option>
                  {remoteWorkerOptions.map(worker => (
                    <option key={worker.value} value={worker.value}>
                      {worker.label}
                    </option>
                  ))}
                </select>
              </label>
            ) : null}
            <div className="flex flex-col gap-2">
              <button
                type="button"
                disabled={!canBootstrapIdeogram || isGeneratingBoxes}
                onClick={onBootstrapIdeogram}
                className="inline-flex h-9 w-full items-center justify-center gap-2 rounded-[4px] border border-brand-600/60 bg-brand-500/20 px-3 text-xs font-semibold text-brand-100 hover:bg-brand-500/30 disabled:cursor-not-allowed disabled:opacity-45"
              >
                {isGeneratingBoxes ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <WandSparkles className="h-3.5 w-3.5" />
                )}
                Bootstrap Ideogram + Regions ({autoBoxProviderLabel})
              </button>
              <button
                type="button"
                onClick={onCreateBlankIdeogram}
                className="inline-flex h-8 w-full items-center justify-center gap-1.5 rounded-[4px] border border-gray-800 bg-gray-900 px-3 text-xs text-gray-200 hover:border-gray-700 hover:text-white"
              >
                <FilePlus2 className="h-3.5 w-3.5" />
                Create Blank Ideogram JSON
              </button>
            </div>
            {autoBoxMessage ? <div className="text-[11px] leading-4 text-gray-400">{autoBoxMessage}</div> : null}
          </div>
        ) : (
          <>
            <div className="flex items-center justify-between rounded-[4px] border border-gray-800 bg-gray-900/50 px-2.5 py-2 text-[11px]">
              <span className="text-gray-400">High-Level Description Target (~50 words)</span>
              <span
                className={classNames(
                  'font-medium tabular-nums',
                  hldWords > 70 ? 'text-amber-300' : hldWords > 0 ? 'text-emerald-300' : 'text-rose-300',
                )}
              >
                {hldWords} words
              </span>
            </div>

            <label className="block">
              <div className="mb-1 flex items-center justify-between text-[11px]">
                <span className="text-gray-400">Medium (canonical)</span>
                {rawMedium && rawMedium !== canonicalMedium ? (
                  <span className="text-[10px] text-amber-300">Raw: &ldquo;{rawMedium}&rdquo;</span>
                ) : null}
              </div>
              <select
                value={canonicalMedium}
                disabled={disabled}
                onChange={event => onUpdateStyle({ medium: event.target.value })}
                className="h-8 w-full rounded-[4px] border border-gray-800 bg-gray-950 px-2.5 text-xs text-gray-100 outline-none focus:border-brand-600 disabled:opacity-50"
              >
                {IDEOGRAM_MEDIUM_OPTIONS.map(option => (
                  <option key={option} value={option}>
                    {MEDIUM_LABELS[option]}
                  </option>
                ))}
              </select>
            </label>

            {isPhoto ? (
              <label className="block">
                <span className="mb-1 block text-[11px] text-gray-400">Photographic Qualities (photo)</span>
                <textarea
                  value={photoDraft}
                  disabled={disabled}
                  rows={2}
                  placeholder="Camera/lens feel, focal depth, grain, exposure realism…"
                  onChange={event => setPhotoDraft(event.target.value)}
                  onBlur={() => {
                    if (!disabled && photoDraft !== photo) onUpdateStyle({ photo: photoDraft });
                  }}
                  className="w-full resize-none rounded-[4px] border border-gray-800 bg-gray-950 px-2.5 py-1.5 text-xs leading-4 text-gray-100 outline-none focus:border-brand-600 disabled:opacity-50"
                />
              </label>
            ) : (
              <label className="block">
                <span className="mb-1 block text-[11px] text-gray-400">Art Style (art_style)</span>
                <textarea
                  value={artStyleDraft}
                  disabled={disabled}
                  rows={2}
                  placeholder="Linework, brushwork, shader/material rendering, graphic finish…"
                  onChange={event => setArtStyleDraft(event.target.value)}
                  onBlur={() => {
                    if (!disabled && artStyleDraft !== artStyle) onUpdateStyle({ art_style: artStyleDraft });
                  }}
                  className="w-full resize-none rounded-[4px] border border-gray-800 bg-gray-950 px-2.5 py-1.5 text-xs leading-4 text-gray-100 outline-none focus:border-brand-600 disabled:opacity-50"
                />
              </label>
            )}

            <label className="block">
              <span className="mb-1 block text-[11px] text-gray-400">Aesthetics</span>
              <textarea
                value={aestheticsDraft}
                disabled={disabled}
                rows={2}
                placeholder="Visual genre, editorial tone, compositional mood…"
                onChange={event => setAestheticsDraft(event.target.value)}
                onBlur={() => {
                  if (!disabled && aestheticsDraft !== aesthetics) onUpdateStyle({ aesthetics: aestheticsDraft });
                }}
                className="w-full resize-none rounded-[4px] border border-gray-800 bg-gray-950 px-2.5 py-1.5 text-xs leading-4 text-gray-100 outline-none focus:border-brand-600 disabled:opacity-50"
              />
            </label>

            <label className="block">
              <span className="mb-1 block text-[11px] text-gray-400">Lighting</span>
              <textarea
                value={lightingDraft}
                disabled={disabled}
                rows={2}
                placeholder="Key/fill direction, shadow hardness, specular highlights…"
                onChange={event => setLightingDraft(event.target.value)}
                onBlur={() => {
                  if (!disabled && lightingDraft !== lighting) onUpdateStyle({ lighting: lightingDraft });
                }}
                className="w-full resize-none rounded-[4px] border border-gray-800 bg-gray-950 px-2.5 py-1.5 text-xs leading-4 text-gray-100 outline-none focus:border-brand-600 disabled:opacity-50"
              />
            </label>

            <label className="block">
              <div className="mb-1 flex items-center justify-between text-[11px]">
                <span className="text-gray-400">Ambient Background Shell</span>
                <span className="tabular-nums text-gray-500">{bgWords} words</span>
              </div>
              <textarea
                value={backgroundDraft}
                disabled={disabled}
                rows={3}
                placeholder="Ambient walls, sky, ground, or environment only—do not repeat boxed foreground nouns."
                onChange={event => setBackgroundDraft(event.target.value)}
                onBlur={() => {
                  if (!disabled && backgroundDraft !== background) onUpdateBackground(backgroundDraft);
                }}
                className="w-full resize-none rounded-[4px] border border-gray-800 bg-gray-950 px-2.5 py-1.5 text-xs leading-4 text-gray-100 outline-none focus:border-brand-600 disabled:opacity-50"
              />
            </label>

            {schemaWarnings.length > 0 ? (
              <div className="space-y-1.5 rounded-[4px] border border-amber-900/60 bg-amber-950/15 p-2.5">
                <div className="flex items-center justify-between text-[11px] font-medium text-amber-200">
                  <span>Ideogram 4 Verifier & Quality Lints</span>
                  <button
                    type="button"
                    disabled={disabled}
                    onClick={onNormalizeSchema}
                    className="text-[10px] text-brand-300 hover:text-brand-100"
                  >
                    Auto-fix structural
                  </button>
                </div>
                <ul className="space-y-1 text-[10px] leading-4 text-amber-100/85">
                  {schemaWarnings.map((warning, idx) => (
                    <li key={`${warning.id || 'warn'}-${idx}`} className="flex items-start gap-1.5">
                      <TriangleAlert className="mt-0.5 h-3 w-3 flex-none text-amber-400" />
                      <span>{warning.message}</span>
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}

            {mutationDisabledReason ? (
              <div className="rounded-[4px] border border-amber-900/50 bg-amber-950/20 px-2 py-1.5 text-[10px] leading-4 text-amber-200/80">
                {mutationDisabledReason}
              </div>
            ) : null}
          </>
        )}
      </div>
    </section>
  );
}
