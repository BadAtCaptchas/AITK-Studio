'use client';

import classNames from 'classnames';
import {
  ChevronRight,
  Loader2,
  Lock,
  MessageSquareText,
  Plus,
  Sparkles,
  Trash2,
  Unlock,
  X,
} from 'lucide-react';
import { rectToBox, type IdeogramElementType, type NormalizedBox } from '@/utils/ideogramCaption';
import { AUTO_BOX_PROVIDERS, BOX_COLORS, OLLAMA_VISION_MODELS, OPENROUTER_BOX_MODELS } from './constants';
import type { BoxRect } from './types';
import { normalizeHexColor } from './utils';

type LayerRecord = Record<string, unknown>;

function layerRecord(value: unknown): LayerRecord | null {
  return typeof value === 'object' && value !== null ? (value as LayerRecord) : null;
}

function layerString(value: unknown) {
  return typeof value === 'string' ? value : '';
}

export function StandaloneLayerDetailsPanel({
  selectedElement,
  selectedElementIndex,
  selectedLayerColor,
  selectedRect,
  selectedLocked = false,
  selectedPalette = [],
  mutationDisabledReason = '',
  layerCaptionStatus,
  selectedLayerIsCaptioning,
  canCaptionSelectedLayer,
  layerCaptionDisabledReason,
  overwriteLayerText = false,
  autoBoxProvider = 'openrouter',
  autoBoxModel = '',
  remoteWorkerId = '',
  remoteWorkerOptions = [],
  isBatchCaptioningLayers = false,
  batchLayerCaptionProgress = null,
  canBatchCaptionLayers = false,
  onSelectedFieldChange,
  onSelectedTypeChange,
  onChangeBox,
  onToggleLocked,
  onSelectedPaletteChange,
  onOverwriteLayerTextChange,
  onAutoBoxProviderChange,
  onAutoBoxModelChange,
  onRemoteWorkerChange,
  onCaptionSelectedLayer,
  onBatchCaptionLayers,
  onCancelBatchCaptionLayers,
}: {
  selectedElement: unknown | null;
  selectedElementIndex: number | null;
  selectedLayerColor: string;
  selectedRect: BoxRect | null;
  selectedLocked?: boolean;
  selectedPalette?: string[];
  mutationDisabledReason?: string;
  layerCaptionStatus: string;
  selectedLayerIsCaptioning: boolean;
  canCaptionSelectedLayer: boolean;
  layerCaptionDisabledReason: string;
  overwriteLayerText?: boolean;
  autoBoxProvider?: string;
  autoBoxModel?: string;
  remoteWorkerId?: string;
  remoteWorkerOptions?: Array<{ value: string; label: string }>;
  isBatchCaptioningLayers?: boolean;
  batchLayerCaptionProgress?: { completed: number; total: number } | null;
  canBatchCaptionLayers?: boolean;
  onSelectedFieldChange: (field: 'desc' | 'text', value: string) => void;
  onSelectedTypeChange: (type: IdeogramElementType) => void;
  onChangeBox: (elementIndex: number, box: NormalizedBox) => void;
  onToggleLocked?: (elementIndex: number) => void;
  onSelectedPaletteChange?: (colors: string[]) => void;
  onOverwriteLayerTextChange?: (overwrite: boolean) => void;
  onAutoBoxProviderChange?: (provider: string) => void;
  onAutoBoxModelChange?: (model: string) => void;
  onRemoteWorkerChange?: (workerId: string) => void;
  onCaptionSelectedLayer: () => void;
  onBatchCaptionLayers?: (onlyEmpty: boolean) => void;
  onCancelBatchCaptionLayers?: () => void;
}) {
  const element = layerRecord(selectedElement);
  const isText = element?.type === 'text';
  const label = isText ? layerString(element?.text) : layerString(element?.desc);
  const description = layerString(element?.desc);
  const mutationDisabled = Boolean(mutationDisabledReason);
  const editDisabled = mutationDisabled || selectedLocked;
  const descWordCount = description.trim() ? description.trim().split(/\s+/).length : 0;
  const autoBoxModels = autoBoxProvider === 'openrouter' ? OPENROUTER_BOX_MODELS : OLLAMA_VISION_MODELS;
  const modelListId = `standalone-layer-caption-models-${autoBoxProvider}`;

  return (
    <section className="flex min-h-0 flex-1 flex-col border-t border-gray-800 bg-gray-950">
      <div className="flex h-9 flex-none items-center justify-between px-3 text-xs font-medium text-gray-400">
        <span>Layer properties</span>
        {onBatchCaptionLayers ? (
          <div className="flex items-center gap-1.5">
            {isBatchCaptioningLayers ? (
              <>
                <span className="text-[10px] tabular-nums text-brand-300">
                  {batchLayerCaptionProgress
                    ? `Captioning ${batchLayerCaptionProgress.completed}/${batchLayerCaptionProgress.total}…`
                    : 'Captioning…'}
                </span>
                {onCancelBatchCaptionLayers ? (
                  <button
                    type="button"
                    onClick={onCancelBatchCaptionLayers}
                    className="inline-flex h-6 items-center gap-1 rounded-[3px] border border-rose-800 bg-rose-950/40 px-1.5 text-[10px] text-rose-200 hover:bg-rose-900/60"
                  >
                    <X className="h-3 w-3" />
                    Stop
                  </button>
                ) : null}
              </>
            ) : (
              <>
                <button
                  type="button"
                  disabled={!canBatchCaptionLayers}
                  onClick={() => onBatchCaptionLayers(true)}
                  title="Auto-caption unlocked layers with empty or placeholder descriptions"
                  className="inline-flex h-6 items-center gap-1 rounded-[3px] border border-gray-800 bg-gray-900 px-2 text-[10px] text-gray-200 hover:border-brand-700 hover:text-brand-100 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  <Sparkles className="h-3 w-3 text-brand-300" />
                  Caption Empty
                </button>
                <button
                  type="button"
                  disabled={!canBatchCaptionLayers}
                  onClick={() => onBatchCaptionLayers(false)}
                  title="Re-caption all unlocked layers using zoomed region crops"
                  className="inline-flex h-6 items-center gap-1 rounded-[3px] border border-gray-800 bg-gray-900 px-2 text-[10px] text-gray-300 hover:border-brand-700 hover:text-brand-100 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  All Unlocked
                </button>
              </>
            )}
          </div>
        ) : null}
      </div>

      {!element || selectedElementIndex == null ? (
        <div className="mx-3 rounded-[4px] border border-dashed border-gray-800 px-3 py-4 text-xs leading-5 text-gray-500">
          Select a layer to edit its label, type, geometry, palette, and description.
        </div>
      ) : (
        <div className="operator-scrollbar-none min-h-0 flex-1 space-y-2 overflow-y-auto px-3 pb-2">
          <div className="grid grid-cols-[minmax(0,1fr)_128px_34px] items-end gap-2">
            <label className="min-w-0">
              <span className="mb-1 block text-[11px] text-gray-500">{isText ? 'Visible Text' : 'Label'}</span>
              <span className="flex h-8 items-center gap-2 rounded-[4px] border border-gray-800 bg-gray-950 px-2.5 focus-within:border-brand-600">
                <span className="h-2.5 w-2.5 flex-none rounded-full" style={{ backgroundColor: selectedLayerColor }} />
                <input
                  value={label}
                  disabled={editDisabled}
                  onChange={event => onSelectedFieldChange(isText ? 'text' : 'desc', event.target.value)}
                  className="min-w-0 flex-1 bg-transparent text-xs text-gray-100 outline-none disabled:opacity-50"
                />
              </span>
            </label>
            <div className="grid h-8 grid-cols-2 overflow-hidden rounded-[4px] border border-gray-800 bg-gray-950">
              {(
                [
                  ['obj', 'Object'],
                  ['text', 'Text'],
                ] as const
              ).map(([value, text]) => {
                const active = value === (isText ? 'text' : 'obj');
                return (
                  <button
                    key={value}
                    type="button"
                    disabled={editDisabled}
                    onClick={() => onSelectedTypeChange(value)}
                    className={classNames('text-xs transition-colors disabled:opacity-45', {
                      'bg-brand-900/70 text-brand-50': active,
                      'text-gray-400 hover:bg-white/5 hover:text-gray-100': !active,
                    })}
                  >
                    {text}
                  </button>
                );
              })}
            </div>
            {onToggleLocked ? (
              <button
                type="button"
                disabled={mutationDisabled}
                onClick={() => onToggleLocked(selectedElementIndex)}
                title={selectedLocked ? 'Unlock selected layer' : 'Lock selected layer'}
                aria-label={selectedLocked ? 'Unlock selected layer' : 'Lock selected layer'}
                className={classNames(
                  'flex h-8 w-[34px] items-center justify-center rounded-[4px] border border-gray-800 bg-gray-950 hover:text-white disabled:opacity-45',
                  selectedLocked ? 'text-amber-300' : 'text-gray-500',
                )}
              >
                {selectedLocked ? <Lock className="h-4 w-4" /> : <Unlock className="h-4 w-4" />}
              </button>
            ) : null}
          </div>

          {selectedRect ? (
            <div>
              <div className="mb-1 flex items-center justify-between text-[11px] text-gray-500">
                <span>Bounding box</span>
                <span className="tabular-nums">ID #{String(selectedElementIndex + 1).padStart(2, '0')}</span>
              </div>
              <div className="grid grid-cols-4 gap-2">
                {(['x', 'y', 'w', 'h'] as const).map(field => (
                  <label
                    key={field}
                    className="flex h-8 min-w-0 items-center gap-1 rounded-[4px] border border-gray-800 bg-gray-950 px-2"
                  >
                    <span className="text-[10px] uppercase text-gray-600">{field}</span>
                    <input
                      type="number"
                      min={0}
                      max={1000}
                      disabled={editDisabled}
                      value={selectedRect[field]}
                      onChange={event => {
                        const nextRect = { ...selectedRect, [field]: Number(event.target.value) };
                        onChangeBox(selectedElementIndex, rectToBox(nextRect));
                      }}
                      className="min-w-0 flex-1 bg-transparent text-right text-xs tabular-nums text-gray-100 outline-none disabled:opacity-50"
                    />
                  </label>
                ))}
              </div>
            </div>
          ) : (
            <div className="rounded-[4px] border border-dashed border-gray-800 px-3 py-2 text-[11px] text-gray-500">
              No box yet. Choose Box or Text, then draw on the image (or run Caption Layer to localize).
            </div>
          )}

          <label className="block">
            <div className="mb-1 flex items-center justify-between text-[11px] text-gray-500">
              <span>Description (~60w max)</span>
              <span className={classNames('tabular-nums', descWordCount > 60 ? 'text-amber-300' : 'text-gray-600')}>
                {descWordCount}w · {description.length}/500
              </span>
            </div>
            <textarea
              value={description}
              rows={2}
              disabled={editDisabled}
              onChange={event => onSelectedFieldChange('desc', event.target.value)}
              className="h-12 w-full resize-none rounded-[4px] border border-gray-800 bg-gray-950 px-2.5 py-1.5 text-xs leading-4 text-gray-100 outline-none focus:border-brand-600 disabled:opacity-50"
            />
          </label>

          {onSelectedPaletteChange ? (
            <div>
              <div className="mb-1 flex items-center justify-between text-[11px] text-gray-500">
                <span>Layer Palette</span>
                {selectedPalette.length < 5 ? (
                  <button
                    type="button"
                    disabled={editDisabled}
                    onClick={() =>
                      onSelectedPaletteChange([
                        ...selectedPalette,
                        BOX_COLORS[selectedPalette.length % BOX_COLORS.length],
                      ])
                    }
                    className="inline-flex items-center gap-0.5 text-[10px] text-brand-300 hover:text-brand-100 disabled:opacity-40"
                  >
                    <Plus className="h-3 w-3" />
                    Add color
                  </button>
                ) : null}
              </div>
              {selectedPalette.length === 0 ? (
                <div className="text-[10px] text-gray-600">No layer colors assigned.</div>
              ) : (
                <div className="flex flex-wrap gap-1.5">
                  {selectedPalette.map((rawColor, colorIdx) => {
                    const hex = normalizeHexColor(rawColor) || BOX_COLORS[colorIdx % BOX_COLORS.length];
                    return (
                      <span
                        key={`${rawColor}-${colorIdx}`}
                        className="inline-flex h-7 items-center gap-1 rounded-[4px] border border-gray-800 bg-gray-900 px-1.5"
                      >
                        <input
                          type="color"
                          disabled={editDisabled}
                          value={hex}
                          aria-label={`Layer color ${colorIdx + 1}`}
                          onChange={event => {
                            const next = [...selectedPalette];
                            next[colorIdx] = event.target.value.toUpperCase();
                            onSelectedPaletteChange(next);
                          }}
                          className="h-4 w-4 cursor-pointer rounded border-0 bg-transparent p-0"
                        />
                        <span className="font-mono text-[10px] text-gray-300">{hex}</span>
                        <button
                          type="button"
                          disabled={editDisabled}
                          title={`Remove ${hex}`}
                          onClick={() =>
                            onSelectedPaletteChange(selectedPalette.filter((_, index) => index !== colorIdx))
                          }
                          className="text-gray-500 hover:text-rose-300 disabled:opacity-40"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </span>
                    );
                  })}
                </div>
              )}
            </div>
          ) : null}

          {onAutoBoxProviderChange && onAutoBoxModelChange ? (
            <div className="grid grid-cols-2 gap-2 pt-0.5">
              <label>
                <span className="mb-0.5 block text-[10px] text-gray-500">Vision Provider</span>
                <select
                  value={autoBoxProvider}
                  onChange={event => onAutoBoxProviderChange(event.target.value)}
                  className="h-7 w-full rounded-[4px] border border-gray-800 bg-gray-950 px-2 text-[11px] text-gray-100 outline-none focus:border-brand-600"
                >
                  {AUTO_BOX_PROVIDERS.map(provider => (
                    <option key={provider.value} value={provider.value}>
                      {provider.label}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                <span className="mb-0.5 block text-[10px] text-gray-500">Model</span>
                <input
                  value={autoBoxModel}
                  list={modelListId}
                  onChange={event => onAutoBoxModelChange(event.target.value)}
                  className="h-7 w-full rounded-[4px] border border-gray-800 bg-gray-950 px-2 text-[11px] text-gray-100 outline-none focus:border-brand-600"
                />
                <datalist id={modelListId}>
                  {autoBoxModels.map(model => (
                    <option key={model.value} value={model.value}>
                      {model.label}
                    </option>
                  ))}
                </datalist>
              </label>
              {autoBoxProvider === 'remote_ollama' && onRemoteWorkerChange ? (
                <label className="col-span-2">
                  <span className="mb-0.5 block text-[10px] text-gray-500">Remote Ollama</span>
                  <select
                    value={remoteWorkerId}
                    onChange={event => onRemoteWorkerChange(event.target.value)}
                    className="h-7 w-full rounded-[4px] border border-gray-800 bg-gray-950 px-2 text-[11px] text-gray-100 outline-none focus:border-brand-600"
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
            </div>
          ) : null}

          {isText && onOverwriteLayerTextChange ? (
            <label className="flex items-center gap-2 text-[11px] text-gray-400">
              <input
                type="checkbox"
                checked={overwriteLayerText}
                onChange={event => onOverwriteLayerTextChange(event.target.checked)}
                className="h-3.5 w-3.5 accent-brand-400"
              />
              Update visible text via OCR when captioning
            </label>
          ) : null}

          <button
            type="button"
            disabled={!canCaptionSelectedLayer || selectedLocked}
            onClick={onCaptionSelectedLayer}
            title={
              selectedLocked
                ? 'Unlock this layer before auto-captioning.'
                : layerCaptionDisabledReason || 'Caption selected layer using zoomed region crop'
            }
            className="flex min-h-10 w-full items-center gap-2 rounded-[4px] border border-gray-800 bg-gray-950 px-3 text-left text-xs text-gray-200 hover:border-brand-800 hover:bg-brand-950/20 disabled:cursor-not-allowed disabled:opacity-45"
          >
            {selectedLayerIsCaptioning ? (
              <Loader2 className="h-4 w-4 flex-none animate-spin text-brand-300" />
            ) : (
              <MessageSquareText className="h-4 w-4 flex-none text-gray-400" />
            )}
            <span className="min-w-0 flex-1">
              <span className="block font-medium">Caption layer (Region Crop)</span>
              <span className="block truncate text-[10px] text-gray-600">
                {layerCaptionStatus || 'Generate or refine description & palette from region crop'}
              </span>
            </span>
            <ChevronRight className="h-4 w-4 flex-none text-gray-500" />
          </button>
        </div>
      )}
    </section>
  );
}
