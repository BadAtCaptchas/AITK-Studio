'use client';
import { useEffect } from 'react';
import useScopedState from './useScopedState';
import { apiClient } from '@/utils/api';

type Resolver = {
  refreshKey: number;
  resolve: (caption: string) => void;
  reject: (err: unknown) => void;
};
type CachedCaption = {
  value: string;
  refreshKey: number;
};

const pending = new Map<string, Resolver[]>();
const cache = new Map<string, CachedCaption>();
let flushTimer: ReturnType<typeof setTimeout> | null = null;
const FLUSH_DELAY_MS = 30;
const MAX_BATCH = 200;

function scheduleFlush() {
  if (flushTimer) return;
  flushTimer = setTimeout(flush, FLUSH_DELAY_MS);
}

async function flush() {
  flushTimer = null;
  if (pending.size === 0) return;

  const paths: string[] = [];
  for (const path of pending.keys()) {
    paths.push(path);
    if (paths.length >= MAX_BATCH) break;
  }
  const batchResolvers = paths.map(p => ({ path: p, resolvers: pending.get(p) ?? [] }));
  for (const p of paths) pending.delete(p);

  try {
    const res = await apiClient.post('/api/caption/getBatch', { imgPaths: paths });
    const captions: Record<string, string> =
      res.data && typeof res.data === 'object' && res.data.captions && typeof res.data.captions === 'object'
        ? (res.data.captions as Record<string, string>)
        : {};
    for (const { path, resolvers } of batchResolvers) {
      const value = typeof captions[path] === 'string' ? captions[path] : '';
      const maxRefreshKey = resolvers.reduce((max, r) => Math.max(max, r.refreshKey), 0);
      cache.set(path, { value, refreshKey: maxRefreshKey });
      for (const r of resolvers) r.resolve(value);
    }
  } catch (err) {
    for (const { resolvers } of batchResolvers) {
      for (const r of resolvers) r.reject(err);
    }
  }

  if (pending.size > 0) scheduleFlush();
}

function requestCaption(path: string, refreshKey: number, signal?: AbortSignal): Promise<string> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException('Aborted', 'AbortError'));
      return;
    }
    const resolver: Resolver = { refreshKey, resolve, reject };
    const list = pending.get(path);
    if (list) {
      list.push(resolver);
    } else {
      pending.set(path, [resolver]);
    }
    if (signal) {
      const onAbort = () => {
        const arr = pending.get(path);
        if (arr) {
          const idx = arr.indexOf(resolver);
          if (idx >= 0) arr.splice(idx, 1);
          if (arr.length === 0) pending.delete(path);
        }
        reject(new DOMException('Aborted', 'AbortError'));
      };
      signal.addEventListener('abort', onAbort, { once: true });
    }
    scheduleFlush();
  });
}

export function invalidateCaption(path: string) {
  cache.delete(path);
}

export function setCachedCaption(path: string, caption: string, refreshKey?: number) {
  const existing = cache.get(path);
  cache.set(path, {
    value: caption,
    refreshKey: refreshKey ?? existing?.refreshKey ?? Number.MAX_SAFE_INTEGER,
  });
}

export default function useCaptionBatch(imgPath: string | null, refreshKey: number = 0) {
  const scope = JSON.stringify([imgPath, refreshKey]);
  const [caption, setCaption] = useScopedState<string>(scope, () => {
    if (!imgPath) return '';
    return cache.get(imgPath)?.value ?? '';
  });
  const [isLoaded, setIsLoaded] = useScopedState(scope, () => {
    if (!imgPath) return false;
    const cached = cache.get(imgPath);
    return Boolean(cached && cached.refreshKey >= refreshKey);
  });

  useEffect(() => {
    if (!imgPath) return;
    const cached = cache.get(imgPath);
    if (cached && cached.refreshKey >= refreshKey) {
      setCaption(cached.value);
      setIsLoaded(true);
      return;
    }
    if (cached && cached.refreshKey < refreshKey) {
      invalidateCaption(imgPath);
    }

    let cancelled = false;
    const controller = new AbortController();
    requestCaption(imgPath, refreshKey, controller.signal)
      .then(value => {
        if (cancelled) return;
        setCaption(value);
        setIsLoaded(true);
      })
      .catch(err => {
        if (err?.name === 'AbortError' || cancelled) return;
        console.error('Error fetching caption:', err);
        setIsLoaded(true);
      });

    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [imgPath, refreshKey, setCaption, setIsLoaded]);

  return { caption, isLoaded, setCaption };
}
