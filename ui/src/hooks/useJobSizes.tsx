'use client';

import { useRef } from 'react';
import type { Job } from '@/types';
import useScopedState from './useScopedState';
import usePollLoop from './usePollLoop';
import { apiClient } from '@/utils/api';

export default function useJobSizes(jobs: Job[], enabled: boolean) {
  // Only the full jobs view requests local sizes. Poll one bounded batch of
  // loaded rows per tick, without re-querying history or remote workers.
  const ids = enabled ? jobs.filter(job => (job.worker_id || 'local') === 'local').map(job => job.id).sort() : [];
  const scope = JSON.stringify(ids);
  const [sizes, setSizes] = useScopedState<Record<string, number | null>>(enabled, {});
  const cursor = useRef(0);
  usePollLoop(async signal => {
    if (!ids.length) return;
    const start = cursor.current % (Math.ceil(ids.length / 50)) * 50;
    const batch = ids.slice(start, start + 50);
    const params = new URLSearchParams();
    batch.forEach(id => params.append('id', id));
    const response = await apiClient.get<{ sizes: Record<string, number | null> }>('/api/jobs/sizes', { params, signal });
    if (signal.aborted || !response.data?.sizes) return;
    cursor.current++;
    setSizes(previous => {
      const next = Object.fromEntries(ids.filter(id => Object.hasOwn(previous, id)).map(id => [id, previous[id]]));
      for (const id of batch) {
        const size = response.data.sizes[id];
        if (size === null || (typeof size === 'number' && Number.isSafeInteger(size) && size >= 0)) next[id] = size;
        // A missing result is still scanning. Keep the last known cached size.
      }
      return next;
    });
  }, enabled && ids.length ? 5000 : null, [scope]);
  return sizes;
}
