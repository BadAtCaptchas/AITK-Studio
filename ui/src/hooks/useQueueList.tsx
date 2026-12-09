'use client';

import { useCallback, useRef, useState } from 'react';
import type { Queue } from '@/types';
import { apiClient } from '@/utils/api';
import usePollLoop from './usePollLoop';
import { parseQueueSnapshot, type QueueFreshness } from '@/utils/queueSnapshot';

export default function useQueueList(reloadInterval: number | null = null) {
  const [queues, setQueues] = useState<Queue[]>([]);
  const [freshness, setFreshness] = useState<QueueFreshness[]>([]);
  const [status, setStatus] = useState<'idle' | 'loading' | 'success' | 'error'>('idle');
  const requestSeqRef = useRef(0);

  const fetchQueues = useCallback((signal?: AbortSignal) => {
    const requestSeq = ++requestSeqRef.current;
    setStatus('loading');
    return apiClient
      .get<unknown>('/api/queue', { signal })
      .then(res => parseQueueSnapshot(res.data))
      .then(data => {
        if (signal?.aborted || requestSeq !== requestSeqRef.current) return;
        setQueues(data.queues);
        setFreshness(data.freshness);
        setStatus('success');
      })
      .catch(() => {
        if (signal?.aborted || requestSeq !== requestSeqRef.current) return;
        setStatus('error');
      });
  }, []);
  usePollLoop(signal => fetchQueues(signal), reloadInterval);

  return { queues, setQueues, status, freshness, refreshQueues: () => fetchQueues() };
}
