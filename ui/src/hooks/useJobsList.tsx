'use client';
import useCommittedRef from './useCommittedRef';
import useScopedState from './useScopedState';
import { useCallback, useEffect, useRef } from 'react';
import type { Job } from '@/types';
import { apiClient } from '@/utils/api';
import usePollLoop from './usePollLoop';
type UseJobsListProps = {
  onlyActive?: boolean;
  reloadInterval?: number | null;
  job_type?: string | null;
  view?: 'active' | 'history' | 'failed' | 'all';
};
type Page = {
  statusCounts?: Record<string, number> | null;
  jobs: Job[];
  nextCursor: string | null;
  freshness?: { updatedAt: string; failed: number } | null;
};
export default function useJobsList({
  onlyActive = false,
  reloadInterval = null,
  job_type = null,
  view = 'all',
}: UseJobsListProps = {}) {
  const scope = JSON.stringify([job_type, onlyActive, view]);
  const [jobs, setJobs] = useScopedState<Job[]>(scope, []);
  const [status, setStatus] = useScopedState<'idle' | 'loading' | 'success' | 'error'>(scope, 'idle');
  const [isRefreshing, setRefreshing] = useScopedState(scope, false);
  const [nextCursor, setNextCursor] = useScopedState<string | null>(scope, null);
  const [statusCounts, setStatusCounts] = useScopedState<Record<string, number> | null>(scope, null);
  const [freshness, setFreshness] = useScopedState<Page['freshness']>(scope, null);
  const activeScope = useCommittedRef(scope);
  const pages = useRef<Array<Page & { cursor: string | null; readVersion: number }>>([]);
  const readVersion = useRef(0);
  const pollPage = useRef(0);
  const inflight = useRef<AbortController | null>(null);
  const refreshJobs = useCallback(
    async (signal?: AbortSignal, more = false) => {
      if (inflight.current || activeScope.current !== scope) return;
      const controller = new AbortController();
      inflight.current = controller;
      const abort = () => {
        if (inflight.current === controller) inflight.current = null;
        controller.abort();
      };
      signal?.addEventListener('abort', abort, { once: true });
      if (signal?.aborted) abort();
      setRefreshing(true);
      setStatus(current => (current === 'idle' ? 'loading' : current));
      try {
        // One bounded page per poll; rotate through loaded pages instead of re-fetching
        // the entire history on every tick. Load more fetches only the next page.
        const index = more ? pages.current.length : pollPage.current % Math.max(1, pages.current.length);
        const cursor = more ? (pages.current.at(-1)?.nextCursor ?? null) : (pages.current[index]?.cursor ?? null);
        if (more && !cursor) return;
        const response = await apiClient.get<Page>('/api/jobs', {
          params: {
            job_type: job_type || undefined,
            view: onlyActive ? 'active' : view,
            cursor: cursor || undefined,
            limit: 50,
          },
          signal: controller.signal,
        });
        const data = response.data;
        if (!Array.isArray(data.jobs) || (data.nextCursor !== null && typeof data.nextCursor !== 'string'))
          throw new Error('Invalid job page');
        if (controller.signal.aborted || activeScope.current !== scope) return;
        pages.current[index] = { ...data, cursor, readVersion: ++readVersion.current };
        if (!data.nextCursor) pages.current = pages.current.slice(0, index + 1);
        else if (pages.current[index + 1]) pages.current[index + 1].cursor = data.nextCursor;
        pollPage.current = index + 1;
        setFreshness(data.freshness);
        setStatusCounts(data.statusCounts ?? null);
        // Rows can cross a page boundary while loaded pages refresh independently.
        // Keep the newest received row, rather than letting a later cached page overwrite it.
        const newest = new Map<string, { job: Job; readVersion: number }>();
        for (const page of pages.current) {
          for (const job of page.jobs) {
            if ((newest.get(job.id)?.readVersion ?? -1) < page.readVersion)
              newest.set(job.id, { job, readVersion: page.readVersion });
          }
        }
        setJobs([...newest.values()].map(item => item.job));
        setNextCursor(pages.current.at(-1)?.nextCursor ?? null);
        setStatus('success');
      } catch {
        if (!controller.signal.aborted && activeScope.current === scope) setStatus('error');
      } finally {
        signal?.removeEventListener('abort', abort);
        if (inflight.current === controller) inflight.current = null;
        if (activeScope.current === scope) setRefreshing(false);
      }
    },
    [
      job_type,
      onlyActive,
      view,
      scope,
      setRefreshing,
      setStatus,
      setFreshness,
      setStatusCounts,
      setJobs,
      setNextCursor,
    ],
  );
  useEffect(() => {
    pages.current = [];
    readVersion.current = 0;
    pollPage.current = 0;
    return () => {
      inflight.current?.abort();
      inflight.current = null;
    };
  }, [scope]);
  usePollLoop(signal => refreshJobs(signal), reloadInterval, [scope]);
  return {
    jobs,
    setJobs,
    statusCounts,
    status,
    isRefreshing,
    freshness,
    hasMore: !!nextCursor,
    loadMore: () => refreshJobs(undefined, true),
    refreshJobs: () => refreshJobs(),
  };
}
