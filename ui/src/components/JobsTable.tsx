import { useEffect, useMemo, useState } from 'react';
import QueueSyncStatus from './QueueSyncStatus';
import Link from '@/navigation/Link';
import { CgSpinner } from 'react-icons/cg';
import { ArrowRight, List, Loader2, Pause, Play, RefreshCw, Search } from 'lucide-react';
import useJobsList from '@/hooks/useJobsList';
import useJobSizes from '@/hooks/useJobSizes';
import { formatJobBytes, formatJobAge } from '@/utils/tableSort';
import UniversalTable, { TableColumn } from '@/components/UniversalTable';
import type { Job, Queue } from '@/types';
import JobActionBar from './JobActionBar';
import useQueueList from '@/hooks/useQueueList';
import { startQueue, stopQueue } from '@/utils/queue';
import useGPUInfo from '@/hooks/useGPUInfo';
import { HFDownloadProgressInline } from '@/components/HFDownloadProgress';
import { ComfyInstallProgressInline } from '@/components/ComfyInstallProgress';
import useWorkers from '@/hooks/useWorkers';
import { getTotalSteps } from '@/utils/jobs';
import { PageNotice, ProgressBar, QueueStateBadge, StatusBadge } from '@/components/OperatorPrimitives';
export type JobsViewStatus = 'loading' | 'ready' | 'error';
interface JobsTableProps {
  variant?: 'default' | 'dashboard';
  autoStartQueue?: boolean;
  onlyActive?: boolean;
  job_type?: string | null;
  onJobsChange?: (jobs: Job[]) => void;
  onQueuesChange?: (queues: Queue[]) => void;
  onStatusChange?: (status: JobsViewStatus) => void;
}
type JobGroup = {
  name: string;
  jobs: Job[];
  workerID: string;
  gpuIDs: string | null;
};
const activeJobStatuses = new Set(['queued', 'running', 'stopping']);
function isRemoteWorker(workerID: string) {
  return workerID !== 'local';
}
function jobDisplayTitle(row: Job) {
  if (row.job_type === 'caption') {
    const splits = (row.job_ref || '').split(/[/\\]/);
    return { prefix: 'Caption', title: splits[splits.length - 1] || row.name };
  }
  if (row.job_type === 'inference') return { prefix: 'Inference', title: row.name };
  if (row.job_type === 'generate') {
    return { prefix: 'Generate', title: row.name };
  }
  return { prefix: 'Train', title: row.name };
}
function jobDetailHref(job: Job) {
  return `/jobs/${encodeURIComponent(job.id)}`;
}
interface DashboardQueueGroupProps {
  group: JobGroup;
  queue: Queue | undefined;
  single: boolean;
  loading: boolean;
  jobsUnavailable: boolean;
  queueAvailable: boolean;
  queueError: boolean;
  onRefresh: () => void;
  onRefreshJobs: () => void;
}
function DashboardQueueGroup({
  group,
  queue,
  single,
  loading,
  jobsUnavailable,
  queueAvailable,
  queueError,
  onRefresh,
  onRefreshJobs,
}: DashboardQueueGroupProps) {
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const running = queue?.is_running === true;
  const toggleQueue = async () => {
    if (pending || !group.gpuIDs || !queueAvailable) return;
    setPending(true);
    setError(null);
    try {
      await (running ? stopQueue : startQueue)(group.gpuIDs, group.workerID);
      onRefresh();
    } catch {
      setError(`Could not ${running ? 'stop' : 'start'} this queue. Please try again.`);
    } finally {
      setPending(false);
    }
  };
  return (
    <div className="studio-queue-group">
      <div className="studio-section-heading studio-queue-heading">
        <h2 title={group.name}>{single ? 'Training queue' : group.name}</h2>
        <div className="studio-queue-controls">
          <span className="studio-queue-state">
            {running ? <Play size={13} /> : <Pause size={13} />}
            {queueError
              ? 'Queue unavailable'
              : !queueAvailable
                ? 'Checking queue'
                : running
                  ? 'Queue running'
                  : 'Queue stopped'}
          </span>
          <button
            type="button"
            onClick={() => void toggleQueue()}
            disabled={pending || !queueAvailable || !group.gpuIDs}
            className="studio-outline-button"
            aria-label={`${running ? 'Stop' : 'Start'} queue for ${group.name}`}
          >
            {pending ? (
              <Loader2 size={15} className="animate-spin" />
            ) : running ? (
              <Pause size={15} />
            ) : (
              <Play size={15} />
            )}
            {pending ? 'Please wait' : running ? 'Stop queue' : 'Start queue'}
          </button>
        </div>
      </div>
      {error && (
        <p className="studio-queue-notice" role="alert">
          {error}
        </p>
      )}
      {single && (group.jobs.length > 0 || group.workerID !== 'local' || group.gpuIDs !== '0') && (
        <p className="studio-group-label">
          {group.name} · GPU {group.gpuIDs}
        </p>
      )}
      {group.jobs.length === 0 ? (
        <div className="studio-queue-empty" role="status">
          <span className="studio-empty-icon">
            {loading ? <Loader2 size={34} className="animate-spin" /> : <List size={34} strokeWidth={1.6} />}
          </span>
          <h3>{loading ? 'Loading jobs' : jobsUnavailable ? 'Job data unavailable' : 'No active jobs'}</h3>
          <p>
            {loading
              ? 'Fetching the latest queue state.'
              : jobsUnavailable
                ? 'Refresh to reload the jobs for this queue.'
                : 'Your next training run starts here.'}
          </p>
        </div>
      ) : (
        <ul className="studio-job-list">
          {group.jobs.map(job => {
            const { prefix, title } = jobDisplayTitle(job);
            const total = job.job_type === 'train' ? (getTotalSteps(job) ?? 0) : 0;
            return (
              <li key={job.id}>
                <div className="studio-job-title-row">
                  <div className="min-w-0 flex-1">
                    <Link href={jobDetailHref(job)} className="studio-job-title">
                      {title}
                    </Link>
                    <div className="studio-job-meta">
                      <span>
                        {prefix} · GPU {job.gpu_ids}
                      </span>
                    </div>
                  </div>
                  <StatusBadge status={job.status} />
                </div>
                {job.job_type === 'train' && (
                  <div className="studio-job-progress">
                    <span>
                      {total ? `${job.step.toLocaleString()} / ${total.toLocaleString()} steps` : `Step ${job.step}`}
                    </span>
                    {total > 0 && <ProgressBar value={(job.step / total) * 100} />}
                  </div>
                )}
                <div className="studio-job-bottom">
                  <div className="min-w-0 break-words text-xs">
                    {job.comfy_install_progress ? (
                      <ComfyInstallProgressInline progress={job.comfy_install_progress} fallback={job.info} />
                    ) : (
                      <HFDownloadProgressInline progress={job.hf_download_progress} fallback={job.info} />
                    )}
                  </div>
                  <JobActionBar job={job} onRefresh={onRefreshJobs} autoStartQueue={false} />
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
export default function JobsTable({
  variant = 'default',
  onlyActive = false,
  job_type = null,
  onJobsChange,
  onQueuesChange,
  onStatusChange,
}: JobsTableProps) {
  const { jobs, status, refreshJobs, hasMore, loadMore, isRefreshing } = useJobsList({
    onlyActive,
    reloadInterval: 5000,
    job_type,
  });
  const fullList = variant !== 'dashboard' && !onlyActive;
  const sizes = useJobSizes(jobs, fullList);
  const { queues, status: queueStatus, freshness: queueFreshness, refreshQueues } = useQueueList(variant === 'dashboard' ? 5000 : null);
  const { gpuList, isGPUInfoLoaded } = useGPUInfo();
  const { workers, status: workerStatus, refreshWorkers } = useWorkers();
  const [filterText, setFilterText] = useState('');
  const [hasJobsLoaded, setHasJobsLoaded] = useState(false);
  const viewStatus: JobsViewStatus =
    status === 'error' || queueStatus === 'error' || workerStatus === 'error'
      ? 'error'
      : status === 'success' || hasJobsLoaded
        ? 'ready'
        : 'loading';
  if (status === 'success' && !hasJobsLoaded) setHasJobsLoaded(true);
  useEffect(() => {
    onStatusChange?.(viewStatus);
  }, [onStatusChange, viewStatus]);
  useEffect(() => {
    onJobsChange?.(jobs);
  }, [jobs, onJobsChange]);
  useEffect(() => {
    onQueuesChange?.(queues);
  }, [onQueuesChange, queues]);
  const refresh = () => {
    refreshJobs();
    refreshQueues();
  };
  const columns: TableColumn[] = [
    {
      title: 'Name',
      key: 'name',
      sortValue: row => jobDisplayTitle(row).title,
      render: row => {
        const { prefix, title } = jobDisplayTitle(row);
        const jobHref = jobDetailHref(row);
        return (
          <Link href={jobHref} className="flex min-w-0 items-center gap-2 font-medium text-gray-100">
            {['running', 'stopping'].includes(row.status) ? (
              <CgSpinner className="h-4 w-4 flex-none animate-spin text-brand-400" />
            ) : null}
            <span className="rounded-sm border border-gray-800 bg-gray-950 px-1.5 py-0.5 text-[10px] uppercase tracking-wide text-gray-500">
              {prefix}
            </span>
            <span className="truncate">{title}</span>
          </Link>
        );
      },
    },
    {
      title: 'Steps',
      key: 'steps',
      firstSortDirection: 'desc',
      sortValue: row => row.job_type === 'train' ? row.step : null,
      className: 'w-40',
      render: row => {
        if (row.job_type !== 'train') return <span className="text-gray-600">-</span>;
        const totalSteps = getTotalSteps(row);
        return (
          <div>
            <div className="text-xs text-gray-400">
              {totalSteps ? `${row.step} / ${totalSteps}` : `Step ${row.step}`}
            </div>
            {totalSteps ? <ProgressBar value={(row.step / totalSteps) * 100} className="mt-1" /> : null}
          </div>
        );
      },
    },
    ...(fullList ? ([
      {
        title: 'Local size',
        key: 'size',
        firstSortDirection: 'desc',
        sortValue: row => row.worker_id && row.worker_id !== 'local' ? null : sizes[row.id],
        render: row => {
          if (row.worker_id && row.worker_id !== 'local') return <span title="Remote disk size not available">—</span>;
          const size = sizes[row.id];
          return <span title={size === null ? 'Folder missing or unreadable' : size === undefined ? 'Size not yet available' : 'Cached local output bytes'}>
            {typeof size === 'number' ? formatJobBytes(size) : size === null ? '—' : '…'}
          </span>;
        },
        className: 'whitespace-nowrap',
      },
      {
        title: 'Last updated',
        key: 'updated_at',
        firstSortDirection: 'desc',
        sortValue: row => new Date(row.updated_at).getTime(),
        render: row => {
          const date = new Date(row.updated_at);
          return <span title={date.toLocaleString()}>{formatJobAge(date)}</span>;
        },
        className: 'whitespace-nowrap',
      },
    ] as TableColumn[]) : []),
    {
      title: 'Worker',
      key: 'worker_id',
      sortValue: row => row.worker_id === 'local' ? 'Local' : workers.find(worker => worker.id === row.worker_id)?.name || 'Remote',
      className: 'whitespace-nowrap',
      render: row => {
        if (row.worker_id === 'local') return <span>Local</span>;
        return <span>{workers.find(worker => worker.id === row.worker_id)?.name || 'Remote'}</span>;
      },
    },
    {
      title: 'GPU',
      key: 'gpu_ids',
      sortValue: row => row.gpu_ids || null,
      className: 'whitespace-nowrap',
    },
    {
      title: 'Status',
      key: 'status',
      sortValue: row => row.status || null,
      className: 'whitespace-nowrap',
      render: row => <StatusBadge status={row.status} />,
    },
    {
      title: 'Info',
      key: 'info',
      sortValue: row => row.info || null,
      className: 'max-w-xs truncate',
      render: row =>
        row.comfy_install_progress ? (
          <ComfyInstallProgressInline progress={row.comfy_install_progress} fallback={row.info} />
        ) : (
          <HFDownloadProgressInline progress={row.hf_download_progress} fallback={row.info} />
        ),
    },
    {
      title: 'Actions',
      key: 'actions',
      className: 'whitespace-nowrap text-right',
      render: row => <JobActionBar job={row} onRefresh={refreshJobs} autoStartQueue={false} />,
    },
  ];
  const filteredJobs = useMemo(() => {
    const query = filterText.trim().toLowerCase();
    if (!query) return jobs;
    return jobs.filter(job =>
      [job.name, null, job.status, job.info, job.job_type, job.job_ref, job.gpu_ids, job.worker_id]
        .filter(Boolean)
        .some(value => `${value}`.toLowerCase().includes(query)),
    );
  }, [filterText, jobs]);
  const jobsDict = useMemo<Record<string, JobGroup>>(() => {
    if (!isGPUInfoLoaded && variant !== 'dashboard') return {};
    if (filteredJobs.length === 0 && gpuList.length === 0 && queues.length === 0) return {};
    const jd: {
      [key: string]: JobGroup;
    } = {};
    const workerName = (workerID: string) => {
      if (workerID === 'local') return 'Local';
      return workers.find(worker => worker.id === workerID)?.name || 'Remote';
    };
    const gpuName = (workerID: string, gpuID: string) => {
      if (workerID === 'local') {
        return gpuList.find(gpu => `${gpu.index}` === gpuID)?.name || `GPU #${gpuID}`;
      }
      const worker = workers.find(worker => worker.id === workerID);
      try {
        const gpus = JSON.parse(worker?.gpus || '[]') as Array<{
          index: number;
          name: string;
        }>;
        return gpus.find(gpu => `${gpu.index}` === gpuID)?.name || `GPU #${gpuID}`;
      } catch {
        return `GPU #${gpuID}`;
      }
    };
    const ensureWorkerGpuGroup = (workerID: string, gpuIDs: string) => {
      const key = `${workerID}:${gpuIDs}`;
      if (!jd[key]) {
        jd[key] = {
          name: `${workerName(workerID)} / ${gpuName(workerID, gpuIDs)}`,
          jobs: [],
          workerID,
          gpuIDs,
        };
      }
      return jd[key];
    };
    gpuList.forEach(gpu => {
      jd[`local:${gpu.index}`] = {
        name: `Local / ${gpu.name}`,
        jobs: [],
        workerID: 'local',
        gpuIDs: `${gpu.index}`,
      };
    });
    queues.forEach(queue => {
      ensureWorkerGpuGroup(queue.worker_id, queue.gpu_ids);
    });
    jd.idle = { name: 'Idle / history', jobs: [], workerID: 'local', gpuIDs: null };
    filteredJobs.forEach(job => {
      const workerID = job.worker_id || 'local';
      const gpuIDs = job.gpu_ids || '0';
      const key = `${workerID}:${gpuIDs}`;
      if (isRemoteWorker(workerID)) {
        ensureWorkerGpuGroup(workerID, gpuIDs).jobs.push(job);
      } else if (activeJobStatuses.has(job.status) && (key in jd || variant === 'dashboard')) {
        ensureWorkerGpuGroup(workerID, gpuIDs).jobs.push(job);
      } else {
        jd.idle.jobs.push(job);
      }
    });
    Object.keys(jd).forEach(key => {
      if (key === 'idle') {
        jd[key].jobs.sort((a, b) => new Date(b.updated_at).getTime() - new Date(a.updated_at).getTime());
      } else {
        jd[key].jobs.sort((a, b) => {
          if (a.queue_position === null) return 1;
          if (b.queue_position === null) return -1;
          return a.queue_position - b.queue_position;
        });
      }
    });
    return jd;
  }, [filteredJobs, gpuList, isGPUInfoLoaded, queues, variant, workers]);
  let isLoading = status === 'loading' || queueStatus === 'loading' || workerStatus === 'loading' || !isGPUInfoLoaded;
  if (Object.keys(jobsDict).length > 0) isLoading = false;
  const tableError =
    status === 'error'
      ? 'Jobs could not be loaded.'
      : queueStatus === 'error'
        ? 'Queues could not be loaded.'
        : workerStatus === 'error'
          ? 'Workers could not be loaded.'
          : null;
  if (variant === 'dashboard') {
    const groups = Object.entries(jobsDict)
      .filter(([key]) => key !== 'idle')
      .sort(([a], [b]) => a.localeCompare(b));
    const retry = () => {
      refresh();
      refreshWorkers();
    };
    return (
      <div className="studio-queue-content">
        <QueueSyncStatus freshness={queueFreshness} workers={workers} />
        {groups.length !== 1 && (
          <div className="studio-section-heading">
            <h2>Training queue</h2>
            <button className="studio-icon-button" onClick={retry} aria-label="Refresh queues">
              <RefreshCw size={16} />
            </button>
          </div>
        )}
        {tableError && (
          <div className="studio-queue-notice" role="alert">
            {tableError}{' '}
            <button onClick={retry} className="studio-text-link">
              Retry
            </button>
          </div>
        )}
        {groups.map(([key, group]) => (
          <DashboardQueueGroup
            key={key}
            group={group}
            queue={queues.find(q => q.worker_id === group.workerID && q.gpu_ids === group.gpuIDs)}
            single={groups.length === 1}
            loading={viewStatus === 'loading'}
            jobsUnavailable={status === 'error'}
            queueAvailable={queueStatus === 'success' || (queueStatus === 'loading' && queues.length > 0)}
            queueError={queueStatus === 'error'}
            onRefresh={refresh}
            onRefreshJobs={refreshJobs}
          />
        ))}
        {groups.length === 0 && (
          <div className="studio-queue-empty">
            <span className="studio-empty-icon">
              {viewStatus === 'loading' ? <Loader2 size={34} className="animate-spin" /> : <List size={34} />}
            </span>
            <h3>
              {viewStatus === 'loading'
                ? 'Loading your workspace'
                : tableError
                  ? 'Queue data unavailable'
                  : 'No active jobs'}
            </h3>
            <p>
              {viewStatus === 'loading'
                ? 'Fetching jobs and worker information.'
                : tableError
                  ? 'Refresh to reconnect to your queues.'
                  : 'Your next training run starts here.'}
            </p>
          </div>
        )}
        <div className="studio-queue-footer">
          <Link href="/jobs" className="studio-text-link">
            View all jobs <ArrowRight size={16} />
          </Link>
        </div>
      </div>
    );
  }
  if (isLoading && Object.keys(jobsDict).length === 0) {
    return (
      <div className="operator-surface p-3">
        <PageNotice tone="neutral" title="Loading queues and jobs">
          Fetching queue state, workers, and GPU telemetry.
        </PageNotice>
      </div>
    );
  }
  const activeGroups = Object.keys(jobsDict)
    .sort()
    .filter(key => key !== 'idle');
  return (
    <div className="space-y-4">
      <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <div className="text-xs text-gray-500">
          {filteredJobs.length} of {jobs.length} jobs shown
          {onlyActive ? ' (active only)' : ''}
          {fullList && hasMore ? ' · Sorting loaded jobs only' : ''}
        </div>
        <label className="relative block w-full sm:w-72">
          <Search className="pointer-events-none absolute left-2 top-1/2 h-4 w-4 -translate-y-1/2 text-gray-500" />
          <input
            value={filterText}
            onChange={event => setFilterText(event.target.value)}
            placeholder="Filter jobs, status, GPU"
            className="h-8 w-full border border-gray-800 bg-gray-950 pl-8 pr-3 text-sm text-gray-100 placeholder:text-gray-500 focus:border-brand-700 focus:outline-none"
          />
        </label>
      </div>

      {tableError && (
        <PageNotice tone="danger" title="Queue data is incomplete">
          {tableError}
        </PageNotice>
      )}

      <QueueSyncStatus freshness={queueFreshness} workers={workers} />

      {activeGroups.map(groupKey => {
        const group = jobsDict[groupKey];
        const queue = queues.find(q => q.worker_id === group.workerID && q.gpu_ids === group.gpuIDs) as Queue;
        const queueRunning = queue?.is_running === true;
        return (
          <div key={groupKey}>
            <div className="flex flex-col gap-2 border border-b-0 border-gray-800 bg-gray-900 px-3 py-2 text-sm sm:flex-row sm:items-center">
              <div className="flex min-w-0 flex-1 items-center gap-2">
                <h2 className="truncate font-semibold text-gray-100">{group.name}</h2>
                <span className="rounded-sm border border-gray-700 bg-gray-950 px-2 py-0.5 text-xs text-gray-300">
                  GPU {group.gpuIDs}
                </span>
                <span className="text-xs text-gray-500">{group.jobs.length} jobs</span>
              </div>
              <div className="flex flex-wrap items-center gap-2 text-sm text-gray-300">
                <QueueStateBadge running={queueRunning} />
                {queueRunning ? (
                  <button
                    onClick={async () => {
                      await stopQueue(queue.gpu_ids as string, queue.worker_id);
                      refresh();
                    }}
                    className="operator-button border-rose-800 bg-rose-950/60 py-1 text-xs text-rose-100 hover:bg-rose-900"
                  >
                    Stop
                  </button>
                ) : (
                  <button
                    onClick={async () => {
                      await startQueue(group.gpuIDs as string, group.workerID);
                      refresh();
                    }}
                    className="operator-button border-emerald-800 bg-emerald-950/60 py-1 text-xs text-emerald-100 hover:bg-emerald-900"
                    disabled={!group.gpuIDs}
                  >
                    Start
                  </button>
                )}
              </div>
            </div>
            <UniversalTable
              columns={columns}
              sortable={fullList}
              rows={group.jobs}
              isLoading={isLoading}
              onRefresh={refresh}
              theadClassName={queueRunning ? 'text-emerald-300' : 'text-rose-300'}
              emptyTitle={queueRunning ? 'Queue is running with no jobs' : 'Queue is stopped with no jobs'}
              emptyDescription="Jobs assigned to this worker/GPU will appear here by queue position."
              errorMessage={tableError}
            />
          </div>
        );
      })}

      {!onlyActive && Object.keys(jobsDict).includes('idle') && (
        <div>
          <div className="flex border border-b-0 border-gray-800 bg-gray-900 px-3 py-2 text-sm">
            <div className="flex flex-1 items-center gap-2">
              <h2 className="font-semibold text-gray-100">Idle / history</h2>
              <span className="text-xs text-gray-500">{jobsDict['idle'].jobs.length} jobs</span>
            </div>
          </div>
          <UniversalTable
            columns={columns}
            sortable={fullList}
            defaultSort={{ key: 'updated_at', direction: 'desc' }}
            rows={jobsDict['idle'].jobs}
            isLoading={isLoading}
            onRefresh={refresh}
            emptyTitle={filterText ? 'No idle jobs match the filter' : 'No idle jobs'}
            emptyDescription="Completed, stopped, and failed jobs will appear here."
            errorMessage={tableError}
          />
        </div>
      )}
      {hasMore && (
        <button className="operator-button" disabled={isRefreshing} onClick={loadMore}>
          Load more jobs
        </button>
      )}
    </div>
  );
}
