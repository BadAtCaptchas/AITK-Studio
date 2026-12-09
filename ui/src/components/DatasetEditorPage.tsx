'use client';
import useScopedState from '@/hooks/useScopedState';
import { getTrainingReturnPath } from '@/hooks/useTrainingDraft';
import { useEffect, useState, useMemo, useCallback, useRef } from 'react';
import { useRouter, useSearchParams } from '@/navigation';
import { ArrowLeft, Ban, ChevronRight, ImageOff, Loader2, MoreHorizontal, Pencil, Trash2 } from 'lucide-react';
import DatasetImageStudio, {
  type DatasetStudioItem,
  type DeleteImagesResult,
} from '@/components/DatasetImageStudio';
import { Button } from '@headlessui/react';
import AddImagesModal, { openImagesModal, useOpenImagesModalOnDrag } from '@/components/AddImagesModal';
import { Modal } from '@/components/Modal';
import { openConfirm } from '@/components/ConfirmModal';
import { TextInput } from '@/components/formInputs';
import { TopBar, MainContent } from '@/components/layout';
import { apiClient } from '@/utils/api';
import useSettings from '@/hooks/useSettings';
import { pathJoin } from '@/utils/basic';
import { normalizeDatasetImageListItem, type DatasetImageListItem } from '@/utils/datasetMedia';
import AutoCaptionButton from '@/components/AutoCaptionButton';
import DatasetWatchFoldersButton from '@/components/DatasetWatchFoldersButton';
import DatasetWatcherProgressBadge from '@/components/DatasetWatcherProgressBadge';
import { PageNotice } from '@/components/OperatorPrimitives';
import { openCaptionDatasetModal } from '@/components/CaptionDatasetModal';
import useDatasetWatcherLiveRefresh from '@/hooks/useDatasetWatcherLiveRefresh';
import { aggregateAutoCaptionProgress } from '@/utils/datasetWatcherStatus';
import type { DatasetSummary } from '@/types';
import { makeRemoteDatasetRef } from '@/utils/remoteDatasetRefs';
import DatasetActionBar from '@/components/DatasetActionBar';
import LayeredDocumentsButton from '@/components/LayeredDocumentsButton';
import CaptionMonitor from '@/components/CaptionMonitor';
type DatasetEditorPageProps = {
  datasetName: string;
  datasetRoot?: string | null;
  returnHref?: string | null;
};
export default function DatasetEditorPage({
  datasetName,
  datasetRoot = null,
  returnHref = null,
}: DatasetEditorPageProps) {
  const [imgList, setImgList] = useState<DatasetImageListItem[]>([]);
  const [isAutoCaptioning, setIsAutoCaptioning] = useState(false);
  const [hasStudioUnsavedChanges, setHasStudioUnsavedChanges] = useState(false);
  const hasStudioUnsavedChangesRef = useRef(false);
  const router = useRouter();
  const searchParams = useSearchParams();
  const workerID = searchParams.get('worker_id') || 'local';
  const isRemoteDataset = workerID !== 'local';
  const datasetRef = useMemo(
    () => (isRemoteDataset ? makeRemoteDatasetRef(workerID, datasetName) : null),
    [datasetName, isRemoteDataset, workerID],
  );
  const [status, setStatus] = useState<'idle' | 'loading' | 'success' | 'error'>('idle');
  const { settings } = useSettings();
  const [isRenameModalOpen, setIsRenameModalOpen] = useState(false);
  const [renameDatasetName, setRenameDatasetName] = useState(datasetName);
  const [isRenamingDataset, setIsRenamingDataset] = useState(false);
  const [renameDatasetError, setRenameDatasetError] = useState('');
  const [isDeletingDataset, setIsDeletingDataset] = useState(false);
  const [datasetActionError, setDatasetActionError] = useState('');
  const [datasetMenuOpen, setDatasetMenuOpen] = useState(false);
  const datasetMenuRef = useRef<HTMLDivElement | null>(null);
  const datasetMenuButtonRef = useRef<HTMLButtonElement | null>(null);
  const [defaultWatchSourcePath, setDefaultWatchSourcePath] = useScopedState(
    JSON.stringify([datasetName, workerID]),
    '',
  );
  const handleStudioUnsavedChange = useCallback((hasUnsavedChanges: boolean) => {
    hasStudioUnsavedChangesRef.current = hasUnsavedChanges;
    setHasStudioUnsavedChanges(hasUnsavedChanges);
  }, []);
  const confirmDiscardStudioChanges = useCallback(
    () =>
      !hasStudioUnsavedChanges ||
      window.confirm('You have unapplied or unsaved caption changes. Leave Caption Studio and discard them?'),
    [hasStudioUnsavedChanges],
  );
  const effectiveDatasetRoot = datasetRoot || settings?.DATASETS_FOLDER || '';
  const datasetPath = useMemo(
    () => (effectiveDatasetRoot ? pathJoin(effectiveDatasetRoot, datasetName) : datasetName),
    [datasetName, effectiveDatasetRoot],
  );
  const canUseDatasetCaptionJob = !isRemoteDataset;
  const canUseWatchFolders = !isRemoteDataset;
  const refreshGenerationRef = useRef(0);
  const refreshAbortRef = useRef<AbortController | null>(null);
  const pendingBackgroundRefreshRef = useRef(false);
  const refreshImageList = useCallback(
    (
      dbName: string,
      options: {
        background?: boolean;
      } = {},
    ) => {
      const executeRefresh = (
        targetDbName: string,
        refreshOptions: {
          background?: boolean;
        } = {},
      ) => {
        if (refreshOptions.background && refreshAbortRef.current) {
          pendingBackgroundRefreshRef.current = true;
          return;
        }
        pendingBackgroundRefreshRef.current = false;
        refreshAbortRef.current?.abort();
        const controller = new AbortController();
        refreshAbortRef.current = controller;
        const generation = ++refreshGenerationRef.current;

        const preserveDirtyStudio = hasStudioUnsavedChangesRef.current && !refreshOptions.background;
        if (!refreshOptions.background && !preserveDirtyStudio) setStatus('loading');
        apiClient
          .post(
            '/api/datasets/listImages',
            {
              datasetName: targetDbName,
              worker_id: workerID,
              compact: true,
            },
            { signal: controller.signal },
          )
          .then((res: { data: unknown }) => {
            if (controller.signal.aborted || generation !== refreshGenerationRef.current) return;
            const data = res.data;
            if (!data || typeof data !== 'object') {
              setImgList([]);
              setStatus('success');
              return;
            }
            const record = data as Record<string, unknown>;
            const root = typeof record.root === 'string' ? record.root : null;
            const images = Array.isArray(record.images) ? record.images : [];
            setImgList(
              images
                .map(image => normalizeDatasetImageListItem(image, root))
                .filter((image): image is DatasetImageListItem => image !== null),
            );
            setStatus('success');
          })
          .catch(error => {
            if (controller.signal.aborted || generation !== refreshGenerationRef.current) return;
            console.error('Error fetching images:', error);
            if (!refreshOptions.background && !preserveDirtyStudio) setStatus('error');
          })
          .finally(() => {
            if (refreshAbortRef.current === controller) {
              refreshAbortRef.current = null;
            }
            if (pendingBackgroundRefreshRef.current && !controller.signal.aborted) {
              pendingBackgroundRefreshRef.current = false;
              executeRefresh(targetDbName, { background: true });
            }
          });
      };
      executeRefresh(dbName, options);
    },
    [workerID],
  );
  useEffect(() => {
    return () => {
      refreshGenerationRef.current += 1;
      refreshAbortRef.current?.abort();
      refreshAbortRef.current = null;
    };
  }, []);
  useEffect(() => {
    if (!datasetMenuOpen) return;
    const onPointerDown = (event: PointerEvent) => {
      const target = event.target;
      if (!(target instanceof Node)) return;
      if (datasetMenuRef.current?.contains(target) || datasetMenuButtonRef.current?.contains(target)) return;
      setDatasetMenuOpen(false);
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setDatasetMenuOpen(false);
    };
    document.addEventListener('pointerdown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [datasetMenuOpen]);
  const datasetWatcherLive = useDatasetWatcherLiveRefresh({
    enabled: status === 'success' && canUseWatchFolders,
    datasetName,
    workerID,
    onRefresh: () => refreshImageList(datasetName, { background: true }),
  });
  const hasActiveDatasetWatchers = datasetWatcherLive.hasActiveWatchers;
  const autoCaptionProgress = useMemo(
    () => aggregateAutoCaptionProgress(datasetWatcherLive.watchers, datasetWatcherLive.statuses, datasetName),
    [datasetName, datasetWatcherLive.statuses, datasetWatcherLive.watchers],
  );
  useOpenImagesModalOnDrag(datasetName, () => refreshImageList(datasetName), {
    workerID,
  });
  const plainStudioItems = useMemo<DatasetStudioItem[]>(
    () =>
      imgList.map(img => ({
        kind: 'plain' as const,
        path: img.img_path,
        mediaUrl: img.media_url ?? null,
        addedAt: img.added_at ?? null,
        captionedAt: img.captioned_at ?? null,
        sizeBytes: typeof img.size_bytes === 'number' ? img.size_bytes : null,
        layerCount: img.layer_count,
      })),
    [imgList],
  );
  const handlePlainItemCaptioned = useCallback((targetPath: string, captionedAt: string | null) => {
    setImgList(previous =>
      previous.map(image => (image.img_path === targetPath ? { ...image, captioned_at: captionedAt } : image)),
    );
  }, []);
  const openJsonConversion = useCallback(() => {
    if (isRemoteDataset) return;
    openCaptionDatasetModal(datasetPath, () => refreshImageList(datasetName), {
      datasetName,
      preset: 'ideogram_json',
    });
  }, [datasetName, datasetPath, isRemoteDataset, refreshImageList]);
  useEffect(() => {
    if (datasetName) {
      refreshImageList(datasetName);
    }
  }, [datasetName, refreshImageList]);
  useEffect(() => {
    if (!datasetName || isRemoteDataset) return;
    let cancelled = false;
    apiClient
      .get('/api/datasets/list', {
        params: {
          worker_id: workerID,
        },
      })
      .then(res => {
        if (cancelled) return;
        const rawDatasets = Array.isArray(res.data)
          ? res.data
          : Array.isArray(res.data?.datasets)
            ? res.data.datasets
            : [];
        const dataset = rawDatasets.find((item: DatasetSummary) => item?.name === datasetName);
        setDefaultWatchSourcePath(typeof dataset?.importSourcePath === 'string' ? dataset.importSourcePath : '');
      })
      .catch(() => {
        if (!cancelled) setDefaultWatchSourcePath('');
      });
    return () => {
      cancelled = true;
    };
  }, [datasetName, isRemoteDataset, workerID, setDefaultWatchSourcePath]);
  const openRenameModal = () => {
    setRenameDatasetName(datasetName);
    setRenameDatasetError('');
    setIsRenameModalOpen(true);
  };
  const closeRenameModal = () => {
    if (isRenamingDataset) return;
    setIsRenameModalOpen(false);
    setRenameDatasetError('');
  };
  const handleRenameDataset = async (e: React.FormEvent) => {
    e.preventDefault();
    if (isRenamingDataset) return;
    if (!confirmDiscardStudioChanges()) return;
    try {
      setIsRenamingDataset(true);
      setRenameDatasetError('');
      const res = await apiClient.post('/api/datasets/rename', {
        name: datasetName,
        newName: renameDatasetName,
        worker_id: workerID,
      });
      const renamedName = res.data?.name || renameDatasetName.trim();
      setIsRenameModalOpen(false);
      {
        router.replace(
          isRemoteDataset
            ? `/datasets/${encodeURIComponent(renamedName)}?worker_id=${encodeURIComponent(workerID)}`
            : `/datasets/${encodeURIComponent(renamedName)}`,
        );
      }
    } catch (error: any) {
      setRenameDatasetError(error?.response?.data?.error || 'Failed to rename dataset.');
    } finally {
      setIsRenamingDataset(false);
    }
  };
  const handleDeleteDataset = () => {
    if (isDeletingDataset) return;
    openConfirm({
      title: 'Delete Dataset',
      message: `Are you sure you want to delete the dataset "${datasetName}"? This action cannot be undone.`,
      type: 'warning',
      confirmText: 'Delete',
      onConfirm: async () => {
        setIsDeletingDataset(true);
        setDatasetActionError('');
        try {
          await apiClient.post('/api/datasets/delete', {
            name: datasetName,
            worker_id: workerID,
          });
          router.replace(returnHref || '/datasets');
        } catch (error: any) {
          setDatasetActionError(error?.response?.data?.error || error?.message || 'Failed to delete dataset.');
        } finally {
          setIsDeletingDataset(false);
        }
      },
    });
  };
  const PageInfoContent = (() => {
    let icon = null;
    let text = '';
    let subtitle = '';
    let showIt = false;
    let bgColor = '';
    let textColor = '';
    let iconColor = '';
    if (status == 'loading') {
      icon = <Loader2 className="h-8 w-8 animate-spin" />;
      text = 'Loading Images';
      subtitle = 'Please wait while we fetch your dataset images...';
      showIt = true;
      bgColor = 'bg-gray-800/50';
      textColor = 'text-gray-100';
      iconColor = 'text-gray-400';
    }
    if (status == 'error') {
      icon = <Ban className="h-8 w-8" />;
      text = 'Error Loading Images';
      subtitle = 'There was a problem fetching the images. Please try refreshing the page.';
      showIt = true;
      bgColor = 'bg-red-600/20';
      textColor = 'text-red-100';
      iconColor = 'text-red-400';
    }
    if (status == 'success' && imgList.length === 0) {
      icon = <ImageOff className="h-8 w-8" />;
      text = 'No Images Found';
      subtitle = 'This dataset is empty. Click "Add Images" to get started.';
      showIt = true;
      bgColor = 'bg-gray-800/50';
      textColor = 'text-gray-100';
      iconColor = 'text-gray-400';
    }
    if (!showIt) return null;
    return (
      <div className={`mx-auto mt-10 max-w-xl border border-dashed border-gray-700 px-4 py-6 ${bgColor} ${textColor}`}>
        <div className="flex items-start gap-3">
          <div className={`${iconColor} mt-0.5`}>{icon}</div>
          <div>
            <h3 className="text-sm font-semibold">{text}</h3>
            <p className="mt-1 text-sm opacity-75">{subtitle}</p>
            {status === 'success' && imgList.length === 0 && (
              <div className="mt-4 flex flex-wrap gap-2">
                <Button
                  className="operator-button whitespace-nowrap border-brand-800 bg-brand-950/70 text-brand-100"
                  onClick={() =>
                    openImagesModal(datasetName, () => refreshImageList(datasetName), {
                      workerID,
                    })
                  }
                >
                  Add Images
                </Button>
                {canUseWatchFolders && (
                  <DatasetWatchFoldersButton
                    datasetName={datasetName}
                    workerID={workerID}
                    defaultSourcePath={defaultWatchSourcePath}
                    className="operator-button whitespace-nowrap border-brand-800 bg-brand-950/70 text-brand-100"
                    onRefresh={() => refreshImageList(datasetName, { background: true })}
                  />
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    );
  })();
  const handleDeleteImages = async (targetItems: DatasetStudioItem[]): Promise<DeleteImagesResult> => {
    const uniqueItems = Array.from(new Map(targetItems.map(item => [item.path, item] as const)).values());
    const plainPaths = uniqueItems.map(item => item.path);
    const removedKeys: string[] = [];
    let deleted = 0;
    let skipped = 0;
    let failed = 0;
    if (plainPaths.length > 0) {
      const response = await apiClient.post('/api/img/delete-bulk', { imgPaths: plainPaths });
      const data = response.data || {};
      const removedPaths = Array.isArray(data.removedPaths)
        ? data.removedPaths.filter((value: unknown): value is string => typeof value === 'string')
        : [];
      deleted += Number(data.deleted || 0);
      skipped += Number(data.skipped || 0);
      failed += Number(data.failed || 0);
      removedKeys.push(...removedPaths);
      if (removedPaths.length > 0) {
        refreshGenerationRef.current += 1;
        refreshAbortRef.current?.abort();
        refreshAbortRef.current = null;
        const removedPathSet = new Set(removedPaths);
        setImgList(previous => previous.filter(image => !removedPathSet.has(image.img_path)));
      }
    }
    return {
      requested: uniqueItems.length,
      deleted,
      skipped,
      failed,
      removedKeys,
    };
  };
  const captionToolbarAction = canUseDatasetCaptionJob ? (
    <AutoCaptionButton
      datasetPath={datasetPath}
      datasetName={datasetName}
      setIsAutoCaptioning={setIsAutoCaptioning}
      idleLabel="Generate captions"
      className="h-[34px] flex-shrink-0 !rounded-[4px] !bg-brand-500 !px-3 !py-0 !text-[12px] !font-semibold !text-[var(--brand-ink)] hover:!bg-brand-600"
    />
  ) : null;

  return (
    <>
      <TopBar>
        <div className="flex flex-shrink-0 items-center gap-3">
          <h1 className="whitespace-nowrap font-semibold text-gray-100" aria-label="Caption Studio">
            <span className="hidden sm:inline">Caption </span>Studio
          </h1>
        </div>

        <button
          type="button"
          onClick={() => {
            if (!confirmDiscardStudioChanges()) return;
            if (returnHref) {
              router.push(returnHref);
            } else {
              history.back();
            }
          }}
          className="inline-flex h-8 flex-shrink-0 items-center gap-2 rounded-[4px] border border-gray-800 bg-gray-950 px-2.5 text-[12px] text-gray-400 hover:border-gray-600 hover:text-gray-100 lg:ml-3"
          title="Back to AITK Studio"
          aria-label="Back to AITK Studio"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          <span className="hidden lg:inline">Back to AITK Studio</span>
        </button>

        <div className="ml-2 hidden min-w-0 flex-1 items-center gap-1.5 overflow-hidden text-[12px] md:flex">
          <span className="max-w-[180px] truncate text-gray-600">{'Global datasets'}</span>
          <ChevronRight className="h-3.5 w-3.5 flex-shrink-0 text-gray-800" />
          <span className="text-gray-500">Datasets</span>
          <ChevronRight className="h-3.5 w-3.5 flex-shrink-0 text-gray-800" />
          <span className="truncate font-medium text-gray-200">{datasetName}</span>

          {isRemoteDataset && (
            <span className="ml-1 flex-shrink-0 rounded-[3px] border border-brand-900/80 bg-brand-950/40 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-brand-300">
              Remote
            </span>
          )}
        </div>

        <div className="ml-auto flex flex-shrink-0 items-center gap-2 md:ml-0">
          <button
            type="button"
            className="operator-button h-8 px-3 text-xs"
            onClick={() => {
              if (!confirmDiscardStudioChanges()) return;
              const [pathname, query = ''] = getTrainingReturnPath().split('?');
              const params = new URLSearchParams(query);
              params.set('dataset', datasetRef || datasetPath);
              router.push(`${pathname}?${params.toString()}`);
            }}
          >
            Train
          </button>
          {isAutoCaptioning && (
            <span className="hidden items-center gap-1.5 text-[11px] text-brand-300 sm:inline-flex">
              <Loader2 className="h-3.5 w-3.5 animate-spin" /> Processing queue
            </span>
          )}
          {!isRemoteDataset && (
            <DatasetWatcherProgressBadge progress={autoCaptionProgress} className="hidden md:inline-flex" />
          )}
          {!isRemoteDataset && <DatasetActionBar datasetName={datasetName} />}
          <LayeredDocumentsButton
            datasetName={datasetName}
            workerID={workerID}
            onChanged={() => refreshImageList(datasetName)}
          />
          <button
            ref={datasetMenuButtonRef}
            type="button"
            onClick={() => setDatasetMenuOpen(open => !open)}
            className="flex h-8 w-8 items-center justify-center rounded-[4px] border border-gray-800 bg-gray-950 text-gray-400 hover:text-white"
            title="Dataset settings"
            aria-label="Dataset settings"
          >
            <MoreHorizontal className="h-4 w-4" />
          </button>
        </div>
      </TopBar>

      {datasetMenuOpen && (
        <div
          ref={datasetMenuRef}
          className="absolute right-4 top-[60px] z-50 w-56 rounded-[4px] border border-gray-800 bg-gray-950 p-1.5 shadow-2xl"
        >
          <button
            type="button"
            onClick={() => {
              setDatasetMenuOpen(false);
              openRenameModal();
            }}
            disabled={isDeletingDataset}
            className="flex h-9 w-full items-center gap-2 rounded-[3px] px-2 text-left text-xs text-gray-300 hover:bg-gray-900"
          >
            <Pencil className="h-3.5 w-3.5" /> Rename dataset
          </button>
          {canUseWatchFolders && (
            <DatasetWatchFoldersButton
              datasetName={datasetName}
              workerID={workerID}
              defaultSourcePath={defaultWatchSourcePath}
              label="Watch folders"
              className="flex h-9 w-full items-center justify-start gap-2 rounded-[3px] border-0 bg-transparent px-2 text-left text-xs text-gray-300 hover:bg-gray-900"
              onRefresh={() => refreshImageList(datasetName, { background: true })}
            />
          )}
          <div className="my-1 h-px bg-gray-800" />
          <button
            type="button"
            onClick={() => {
              setDatasetMenuOpen(false);
              void handleDeleteDataset();
            }}
            disabled={isDeletingDataset}
            className="flex h-9 w-full items-center gap-2 rounded-[3px] px-2 text-left text-xs text-rose-300 hover:bg-rose-950/40"
          >
            {isDeletingDataset ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Trash2 className="h-3.5 w-3.5" />}
            Delete dataset
          </button>
        </div>
      )}

      <MainContent className="!top-[var(--studio-page-toolbar-height)] !h-[calc(100%-var(--studio-page-toolbar-height))] overflow-hidden !px-0 !pt-0 pb-0 sm:!px-0">
        {datasetActionError && (
          <PageNotice tone="danger" title="Dataset action failed" className="mx-auto mt-4 max-w-xl">
            {datasetActionError}
          </PageNotice>
        )}

        {PageInfoContent}

        {status === 'success' && plainStudioItems.length > 0 && (
          <DatasetImageStudio
            datasetName={datasetName}
            workerID={workerID}
            datasetPath={!isRemoteDataset ? datasetPath : null}
            items={plainStudioItems}
            isAutoCaptioning={isAutoCaptioning}
            liveCaptionRefresh={hasActiveDatasetWatchers}
            captionAction={captionToolbarAction}
            onUnsavedChange={handleStudioUnsavedChange}
            onRefresh={() => refreshImageList(datasetName)}
            onAddImages={() =>
              openImagesModal(datasetName, () => refreshImageList(datasetName), {
                workerID,
              })
            }
            onConvertDatasetToJson={!isRemoteDataset ? openJsonConversion : undefined}
            onDeleteImages={handleDeleteImages}
            onPlainItemCaptioned={handlePlainItemCaptioned}
          />
        )}
      </MainContent>
      {!isRemoteDataset && <CaptionMonitor datasetPath={datasetPath} />}
      <Modal
        isOpen={isRenameModalOpen}
        onClose={closeRenameModal}
        title="Rename Dataset"
        size="md"
        closeOnOverlayClick={!isRenamingDataset}
      >
        <form onSubmit={handleRenameDataset} className="space-y-4 text-gray-200">
          <TextInput label="Dataset Name" value={renameDatasetName} onChange={setRenameDatasetName} />
          {renameDatasetError && <div className="text-sm text-red-400">{renameDatasetError}</div>}
          <div className="flex justify-end space-x-3">
            <button
              type="button"
              className="rounded-md bg-gray-700 px-4 py-2 text-gray-200 hover:bg-gray-600 disabled:opacity-50"
              onClick={closeRenameModal}
              disabled={isRenamingDataset}
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={isRenamingDataset}
              className="rounded-md bg-brand-500 px-4 py-2 text-[var(--brand-ink)] hover:bg-brand-500 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {isRenamingDataset ? 'Renaming...' : 'Rename'}
            </button>
          </div>
        </form>
      </Modal>
      <AddImagesModal />
    </>
  );
}
