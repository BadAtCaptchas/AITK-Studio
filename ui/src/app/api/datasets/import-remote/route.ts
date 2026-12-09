import fs from 'fs';
import fsp from 'fs/promises';
import path from 'path';
import { readJsonCommand } from '@/server/commandInput';
import { invalidateDatasetListingForPath } from '@/server/datasetListing';
import { DatasetScopeError, resolveDatasetScope } from '@/server/datasetScope';
import { extractZipSafely, getExtractedDatasetPath, readDatasetExportManifest } from '@/server/datasetTransfer';
import { assertPlainDatasetPath, withPlainDatasetCommand } from '@/server/plainDatasetCommand';
import { listDatasetSummaries } from '@/server/plainDatasets';
import { publishDatasetDirectory } from '@/server/publishDatasetDirectory';
import { writeBoundedResponseBodyToFile } from '@/server/remoteCaptionResults';
import { getRemoteWorker, remoteFetch } from '@/server/remoteClient';
import { safeNameSegment } from '@/server/trainingJobTransfer';
import type { DatasetSummary } from '@/types';
import { assertGlobalPayload } from '@/utils/obsoleteWorkspaceGuard';

async function publishExtractedDatasetAtomically(
  datasetsRoot: string,
  datasetSource: string,
  preferredName: string,
): Promise<string> {
  const baseName = safeNameSegment(preferredName, 'dataset');
  for (let suffix = 1; suffix < 10_000; suffix += 1) {
    const candidateName = suffix === 1 ? baseName : `${baseName}_${suffix}`;
    const targetPath = path.join(datasetsRoot, candidateName);
    if (fs.existsSync(targetPath)) continue;
    try {
      await publishDatasetDirectory(datasetSource, targetPath);
      invalidateDatasetListingForPath(targetPath);
      return targetPath;
    } catch (error: unknown) {
      const code = error && typeof error === 'object' && 'code' in error ? String(error.code) : '';
      if (code === 'EEXIST' || fs.existsSync(targetPath)) continue;
      throw error;
    }
  }
  throw new Error('Could not allocate an available dataset folder name');
}

async function postCommand(request: Request) {
  let workRoot: string | null = null;

  try {
    const body = assertGlobalPayload(await readJsonCommand(request));
    const { datasetsRoot } = await resolveDatasetScope();
    await fsp.mkdir(datasetsRoot, { recursive: true });

    const importID = `${Date.now()}-${Math.random().toString(36).slice(2)}`;
    workRoot = path.join(datasetsRoot, `.aitk-dataset-import-${importID}`);
    const uploadPath = path.join(workRoot, 'dataset.zip');
    const extractRoot = path.join(workRoot, 'extract');
    const workerID = typeof body?.worker_id === 'string' ? body.worker_id : '';
    const datasetName = typeof body?.datasetName === 'string' ? body.datasetName : '';
    if (!workerID || !datasetName) {
      return Response.json({ error: 'worker_id and datasetName are required' }, { status: 400 });
    }

    const worker = await getRemoteWorker(workerID);
    await fsp.mkdir(workRoot, { recursive: true });
    const remoteResponse = await remoteFetch(worker, '/api/datasets/export', {
      method: 'POST',
      body: JSON.stringify({ datasetName }),
      headers: { 'Content-Type': 'application/json' },
    });
    await writeBoundedResponseBodyToFile(remoteResponse, uploadPath);
    await extractZipSafely(uploadPath, extractRoot);

    const manifest = await readDatasetExportManifest(extractRoot);
    const datasetSource = getExtractedDatasetPath(extractRoot, manifest.dataset.archivePath);
    if (!fs.existsSync(datasetSource) || !fs.statSync(datasetSource).isDirectory()) {
      return Response.json({ error: 'Dataset payload missing from archive' }, { status: 400 });
    }
    await assertPlainDatasetPath(datasetSource, extractRoot);

    const targetPath = await publishExtractedDatasetAtomically(
      datasetsRoot,
      datasetSource,
      manifest.dataset.name || datasetName,
    );

    const importedName = path.basename(targetPath);
    const allDatasets = await listDatasetSummaries(datasetsRoot);
    const imported = allDatasets.find(dataset => dataset.name === importedName);
    const dataset: DatasetSummary = imported || {
      name: importedName,
      source: 'local',
      worker_id: 'local',
      worker_name: 'Local',
      ref: `aitk-dataset://local/${encodeURIComponent(importedName)}`,
      path: targetPath,
    };

    return Response.json({
      dataset,
      path: targetPath,
      renamed: importedName !== manifest.dataset.name,
    });
  } catch (error: unknown) {
    const status =
      error instanceof DatasetScopeError
        ? error.status
        : error && typeof error === 'object' && 'status' in error && typeof error.status === 'number'
          ? error.status
          : 500;
    return Response.json(
      { error: error instanceof Error ? error.message : 'Failed to import remote dataset' },
      { status },
    );
  } finally {
    if (workRoot) {
      await fsp.rm(workRoot, { recursive: true, force: true }).catch(() => undefined);
    }
  }
}

export const POST = withPlainDatasetCommand(postCommand);
