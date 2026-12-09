import fs from 'fs';
import fsp from 'fs/promises';
import path from 'path';
import { Readable } from 'stream';
import { readJsonCommand, withCommandBoundary } from '@/server/commandInput';
import { DatasetScopeError, resolveDatasetScope } from '@/server/datasetScope';
import { createDatasetExportArchive, datasetExportFileName } from '@/server/datasetTransfer';
import {
  ENCRYPTED_DATASETS_REMOVED_CODE,
  ENCRYPTED_DATASETS_REMOVED_MESSAGE,
  isObsoleteEncryptedDatasetFolder,
  resolveDatasetFolder,
} from '@/server/plainDatasets';
import { assertGlobalPayload } from '@/utils/obsoleteWorkspaceGuard';

async function postCommand(request: Request) {
  let zipPath: string | null = null;
  let streamHandedOff = false;

  try {
    const { datasetName } = assertGlobalPayload(await readJsonCommand(request));
    if (typeof datasetName !== 'string' || !datasetName.trim()) {
      return Response.json({ error: 'Dataset name is required' }, { status: 400 });
    }

    const { datasetsRoot } = await resolveDatasetScope();
    let datasetFolder: string;
    try {
      datasetFolder = resolveDatasetFolder(datasetsRoot, datasetName);
    } catch {
      return Response.json({ error: 'Invalid dataset name' }, { status: 400 });
    }
    if (!fs.existsSync(datasetFolder) || !fs.statSync(datasetFolder).isDirectory()) {
      return Response.json({ error: 'Dataset not found' }, { status: 404 });
    }
    if (isObsoleteEncryptedDatasetFolder(datasetFolder)) {
      return Response.json(
        { error: ENCRYPTED_DATASETS_REMOVED_MESSAGE, code: ENCRYPTED_DATASETS_REMOVED_CODE },
        { status: 410 },
      );
    }

    const exportRoot = path.join(datasetsRoot, '.aitk-dataset-exports');
    zipPath = path.join(exportRoot, datasetExportFileName(datasetName));
    await createDatasetExportArchive(datasetName, datasetFolder, zipPath);

    const stat = await fsp.stat(zipPath);
    const createdZipPath = zipPath;
    const nodeStream = fs.createReadStream(createdZipPath);
    const cleanupZip = () => {
      void fsp.rm(createdZipPath, { force: true }).catch(() => undefined);
    };
    nodeStream.once('close', cleanupZip);
    nodeStream.once('error', cleanupZip);
    streamHandedOff = true;

    return new Response(Readable.toWeb(nodeStream) as unknown as ReadableStream, {
      headers: {
        'Content-Type': 'application/zip',
        'Content-Length': String(stat.size),
        'Content-Disposition': `attachment; filename="${path.basename(createdZipPath).replace(/"/g, '_')}"`,
        'Cache-Control': 'no-store',
      },
    });
  } catch (error: unknown) {
    if (zipPath && !streamHandedOff) {
      await fsp.rm(zipPath, { force: true }).catch(() => undefined);
    }
    const status =
      error instanceof DatasetScopeError
        ? error.status
        : error && typeof error === 'object' && 'status' in error && typeof error.status === 'number'
          ? error.status
          : 500;
    return Response.json(
      { error: error instanceof Error ? error.message : 'Failed to export dataset' },
      { status },
    );
  }
}

export const POST = withCommandBoundary(postCommand);
