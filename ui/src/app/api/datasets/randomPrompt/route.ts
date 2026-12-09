import fs from 'fs';
import path from 'path';
import { isRecord, readJsonCommand } from '@/server/commandInput';
import { DATASET_MEDIA_EXTENSIONS } from '@/server/datasetImages';
import { DatasetScopeError, resolveDatasetScope } from '@/server/datasetScope';
import { withPlainDatasetCommand } from '@/server/plainDatasetCommand';
import {
  ENCRYPTED_DATASETS_REMOVED_CODE,
  ENCRYPTED_DATASETS_REMOVED_MESSAGE,
  isObsoleteEncryptedDatasetFolder,
} from '@/server/plainDatasets';
import {
  considerRandomPromptCandidate as considerCandidate,
  getRandomPromptCaptionExtCandidates,
  normalizeRandomPromptCaptionExt,
  parseRandomPromptCaptionText,
  type DatasetPromptRequest,
  type RandomPromptCandidate,
  type RandomPromptState,
} from '@/server/randomPromptCaptions';
import { scanRemoteRandomPromptDataset } from '@/server/remoteRandomPrompt';
import { assertGlobalPayload } from '@/utils/obsoleteWorkspaceGuard';

const mediaExtensionSet = new Set<string>(DATASET_MEDIA_EXTENSIONS);

function isPathInside(parent: string, child: string) {
  const relative = path.relative(path.resolve(parent), path.resolve(child));
  return relative === '' || (!!relative && !relative.startsWith('..') && !path.isAbsolute(relative));
}

function resolveDatasetPath(folderPath: unknown, datasetsRoot: string) {
  if (typeof folderPath !== 'string' || !folderPath.trim()) return null;
  const resolved = path.isAbsolute(folderPath) ? path.resolve(folderPath) : path.resolve(datasetsRoot, folderPath);
  return isPathInside(datasetsRoot, resolved) ? resolved : null;
}

function captionPathForMedia(mediaPath: string, captionExt: string) {
  const parsed = path.parse(mediaPath);
  return path.join(parsed.dir, `${parsed.name}${captionExt}`);
}

function findCaptionForMedia(mediaPath: string, captionExt: string) {
  for (const candidateExt of getRandomPromptCaptionExtCandidates(captionExt)) {
    const candidatePath = captionPathForMedia(mediaPath, candidateExt);
    if (fs.existsSync(candidatePath)) {
      return { path: candidatePath, ext: candidateExt };
    }
  }
  return null;
}

function scanDatasetFolder(
  dir: string,
  datasetPath: string,
  captionExt: string,
  defaultCaption: string,
  state: RandomPromptState,
) {
  const entries = fs.readdirSync(dir, { withFileTypes: true });

  for (const entry of entries) {
    const name = entry.name;
    if (name.startsWith('.')) continue;

    const itemPath = path.join(dir, name);
    if (entry.isDirectory()) {
      if (name === '_controls') continue;
      scanDatasetFolder(itemPath, datasetPath, captionExt, defaultCaption, state);
      continue;
    }

    if (!entry.isFile()) continue;
    if (!mediaExtensionSet.has(path.extname(name).toLowerCase())) continue;

    state.scannedMediaCount += 1;
    const caption = findCaptionForMedia(itemPath, captionExt);
    let prompt = '';
    let source: RandomPromptCandidate['source'] = 'caption';
    let selectedCaptionPath: string | undefined = caption?.path;

    if (caption) {
      prompt = parseRandomPromptCaptionText(fs.readFileSync(caption.path, 'utf-8'), caption.ext);
    }

    if (!prompt && defaultCaption) {
      prompt = defaultCaption;
      source = 'default_caption';
      selectedCaptionPath = undefined;
    }

    if (!prompt) continue;

    considerCandidate(state, {
      prompt,
      datasetPath,
      mediaPath: itemPath,
      captionPath: selectedCaptionPath,
      source,
    });
  }
}

async function postCommand(request: Request) {
  try {
    const body = assertGlobalPayload(await readJsonCommand(request));
    if (Array.isArray(body?.encryptedDatasetKeys) && body.encryptedDatasetKeys.length > 0) {
      return Response.json(
        { error: ENCRYPTED_DATASETS_REMOVED_MESSAGE, code: ENCRYPTED_DATASETS_REMOVED_CODE },
        { status: 410 },
      );
    }

    const datasets: DatasetPromptRequest[] = [];
    for (const dataset of Array.isArray(body.datasets) ? body.datasets : []) {
      if (!isRecord(dataset) || typeof dataset.folderPath !== 'string') {
        return Response.json({ error: 'Invalid dataset selection.' }, { status: 400 });
      }
      datasets.push({
        folderPath: dataset.folderPath,
        captionExt: typeof dataset.captionExt === 'string' ? dataset.captionExt : undefined,
        defaultCaption: typeof dataset.defaultCaption === 'string' ? dataset.defaultCaption : undefined,
      });
    }

    if (datasets.length === 0) {
      return Response.json({ error: 'No datasets were provided.' }, { status: 400 });
    }

    const { datasetsRoot: rawDatasetsRoot } = await resolveDatasetScope();
    const datasetsRoot = path.resolve(rawDatasetsRoot);
    const state: RandomPromptState = {
      selected: null,
      candidateCount: 0,
      scannedMediaCount: 0,
      skippedDatasets: [],
    };

    for (const dataset of datasets) {
      if (await scanRemoteRandomPromptDataset(dataset, state)) continue;
      const datasetPath = resolveDatasetPath(dataset.folderPath, datasetsRoot);
      if (!datasetPath || !fs.existsSync(datasetPath) || !fs.statSync(datasetPath).isDirectory()) {
        state.skippedDatasets.push(String(dataset.folderPath || ''));
        continue;
      }

      if (isObsoleteEncryptedDatasetFolder(datasetPath)) {
        state.skippedDatasets.push(`${datasetPath} (obsolete encrypted dataset)`);
        continue;
      }

      scanDatasetFolder(
        datasetPath,
        datasetPath,
        normalizeRandomPromptCaptionExt(dataset.captionExt),
        typeof dataset.defaultCaption === 'string' ? dataset.defaultCaption.trim() : '',
        state,
      );
    }

    if (!state.selected) {
      return Response.json(
        {
          error: 'No captions were found in the configured datasets.',
          scannedMediaCount: state.scannedMediaCount,
          skippedDatasets: state.skippedDatasets,
        },
        { status: 404 },
      );
    }

    return Response.json({
      prompt: state.selected.prompt,
      source: state.selected.source,
      datasetPath: state.selected.datasetPath,
      mediaPath: state.selected.mediaPath,
      captionPath: state.selected.captionPath,
      candidateCount: state.candidateCount,
      scannedMediaCount: state.scannedMediaCount,
      skippedDatasets: state.skippedDatasets,
    });
  } catch (error) {
    console.error('Error importing random dataset prompt:', error);
    if (error instanceof DatasetScopeError) {
      return Response.json({ error: error.message }, { status: error.status });
    }
    return Response.json({ error: 'Failed to import a random dataset prompt.' }, { status: 500 });
  }
}

export const POST = withPlainDatasetCommand(postCommand);
