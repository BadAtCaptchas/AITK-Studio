import fs from 'fs/promises';
import path from 'path';
import sharp from 'sharp';
import { resolveDatasetScope } from './datasetScope';
import {
  ENCRYPTED_DATASETS_REMOVED_CODE,
  ENCRYPTED_DATASETS_REMOVED_MESSAGE,
  findObsoleteEncryptedDatasetRoot,
} from './plainDatasets';
import { isPathInside, realpathForPath } from './remoteCaptionSecurity';
import { getRemoteWorker, remoteFetch } from './remoteClient';
import { parseRemoteDatasetAssetRef } from '../utils/remoteDatasetRefs';

const IMAGE_MIME_BY_EXT: Record<string, string> = {
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
  '.webp': 'image/webp',
  '.jxl': 'image/jxl',
  '.gif': 'image/gif',
  '.bmp': 'image/bmp',
  '.tiff': 'image/tiff',
  '.tif': 'image/tiff',
};

const ALLOWED_UPLOAD_MIMES = new Set(Object.values(IMAGE_MIME_BY_EXT));
const DIRECT_VISION_MIMES = new Set(['image/jpeg', 'image/png', 'image/webp']);
const DEFAULT_MAX_VISION_DIMENSION = 1536;
const MAX_DIRECT_VISION_BYTES = 4 * 1024 * 1024;

export type PreparedVisionImageData = {
  dataUrl: string;
  mimeType: string;
  bytes: Buffer;
  width: number | null;
  height: number | null;
  transcoded: boolean;
};

export type CroppedVisionRegionData = {
  dataUrl: string;
  cropBoxPx: [number, number, number, number];
  width: number;
  height: number;
};

function dataUrlFromBytes(bytes: Buffer, mimeType: string) {
  return `data:${mimeType};base64,${bytes.toString('base64')}`;
}

function bytesFromDataUrlOrBuffer(source: Buffer | string): Buffer {
  if (Buffer.isBuffer(source)) return source;
  const match = source.match(/^data:[^;]+;base64,(.*)$/i);
  return Buffer.from((match ? match[1] : source).trim(), 'base64');
}

function imageMimeForPath(filepath: string) {
  return IMAGE_MIME_BY_EXT[path.extname(filepath).toLowerCase()] || null;
}

export function boolFromValue(value: unknown) {
  return value === true || value === 'true' || value === '1';
}

export function positiveNumberFromValue(value: unknown) {
  const number = Number(value);
  return Number.isFinite(number) && number > 0 ? number : null;
}

export function nonNegativeIntegerFromValue(value: unknown) {
  const number = Number(value);
  return Number.isInteger(number) && number >= 0 ? number : null;
}

async function readRawDatasetImageBytes(imgPath: unknown, featureName: string): Promise<{ bytes: Buffer; mimeType: string }> {
  if (typeof imgPath !== 'string' || !imgPath.trim()) {
    throw new Error('imgPath is required.');
  }

  const remoteAsset = parseRemoteDatasetAssetRef(imgPath);
  if (remoteAsset) {
    if (remoteAsset.type !== 'img') {
      throw new Error(`${featureName} works on image assets only.`);
    }
    const worker = await getRemoteWorker(remoteAsset.workerID);
    const remoteResponse = await remoteFetch(worker, `/api/img/${encodeURIComponent(remoteAsset.path)}`);
    const responseMime = remoteResponse.headers.get('content-type')?.split(';', 1)[0]?.trim().toLowerCase() || '';
    const mimeType = ALLOWED_UPLOAD_MIMES.has(responseMime) ? responseMime : imageMimeForPath(remoteAsset.path);
    if (!mimeType) {
      throw new Error(`${featureName} supports JPG, PNG, WebP, JPEG XL, GIF, TIFF, and BMP images.`);
    }
    return {
      bytes: Buffer.from(await remoteResponse.arrayBuffer()),
      mimeType,
    };
  }

  const { datasetsRoot } = await resolveDatasetScope();
  const resolvedImagePath = path.resolve(imgPath);
  const [realDatasetsRoot, realImagePath] = await Promise.all([
    realpathForPath(datasetsRoot),
    realpathForPath(resolvedImagePath),
  ]);

  if (!isPathInside(realDatasetsRoot, realImagePath)) {
    throw new Error('Image path must be inside the datasets folder.');
  }
  if (findObsoleteEncryptedDatasetRoot(realImagePath, realDatasetsRoot)) {
    throw Object.assign(new Error(`${ENCRYPTED_DATASETS_REMOVED_CODE}: ${ENCRYPTED_DATASETS_REMOVED_MESSAGE}`), {
      status: 410,
    });
  }

  const stat = await fs.stat(realImagePath).catch(() => null);
  if (!stat?.isFile()) {
    throw new Error('Image file was not found.');
  }

  const mimeType = imageMimeForPath(realImagePath);
  if (!mimeType) {
    throw new Error(`${featureName} supports JPG, PNG, WebP, JPEG XL, GIF, TIFF, and BMP images.`);
  }

  return {
    bytes: await fs.readFile(realImagePath),
    mimeType,
  };
}

export async function normalizeVisionImageBuffer(
  rawBytes: Buffer,
  mimeType: string,
  options: { maxDimension?: number; fallbackWidth?: number | null; fallbackHeight?: number | null } = {},
): Promise<PreparedVisionImageData> {
  const maxDimension =
    typeof options.maxDimension === 'number' && options.maxDimension >= 256
      ? Math.round(options.maxDimension)
      : DEFAULT_MAX_VISION_DIMENSION;

  try {
    const metadata = await sharp(rawBytes, { animated: false, failOn: 'none' }).metadata();
    const rawW = metadata.width ?? 0;
    const rawH = metadata.height ?? 0;
    if (rawW > 0 && rawH > 0) {
      const orientation = metadata.orientation ?? 1;
      const swapped = orientation >= 5 && orientation <= 8;
      const orientedW = swapped ? rawH : rawW;
      const orientedH = swapped ? rawW : rawH;
      const needsTranscode =
        !DIRECT_VISION_MIMES.has(mimeType) ||
        orientation > 1 ||
        orientedW > maxDimension ||
        orientedH > maxDimension ||
        rawBytes.byteLength > MAX_DIRECT_VISION_BYTES;

      if (!needsTranscode) {
        return {
          dataUrl: dataUrlFromBytes(rawBytes, mimeType),
          mimeType,
          bytes: rawBytes,
          width: orientedW,
          height: orientedH,
          transcoded: false,
        };
      }

      let pipeline = sharp(rawBytes, { animated: false, failOn: 'none' }).rotate();
      if (orientedW > maxDimension || orientedH > maxDimension) {
        pipeline = pipeline.resize({
          width: maxDimension,
          height: maxDimension,
          fit: 'inside',
          withoutEnlargement: true,
        });
      }
      const targetMime = metadata.hasAlpha ? 'image/webp' : 'image/jpeg';
      const encoded =
        targetMime === 'image/webp'
          ? await pipeline.webp({ quality: 90 }).toBuffer({ resolveWithObject: true })
          : await pipeline.jpeg({ quality: 92, mozjpeg: true }).toBuffer({ resolveWithObject: true });
      return {
        dataUrl: dataUrlFromBytes(encoded.data, targetMime),
        mimeType: targetMime,
        bytes: encoded.data,
        width: encoded.info.width,
        height: encoded.info.height,
        transcoded: true,
      };
    }
  } catch {
    if (!DIRECT_VISION_MIMES.has(mimeType)) {
      throw new Error(`Unable to transcode ${mimeType} image for vision model input.`);
    }
  }

  return {
    dataUrl: dataUrlFromBytes(rawBytes, mimeType),
    mimeType,
    bytes: rawBytes,
    width: options.fallbackWidth ?? null,
    height: options.fallbackHeight ?? null,
    transcoded: false,
  };
}

export async function prepareVisionImageData(
  imgPath: unknown,
  featureName: string,
  options: { maxDimension?: number; fallbackWidth?: number | null; fallbackHeight?: number | null } = {},
): Promise<PreparedVisionImageData> {
  const { bytes, mimeType } = await readRawDatasetImageBytes(imgPath, featureName);
  return normalizeVisionImageBuffer(bytes, mimeType, options);
}

export async function cropVisionRegionDataUrl(
  imageSource: Buffer | string,
  normalizedBbox: readonly [number, number, number, number],
  paddingRatio = 0.12,
): Promise<CroppedVisionRegionData | null> {
  try {
    const bytes = bytesFromDataUrlOrBuffer(imageSource);
    const rotated = await sharp(bytes, { animated: false, failOn: 'none' }).rotate().toBuffer({ resolveWithObject: true });
    const imgW = rotated.info.width;
    const imgH = rotated.info.height;
    if (!imgW || !imgH) return null;

    const [y1Norm, x1Norm, y2Norm, x2Norm] = normalizedBbox;
    const minY = Math.min(y1Norm, y2Norm) / 1000;
    const maxY = Math.max(y1Norm, y2Norm) / 1000;
    const minX = Math.min(x1Norm, x2Norm) / 1000;
    const maxX = Math.max(x1Norm, x2Norm) / 1000;

    const spanW = Math.max(0.01, maxX - minX);
    const spanH = Math.max(0.01, maxY - minY);
    const padX = spanW * Math.max(0, paddingRatio);
    const padY = spanH * Math.max(0, paddingRatio);

    const left = Math.max(0, Math.min(imgW - 2, Math.floor((minX - padX) * imgW)));
    const top = Math.max(0, Math.min(imgH - 2, Math.floor((minY - padY) * imgH)));
    const right = Math.max(left + 2, Math.min(imgW, Math.ceil((maxX + padX) * imgW)));
    const bottom = Math.max(top + 2, Math.min(imgH, Math.ceil((maxY + padY) * imgH)));
    const extractW = right - left;
    const extractH = bottom - top;
    if (extractW < 2 || extractH < 2) return null;

    let cropPipeline = sharp(rotated.data).extract({
      left,
      top,
      width: extractW,
      height: extractH,
    });
    if (Math.max(extractW, extractH) < 320) {
      cropPipeline = cropPipeline.resize({
        width: 512,
        height: 512,
        fit: 'inside',
      });
    }
    const encoded = await cropPipeline.jpeg({ quality: 93, mozjpeg: true }).toBuffer({ resolveWithObject: true });
    return {
      dataUrl: dataUrlFromBytes(encoded.data, 'image/jpeg'),
      cropBoxPx: [top, left, bottom, right],
      width: encoded.info.width,
      height: encoded.info.height,
    };
  } catch {
    return null;
  }
}

export async function plainOpenRouterImageDataUrl(imgPath: unknown, featureName: string) {
  const prepared = await prepareVisionImageData(imgPath, featureName);
  return prepared.dataUrl;
}
