import fs from 'fs';
import path from 'path';
import { sanitizeCaptionText } from '../utils/captionQuality';

export const DATASET_CAPTION_SIDECAR_EXTENSIONS = ['.json', '.txt', '.caption', '.sdxl', '.md'];
export const DATASET_TEXT_CAPTION_EXTENSIONS = ['.json', '.txt', '.caption', '.sdxl', '.md'];
const PLAIN_TEXT_SIDECAR_EXTENSIONS = ['.txt', '.caption', '.sdxl', '.md'];

export function isTextCaptionFilePath(filePath: string) {
  const cleanPath = filePath.split(/[?#]/, 1)[0];
  const fileName = cleanPath.split(/[\\/]/).pop() || cleanPath;
  const dotIndex = fileName.lastIndexOf('.');
  const extension = dotIndex >= 0 ? fileName.slice(dotIndex).toLowerCase() : '';
  return DATASET_TEXT_CAPTION_EXTENSIONS.includes(extension);
}

export function isStructuredJsonCaptionContent(caption: string): boolean {
  const trimmed = caption.trim();
  if (!trimmed.startsWith('{') || !trimmed.endsWith('}')) return false;
  try {
    const parsed: unknown = JSON.parse(trimmed);
    return parsed !== null && typeof parsed === 'object' && !Array.isArray(parsed);
  } catch {
    return false;
  }
}

export function captionStemForMediaPath(mediaPath: string) {
  return mediaPath.replace(/\.[^/.\\]+$/, '');
}

export function captionSidecarPath(mediaPath: string, extension: string) {
  const normalizedExtension = extension.startsWith('.') ? extension : `.${extension}`;
  return `${captionStemForMediaPath(mediaPath)}${normalizedExtension.toLowerCase()}`;
}

export function findExistingCaptionSidecar(mediaPath: string) {
  for (const extension of DATASET_CAPTION_SIDECAR_EXTENSIONS) {
    const candidate = captionSidecarPath(mediaPath, extension);
    if (fs.existsSync(candidate)) return candidate;
  }
  return null;
}

async function isFileIfExists(filePath: string) {
  try {
    return (await fs.promises.stat(filePath)).isFile();
  } catch {
    return false;
  }
}

export async function findExistingCaptionSidecarAsync(mediaPath: string) {
  for (const extension of DATASET_CAPTION_SIDECAR_EXTENSIONS) {
    const candidate = captionSidecarPath(mediaPath, extension);
    if (await isFileIfExists(candidate)) return candidate;
  }
  return null;
}

export function readCaptionSidecar(mediaPath: string) {
  if (isTextCaptionFilePath(mediaPath) && fs.existsSync(mediaPath) && fs.statSync(mediaPath).isFile()) {
    return sanitizeCaptionText(fs.readFileSync(mediaPath, 'utf-8'));
  }

  const captionPath = findExistingCaptionSidecar(mediaPath);
  if (!captionPath) return '';
  return sanitizeCaptionText(fs.readFileSync(captionPath, 'utf-8'));
}

export async function readCaptionSidecarAsync(mediaPath: string) {
  if (isTextCaptionFilePath(mediaPath) && (await isFileIfExists(mediaPath))) {
    return sanitizeCaptionText(await fs.promises.readFile(mediaPath, 'utf-8'));
  }

  const captionPath = await findExistingCaptionSidecarAsync(mediaPath);
  if (!captionPath) return '';
  return sanitizeCaptionText(await fs.promises.readFile(captionPath, 'utf-8'));
}

export function resolveCaptionWritePath(mediaPath: string, caption: string) {
  if (isTextCaptionFilePath(mediaPath)) return mediaPath;

  if (isStructuredJsonCaptionContent(caption)) {
    return captionSidecarPath(mediaPath, '.json');
  }

  for (const extension of PLAIN_TEXT_SIDECAR_EXTENSIONS) {
    const candidate = captionSidecarPath(mediaPath, extension);
    if (fs.existsSync(candidate)) return candidate;
  }

  return captionSidecarPath(mediaPath, '.txt');
}

export async function resolveCaptionWritePathAsync(mediaPath: string, caption: string) {
  if (isTextCaptionFilePath(mediaPath)) return mediaPath;

  if (isStructuredJsonCaptionContent(caption)) {
    return captionSidecarPath(mediaPath, '.json');
  }

  for (const extension of PLAIN_TEXT_SIDECAR_EXTENSIONS) {
    const candidate = captionSidecarPath(mediaPath, extension);
    if (await isFileIfExists(candidate)) return candidate;
  }

  return captionSidecarPath(mediaPath, '.txt');
}

export function supersededCaptionSidecarPaths(mediaPath: string, writtenCaptionPath: string): string[] {
  if (isTextCaptionFilePath(mediaPath)) return [];
  const writtenExt = path.extname(writtenCaptionPath).toLowerCase();
  return DATASET_CAPTION_SIDECAR_EXTENSIONS.filter(ext => ext !== writtenExt).map(ext =>
    captionSidecarPath(mediaPath, ext),
  );
}

export function deleteCaptionSidecars(mediaPath: string) {
  for (const extension of DATASET_CAPTION_SIDECAR_EXTENSIONS) {
    const candidate = captionSidecarPath(mediaPath, extension);
    if (fs.existsSync(candidate)) {
      fs.unlinkSync(candidate);
    }
  }
}

export async function deleteCaptionSidecarsAsync(mediaPath: string) {
  await Promise.all(
    DATASET_CAPTION_SIDECAR_EXTENSIONS.map(async extension => {
      const candidate = captionSidecarPath(mediaPath, extension);
      await fs.promises.rm(candidate, { force: true });
    }),
  );
}
