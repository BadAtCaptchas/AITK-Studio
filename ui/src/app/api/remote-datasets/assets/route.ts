import path from 'path';
import {
  PRIVATE_MEDIA_CACHE_CONTROL,
  SAFE_ATTACHMENT_FILE_MIME_TYPES,
  SAFE_INLINE_MEDIA_MIME_TYPES,
} from '@/server/fileServing';
import { getRemoteWorker, remoteProxyFetch } from '@/server/remoteClient';
import { isRemoteDatasetAssetRequestAuthorized } from '@/server/remoteDatasetAssetAccess';
import type { RemoteDatasetAssetType } from '@/utils/remoteDatasetRefs';

function remoteAssetPath(type: RemoteDatasetAssetType, remotePath: string) {
  const encoded = encodeURIComponent(remotePath);
  if (type === 'file') return `/api/files/${encoded}`;
  if (type === 'audio-art') return `/api/audio/art/${encoded}`;
  return `/api/img/${encoded}`;
}

function cleanDispositionFilename(remotePath: string) {
  return path.basename(remotePath).replace(/[\r\n"]/g, '_') || 'download';
}

function copySafeProxyHeaders(source: Response, type: RemoteDatasetAssetType, remotePath: string, mimeType: string) {
  const headers = new Headers();
  for (const name of ['content-length', 'content-range', 'accept-ranges', 'etag', 'last-modified']) {
    const value = source.headers.get(name);
    if (value) headers.set(name, value);
  }
  headers.set('Content-Type', mimeType);
  headers.set('Cache-Control', PRIVATE_MEDIA_CACHE_CONTROL);
  headers.set('X-Content-Type-Options', 'nosniff');
  headers.set('Content-Security-Policy', "default-src 'none'; sandbox");
  if (type === 'file') {
    headers.set('Content-Disposition', `attachment; filename="${encodeURIComponent(cleanDispositionFilename(remotePath))}"`);
  }
  return headers;
}

export async function GET(request: Request) {
  const url = new URL(request.url);
  const workerID = url.searchParams.get('worker_id') || '';
  const remotePath = url.searchParams.get('path') || '';
  const type = (url.searchParams.get('type') || 'img') as RemoteDatasetAssetType;

  if (!workerID || !remotePath) {
    return new Response('Missing remote dataset asset parameters', { status: 400 });
  }
  if (type !== 'img' && type !== 'file' && type !== 'audio-art') {
    return new Response('Invalid remote dataset asset type', { status: 400 });
  }
  if (
    !(await isRemoteDatasetAssetRequestAuthorized(
      request.headers,
      workerID,
      remotePath,
      url.searchParams.get('expires'),
      url.searchParams.get('sig'),
      type,
      request.method,
    ))
  ) {
    return new Response('Unauthorized', { status: 401 });
  }

  try {
    const worker = await getRemoteWorker(workerID);
    const remoteResponse = await remoteProxyFetch(
      worker,
      remoteAssetPath(type, remotePath),
      request.headers,
      request.method === 'HEAD' ? 'HEAD' : 'GET',
      request.signal,
    );

    if (remoteResponse.status === 304) {
      const headers = new Headers();
      for (const name of ['etag', 'last-modified']) {
        const value = remoteResponse.headers.get(name);
        if (value) headers.set(name, value);
      }
      headers.set('Cache-Control', PRIVATE_MEDIA_CACHE_CONTROL);
      headers.set('X-Content-Type-Options', 'nosniff');
      headers.set('Content-Security-Policy', "default-src 'none'; sandbox");
      return new Response(null, { status: 304, headers });
    }

    if (!remoteResponse.ok) {
      void remoteResponse.body?.cancel().catch(() => undefined);
      return new Response('Remote dataset asset unavailable', {
        status: remoteResponse.status,
        headers: {
          'Content-Type': 'text/plain; charset=utf-8',
          'Cache-Control': 'no-store',
          'X-Content-Type-Options': 'nosniff',
          'Content-Security-Policy': "default-src 'none'; sandbox",
        },
      });
    }

    const upstreamMime = (remoteResponse.headers.get('content-type') || '').split(';', 1)[0].trim().toLowerCase();
    const allowedMimes = type === 'file' ? SAFE_ATTACHMENT_FILE_MIME_TYPES : SAFE_INLINE_MEDIA_MIME_TYPES;
    if (!upstreamMime || !allowedMimes.has(upstreamMime)) {
      void remoteResponse.body?.cancel().catch(() => undefined);
      return new Response('Unsupported media type', {
        status: 415,
        headers: {
          'Content-Type': 'text/plain; charset=utf-8',
          'X-Content-Type-Options': 'nosniff',
          'Content-Security-Policy': "default-src 'none'; sandbox",
        },
      });
    }

    return new Response(request.method === 'HEAD' ? null : remoteResponse.body, {
      status: remoteResponse.status,
      headers: copySafeProxyHeaders(remoteResponse, type, remotePath, upstreamMime),
    });
  } catch (error) {
    console.error('Remote dataset asset proxy failed:', error);
    return new Response('Remote dataset asset unavailable', { status: 502 });
  }
}

export const HEAD = GET;
