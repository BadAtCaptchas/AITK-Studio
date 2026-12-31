import path from 'path';
import fs from 'fs/promises';
import { db } from '@/server/db';
import { getSafeJobFolder } from '@/server/jobFolder';
import { getFolderSizesForResponse } from '@/server/folderSizes';
import { isLegacyScopedRecord } from '@/utils/obsoleteWorkspaceGuard';
import { isRequestAuthenticated } from '@/utils/authSession';

export async function GET(request: Request) {
  if (!(await isRequestAuthenticated(request, process.env.AI_TOOLKIT_AUTH))) {
    return Response.json({ error: 'Unauthorized' }, { status: 401 });
  }
  const ids = [...new Set(new URL(request.url).searchParams.getAll('id'))];
  if (!ids.length || ids.length > 50 || ids.some(id => !id || id.length > 180 || /[\x00-\x1f\x7f]/.test(id))) {
    return Response.json({ error: 'Provide 1–50 job IDs' }, { status: 400 });
  }
  try {
    const rows = await db.jobs.list({ ids, worker_id: 'local' });
    const sizes: Record<string, number | null> = Object.create(null);
    const folders = [];
    for (const job of rows) {
      if (isLegacyScopedRecord(job)) continue;
      try {
        const folder = await getSafeJobFolder(job);
        const canonicalRoot = await fs.realpath(path.dirname(folder));
        const canonicalFolder = path.join(canonicalRoot, path.basename(folder));
        folders.push({ id: job.id, folder: canonicalFolder, active: ['running', 'stopping'].includes(job.status) });
      } catch {
        sizes[job.id] = null;
      }
    }
    const known = await getFolderSizesForResponse(folders);
    for (const { id, folder } of folders) {
      const size = known.get(folder);
      if (size !== undefined) sizes[id] = size;
    }
    return Response.json({ sizes }, { headers: { 'Cache-Control': 'no-store' } });
  } catch {
    return Response.json({ error: 'Could not load job sizes' }, { status: 500 });
  }
}
