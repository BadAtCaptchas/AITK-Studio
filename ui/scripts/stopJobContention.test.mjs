import assert from 'node:assert/strict';
import { execFile, spawn } from 'node:child_process';
import { once } from 'node:events';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { promisify } from 'node:util';
import ts from 'typescript';

const run = promisify(execFile);

// Exercise the actual stop handler with the real database adapter. Only the
// process signal and remote network I/O are replaced by fixture boundaries.
async function loadStopRoute(dependencies) {
  const source = await fs.readFile(new URL('../src/app/api/jobs/[jobID]/stop/route.ts', import.meta.url), 'utf8');
  const code = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, esModuleInterop: true },
  }).outputText;
  const module = { exports: {} };
  new Function('require', 'module', 'exports', code)(name => {
    assert.ok(Object.hasOwn(dependencies, name), 'Unexpected dependency: ' + name);
    return dependencies[name];
  }, module, module.exports);
  return id => module.exports.POST(new Request('http://localhost/api/jobs/' + id + '/stop', { method: 'POST' }), {
    params: Promise.resolve({ jobID: id }),
  });
}

// A separate process holds a genuine SQLite write transaction even if the
// synchronous native adapter blocks this process's event loop. It releases
// relative to the Stop handler entering updateIf, not a guessed startup delay.
async function lockWriter(filename, id, replacement, duration) {
  const child = spawn(process.execPath, ['-e', `
    const Database = require('better-sqlite3');
    const db = new Database(process.argv[1]);
    db.exec('BEGIN IMMEDIATE');
    if (process.argv[3] === 'replace') {
      db.prepare("UPDATE Job SET attempt_id = 'new-attempt', info = 'new owner', stop = 0 WHERE id = ?").run(process.argv[2]);
    } else {
      db.prepare("UPDATE Job SET info = 'checkpoint publication' WHERE id = ?").run(process.argv[2]);
    }
    const cleanup = setTimeout(() => { db.exec('ROLLBACK'); db.close(); process.exit(2); }, 30000);
    process.once('message', () => {
      setTimeout(() => {
        clearTimeout(cleanup);
        db.exec('COMMIT');
        db.close();
        process.disconnect();
      }, Number(process.argv[4]));
    });
    process.send('locked');
  `, filename, id, replacement ? 'replace' : 'hold', String(duration)], {
    stdio: ['ignore', 'ignore', 'inherit', 'ipc'],
  });
  const exit = once(child, 'exit');
  const ready = await Promise.race([
    once(child, 'message').then(([message]) => message),
    exit.then(([code]) => { throw new Error('Writer exited before locking: ' + code); }),
  ]);
  assert.equal(ready, 'locked');
  return {
    release: () => child.send('release'),
    finish: async () => {
      if (child.connected) child.disconnect();
      if (child.exitCode === null && child.signalCode === null) child.kill();
      await exit;
    },
    committed: async () => {
      const [code] = await exit;
      assert.equal(code, 0, 'Writer should commit normally');
    },
  };
}

test('Stop persists across SQLite write contention and fences a replaced attempt', { timeout: 90_000 }, async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'aitk-stop-contention-'));
  const oldEnv = { ...process.env };
  const filename = path.join(root, 'jobs.sqlite');
  Object.assign(process.env, {
    AITK_SQLITE_PATH: filename,
    AITK_DB_PROVIDER: 'sqlite',
    AI_TOOLKIT_DB_JOURNAL_MODE: 'WAL',
  });
  let disconnect;
  let writer;
  try {
    await run(process.execPath, ['scripts/prepare-db.mjs'], { env: process.env, timeout: 60_000 });
    const real = await import('../dist/src/server/db.js');
    disconnect = real.disconnectDb;
    const { db } = real;
    let releaseWriter = null;
    let signals = [];
    let remoteRequests = [];
    const post = await loadStopRoute({
      'child_process': { execFile: (_executable, args, _options, callback) => {
        // Assert from the persisted row, not the response object, before
        // simulating a signal. No actual process is targeted.
        const id = args[2];
        db.jobs.findById(id).then(row => {
          assert.equal(row.status, 'stopping');
          assert.equal(row.stop, true);
          assert.equal(row.attempt_id, args[3]);
          signals.push(args.slice(2));
          callback(null, '', '');
        }).catch(callback);
      } },
      util: { promisify },
      '@/server/db': { ...real, db: { jobs: {
        findById: id => db.jobs.findById(id),
        updateIf: (id, expected, patch) => {
          releaseWriter?.();
          return db.jobs.updateIf(id, expected, patch);
        },
      } } },
      '@/server/pythonPath': { getToolkitPythonPath: () => 'fixture-python' },
      '@/paths': { TOOLKIT_ROOT: root },
      '@/server/remoteClient': {
        isLocalWorker: id => !id || id === 'local',
        getRemoteWorker: async id => ({ id }),
        remoteJson: async (worker, route, init) => remoteRequests.push({ worker, route, init }),
        syncRemoteJob: async job => ({ ...job, status: 'stopping' }),
        isRemoteJobMissingError: () => false,
        markRemoteJobMissing: async () => { throw new Error('unexpected missing job'); },
      },
    });
    for (const replacement of [false, true]) {
      const job = await db.jobs.create({
        name: replacement ? 'replacement' : 'owner',
        gpu_ids: '0', job_config: '{}', status: 'running', worker_id: 'local',
        attempt_id: 'old-attempt', pid: 12345, process_started_at: 123, return_to_queue: !replacement,
      });
      // Six seconds exceeds upstream's former five-second timeout. The stale
      // attempt case is shorter; both lock first, then read the old WAL state.
      writer = await lockWriter(filename, job.id, replacement, replacement ? 200 : 6000);
      releaseWriter = writer.release;
      const response = await post(job.id);
      releaseWriter = null;
      await writer.committed();
      writer = undefined;
      const row = await db.jobs.findById(job.id);
      assert.equal(response.status, replacement ? 409 : 200);
      assert.equal(row.attempt_id, replacement ? 'new-attempt' : 'old-attempt');
      assert.equal(row.status, replacement ? 'running' : 'stopping');
      assert.equal(row.stop, !replacement);
      assert.equal(row.return_to_queue, false);
      assert.equal(signals.length, 1);
      if (replacement) assert.equal(row.info, 'new owner');
      else assert.deepEqual(signals[0], [job.id, 'old-attempt', '12345', '123']);
    }
    const remote = await db.jobs.create({
      name: 'remote', gpu_ids: '0', job_config: '{}', status: 'running',
      worker_id: 'worker-1', remote_job_id: 'remote-id', attempt_id: 'remote-attempt',
    });
    assert.equal((await post(remote.id)).status, 200);
    assert.deepEqual(remoteRequests, [{
      worker: { id: 'worker-1' }, route: '/api/jobs/remote-id/stop', init: { method: 'POST' },
    }]);
    assert.equal((await db.jobs.findById(remote.id)).status, 'running');
    assert.equal(signals.length, 1);
  } finally {
    await writer?.finish();
    await disconnect?.();
    for (const key of ['AITK_SQLITE_PATH', 'AITK_DB_PROVIDER', 'AI_TOOLKIT_DB_JOURNAL_MODE', 'DATABASE_URL']) {
      if (oldEnv[key] === undefined) delete process.env[key];
      else process.env[key] = oldEnv[key];
    }
    await fs.rm(root, { recursive: true, force: true });
  }
});
