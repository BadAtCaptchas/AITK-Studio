import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import timers from 'node:timers/promises';
import test from 'node:test';
import { createRequire } from 'node:module';
import ts from 'typescript';

const require = createRequire(import.meta.url);
const commandInput = require('../dist/src/server/commandInput.js');
const loraContinuation = require('../dist/src/server/loraContinuation.js');

function load(relative, dependencies) {
  const code = ts.transpileModule(fs.readFileSync(new URL(relative, import.meta.url), 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, esModuleInterop: true },
  }).outputText;
  const loaded = { exports: {} };
  new Function('require', 'module', 'exports', code)(name => {
    assert.ok(Object.hasOwn(dependencies, name), `Unexpected dependency: ${name}`);
    return dependencies[name];
  }, loaded, loaded.exports);
  return loaded.exports;
}

function fixture() {
  const records = new Map();
  let job = {
    id: 'remote-caption',
    worker_id: 'remote-worker',
    status: 'stopped',
    attempt_id: null,
    job_type: 'caption',
    updated_at: new Date(),
    job_config: '{"config":{"process":[]}}',
  };
  let writes = 0, preflights = 0;
  let obsoleteEncrypted = false, invalidConfig = false;
  const db = {
    runtime: {
      get: async key => structuredClone(records.get(key) ?? null),
      compareAndSwap: async (key, version, value) => {
        if ((records.get(key)?.version ?? null) !== version) return false;
        records.set(key, { key, version: (version ?? 0) + 1, value: structuredClone(value) });
        return true;
      },
      delete: async (key, version) => records.get(key)?.version === version && records.delete(key),
    },
    jobs: {
      findById: async id => (id === job.id ? structuredClone(job) : null),
      updateIf: async (id, expected, patch) => {
        if (
          id !== job.id ||
          job.attempt_id !== expected.attempt_id ||
          expected.status !== job.status ||
          +expected.updated_at !== +job.updated_at
        )
          return null;
        writes++;
        job = { ...job, ...patch, updated_at: new Date(+job.updated_at + 1) };
        return structuredClone(job);
      },
    },
  };
  const lease = load('../src/server/processLease.ts', {
    os,
    crypto,
    'timers/promises': timers,
    './db': { db },
    './processBirth': { getProcessBirth: async () => 1000, processBirthMatches: (a, b) => a === b },
  });
  const operations = load('../src/server/operations.ts', {
    crypto,
    './db': { db },
    './processLease': lease,
    './commandInput': commandInput,
    './plainDatasets': {
      ENCRYPTED_DATASETS_REMOVED_CODE: 'ENCRYPTED_DATASETS_REMOVED',
      ENCRYPTED_DATASETS_REMOVED_MESSAGE: 'Encrypted datasets have been removed.',
    },
  });
  const jobStart = load('../src/server/jobStart.ts', {
    './loraContinuation': loraContinuation,
    '../domain/configContract': {
      configContractErrors: () => {
        preflights++;
        return invalidConfig ? ['Invalid synthetic config'] : [];
      },
    },
    'fs/promises': {},
    './pythonPath': {},
    './db': { db },
    './operations': operations,
    './trainingJobBundle': {},
    './remoteClient': { isLocalWorker: () => false },
    './remoteCaptionDispatch': {},
    './plainDatasets': {
      ENCRYPTED_DATASETS_REMOVED_CODE: 'ENCRYPTED_DATASETS_REMOVED',
      ENCRYPTED_DATASETS_REMOVED_MESSAGE: 'Encrypted datasets have been removed.',
      hasObsoleteEncryptedDatasetsInJobConfig: async () => obsoleteEncrypted,
    },
    './secureRemoteCaptionJobs': {},
    './remoteDatasetSync': {},
    '../../cron/actions/startJob': {},
    './queueCoordination': {},
    './processLease': lease,
  });
  const remote = () =>
    load('../src/server/remoteStartOperation.ts', {
      crypto,
      './db': { db },
      './jobStart': jobStart,
      './operations': operations,
      './plainDatasets': {
        ENCRYPTED_DATASETS_REMOVED_CODE: 'ENCRYPTED_DATASETS_REMOVED',
        ENCRYPTED_DATASETS_REMOVED_MESSAGE: 'Encrypted datasets have been removed.',
      },
    });
  return {
    remote,
    operations,
    records,
    db,
    jobStart,
    accept: (key = 'durable-start-key', jobID = job.id) => remote().acceptRemoteStart(jobID, { idempotencyKey: key }),
    get job() {
      return structuredClone(job);
    },
    get writes() {
      return writes;
    },
    get preflights() {
      return preflights;
    },
    setJob: patch => {
      job = { ...job, ...patch };
    },
    setObsoleteEncrypted: () => {
      obsoleteEncrypted = true;
    },
    setInvalid: () => {
      invalidConfig = true;
    },
  };
}

for (const state of ['completed', 'failed', 'canceled']) {
  test(`same-key ${state} remote-start receipt replays while its accepted job remains active`, async () => {
    const f = fixture();
    const first = await f.accept();
    await f.operations.updateOperation(first.id, {
      state,
      result: { jobID: 'remote-caption' },
      error: state === 'failed' ? 'Recorded failure' : null,
    });
    f.setJob({ status: 'running' });
    const beforeJob = f.job,
      beforeWrites = f.writes,
      beforePreflights = f.preflights;
    const replay = await f.accept();
    assert.equal(replay.id, first.id);
    assert.equal(replay.state, state);
    assert.deepEqual(f.job, beforeJob);
    assert.equal(f.writes, beforeWrites);
    assert.equal(f.preflights, beforePreflights, 'historical acknowledgement is not a fresh start');
  });
}

test('old terminal key returns its own receipt instead of attaching to a newer active command', async () => {
  const f = fixture();
  const first = await f.accept();
  await f.operations.updateOperation(first.id, { state: 'completed' });
  f.setJob({ status: 'stopped' });
  const newer = await f.accept('newer-start-key');
  const beforeJob = f.job,
    beforeWrites = f.writes;
  const replay = await f.accept();
  assert.equal(replay.id, first.id);
  assert.equal(replay.state, 'completed');
  assert.equal((await f.operations.activeOperationForResource('job:remote-caption')).id, newer.id);
  assert.deepEqual(f.job, beforeJob);
  assert.equal(f.writes, beforeWrites);
});

test('foreign job and mismatched-kind receipts are rejected before preflight or job mutation', async () => {
  for (const mismatch of ['job', 'kind']) {
    const f = fixture();
    const first = await f.accept();
    await f.operations.updateOperation(first.id, { state: 'completed' });
    if (mismatch === 'job') f.setJob({ id: 'different-job', status: 'stopped', attempt_id: null });
    else {
      const row = f.records.get(`operation:${first.id}`);
      row.value.input = {
        kind: 'dataset-import',
        uploadID: 'u',
        root: 'fixture-root',
        chunked: false,
        chunksTotal: 0,
        expectedBytes: null,
        preferredName: null,
        gpuIds: null,
      };
    }
    const beforeWrites = f.writes,
      beforePreflights = f.preflights;
    await assert.rejects(f.accept(), error => error.status === 409 && error.payload.code === 'IDEMPOTENCY_KEY_CONFLICT');
    assert.equal(f.writes, beforeWrites);
    assert.equal(f.preflights, beforePreflights);
  }
});

test('an active job still rejects a fresh or absent command key after the prior operation ended', async () => {
  const f = fixture();
  const first = await f.accept();
  await f.operations.updateOperation(first.id, { state: 'completed' });
  f.setJob({ status: 'running' });
  for (const request of [{}, { idempotencyKey: 'different-start-key' }]) {
    await assert.rejects(
      f.remote().acceptRemoteStart('remote-caption', request),
      error => error.status === 409 && error.payload.code === 'JOB_ACTIVE',
    );
  }
});

test('active remote-start attachment remains available without preparing or claiming the job again', async () => {
  const f = fixture();
  const first = await f.accept();
  for (const request of [{}, { idempotencyKey: 'durable-start-key' }, { idempotencyKey: 'another-key' }]) {
    const beforeWrites = f.writes,
      beforePreflights = f.preflights;
    const replay = await f.remote().acceptRemoteStart('remote-caption', request);
    assert.equal(replay.id, first.id);
    assert.equal(f.writes, beforeWrites);
    assert.equal(f.preflights, beforePreflights);
  }
});

test('remote start rejects obsolete encrypted datasets and invalid configs before claiming the job', async () => {
  for (const guard of ['encrypted', 'config']) {
    const f = fixture();
    if (guard === 'encrypted') f.setObsoleteEncrypted();
    else f.setInvalid();
    const beforeJob = f.job;
    await assert.rejects(
      f.accept(),
      error => error.payload.code === (guard === 'encrypted' ? 'ENCRYPTED_DATASETS_REMOVED' : 'INVALID_CONFIG'),
    );
    assert.deepEqual(f.job, beforeJob);
  }
});

test('execution still rejects changed config before reclaiming an unowned operation', async () => {
  const f = fixture();
  const first = await f.accept();
  f.setJob({ status: 'stopped', attempt_id: null, job_config: '{"config":{"process":[]},"changed":true}' });
  const beforeJob = f.job;
  await assert.rejects(f.remote().executeRemoteStart(first), /configuration changed/);
  assert.deepEqual(f.job, beforeJob);
});

test('start route rejects invalid keys and unauthorized requests before remote acceptance', async () => {
  const f = fixture();
  let authenticated = true,
    accepted = 0;
  const { POST } = load('../src/app/api/jobs/[jobID]/start/route.ts', {
    '@/server/commandInput': commandInput,
    '@/server/jobStart': f.jobStart,
    '@/server/db': { db: f.db },
    '@/server/remoteClient': { isLocalWorker: () => false },
    '@/server/remoteStartOperation': {
      acceptRemoteStart: async () => {
        accepted++;
        assert.fail('invalid request accepted');
      },
    },
    '@/server/remoteStartProgress': {},
    '@/server/startCommand': {},
    '@/utils/authSession': { isRequestAuthenticated: async () => authenticated },
  });
  const post = body =>
    POST(
      new Request('http://localhost/api/jobs/remote-caption/start', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(body),
      }),
      { params: Promise.resolve({ jobID: 'remote-caption' }) },
    );
  for (const idempotencyKey of ['', 'short', '../not-valid', 42, 'x'.repeat(129)]) {
    assert.equal((await post({ idempotencyKey })).status, 400);
  }
  authenticated = false;
  assert.equal((await post({ idempotencyKey: 'valid-command-key' })).status, 401);
  assert.equal(accepted, 0);
});

