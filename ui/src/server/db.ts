import { randomUUID } from 'crypto';
import fs from 'fs';
import path from 'path';
import { MongoClient, type Collection, type Db, type Document } from 'mongodb';
import { PrismaBetterSqlite3 } from '@prisma/adapter-better-sqlite3';
import { Prisma, PrismaClient } from '../generated/prisma/client';
import sqlite3 from 'sqlite3';
import { TOOLKIT_ROOT } from '../paths';
import type { Job, JobReplica, Queue, WorkerNode } from '../types';
import { buildMetricSeriesResult, normalizeMetricMaxPoints } from './metricsDownsample';

export type DatabaseProvider = 'sqlite' | 'mongodb';

export type DatabaseConfig = {
  provider: DatabaseProvider;
  sqlitePath: string;
  sqliteUrl: string;
  mongoUri: string | null;
  mongoDb: string;
};

export type SettingRecord = {
  id?: number;
  key: string;
  value: string;
};

export type JobCreateInput = {
  id?: string;
  name: string;
  worker_id?: string;
  remote_job_id?: string | null;
  remote_sync_at?: Date | string | null;
  remote_error?: string | null;
  gpu_ids: string;
  storage_key?: string | null;
  attempt_id?: string | null;
  process_started_at?: number | null;
  job_config: string;
  status?: string;
  stop?: boolean;
  return_to_queue?: boolean;
  step?: number;
  info?: string;
  speed_string?: string;
  queue_position?: number;
  pid?: number | null;
  job_type?: string;
  job_ref?: string | null;
  save_now?: boolean;
  sample_now?: boolean;
};

export type JobUpdateInput = Partial<Omit<JobCreateInput, 'id'>>;

export type QueueCreateInput = {
  id?: number;
  worker_id?: string;
  gpu_ids: string;
  is_running?: boolean;
};

export type QueueUpdateInput = Partial<Pick<Queue, 'worker_id' | 'gpu_ids' | 'is_running'>>;

export type WorkerNodeRecord = WorkerNode & {
  api_token: string;
};

export type WorkerNodeCreateInput = {
  id?: string;
  name: string;
  base_url: string;
  api_token: string;
  enabled?: boolean;
  offline_bypass_enabled?: boolean;
  last_status?: string;
  last_error?: string | null;
  last_checked_at?: Date | string | null;
  capabilities?: string;
  gpus?: string;
};

export type WorkerNodeUpdateInput = Partial<Omit<WorkerNodeCreateInput, 'id'>>;

export type JobReplicaCreateInput = {
  id?: string;
  job_id: string;
  worker_id: string;
  remote_job_id: string;
  role?: JobReplica['role'];
  last_synced_at?: Date | string | null;
  last_error?: string | null;
};

export type JobReplicaUpdateInput = Partial<Omit<JobReplicaCreateInput, 'id' | 'job_id' | 'worker_id'>>;

export type LossPoint = {
  step: number;
  wall_time: number;
  value: number | null;
  value_text?: string | null;
};

export type LossLogResult = {
  key: string;
  keys: string[];
  points: LossPoint[];
};

export type MetricKeyInfo = {
  key: string;
  first_seen_step: number | null;
  last_seen_step: number | null;
};

export type MetricSeriesResult = {
  key: string;
  totalCount: number;
  firstStep: number | null;
  lastStep: number | null;
  latest: LossPoint | null;
  downsampled: boolean;
  points: LossPoint[];
};

export type MetricsResult = {
  keys: string[];
  keyInfo: MetricKeyInfo[];
  series: Record<string, MetricSeriesResult>;
};

function coerceMetricValue(value: number | null | undefined, valueText: string | null | undefined): number | null {
  if (value != null) return Number(value);
  if (!valueText) return null;
  const numericValue = Number(valueText);
  return Number.isFinite(numericValue) ? numericValue : null;
}

const DEFAULT_MONGODB_DB = 'ai_toolkit';
const SQLITE_BUSY_TIMEOUT_MS = 30_000;

declare global {
  var __aitkPrismaClient: PrismaClient | undefined;
  var __aitkMongoClientPromise: Promise<MongoClient> | undefined;
}

export class DatabaseConfigError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'DatabaseConfigError';
  }
}

export class UniqueConstraintError extends Error {
  code = 'P2002';

  constructor(message: string) {
    super(message);
    this.name = 'UniqueConstraintError';
  }
}

function normalizeProvider(rawProvider?: string): DatabaseProvider {
  const provider = (rawProvider || 'sqlite').trim().toLowerCase();
  if (provider === 'sqlite' || provider === 'mongodb') {
    return provider;
  }
  throw new DatabaseConfigError(`Invalid AITK_DB_PROVIDER "${rawProvider}". Expected "sqlite" or "mongodb".`);
}

function normalizeSqlitePath(rawPath?: string) {
  return path.resolve(rawPath && rawPath.trim() ? rawPath : path.join(TOOLKIT_ROOT, 'aitk_db.db'));
}

function sqliteFileUrl(sqlitePath: string) {
  return `file:${sqlitePath.replace(/\\/g, '/')}`;
}

export function getDatabaseConfig(): DatabaseConfig {
  const provider = normalizeProvider(process.env.AITK_DB_PROVIDER);
  const sqlitePath = normalizeSqlitePath(process.env.AITK_SQLITE_PATH);
  const mongoUri = process.env.AITK_MONGODB_URI?.trim() || null;
  const mongoDb = process.env.AITK_MONGODB_DB?.trim() || DEFAULT_MONGODB_DB;

  if (provider === 'mongodb' && !mongoUri) {
    throw new DatabaseConfigError('AITK_MONGODB_URI is required when AITK_DB_PROVIDER=mongodb.');
  }

  return {
    provider,
    sqlitePath,
    sqliteUrl: sqliteFileUrl(sqlitePath),
    mongoUri,
    mongoDb,
  };
}

export function isMongoProvider() {
  return getDatabaseConfig().provider === 'mongodb';
}

function getPrisma() {
  if (!globalThis.__aitkPrismaClient) {
    const config = getDatabaseConfig();
    process.env.DATABASE_URL = process.env.DATABASE_URL || config.sqliteUrl;
    const adapter = new PrismaBetterSqlite3(
      { url: config.sqliteUrl, timeout: SQLITE_BUSY_TIMEOUT_MS },
      { timestampFormat: 'unixepoch-ms' },
    );
    globalThis.__aitkPrismaClient = new PrismaClient({ adapter });
  }
  return globalThis.__aitkPrismaClient;
}

async function getMongoClient() {
  const config = getDatabaseConfig();
  if (!config.mongoUri) {
    throw new DatabaseConfigError('AITK_MONGODB_URI is required when AITK_DB_PROVIDER=mongodb.');
  }
  if (!globalThis.__aitkMongoClientPromise) {
    globalThis.__aitkMongoClientPromise = new MongoClient(config.mongoUri).connect();
  }
  return globalThis.__aitkMongoClientPromise;
}

async function getMongoDb() {
  const config = getDatabaseConfig();
  const client = await getMongoClient();
  return client.db(config.mongoDb);
}

function duplicateKeyToUniqueError(error: unknown): never {
  if (typeof error === 'object' && error !== null && (error as any).code === 11000) {
    throw new UniqueConstraintError('Unique constraint failed');
  }
  throw error;
}

function isSingleFieldIndex(index: Document, field: string) {
  const key = index?.key || {};
  const entries = Object.entries(key);
  return entries.length === 1 && entries[0][0] === field && entries[0][1] === 1;
}

function parseDate(value: unknown, fallback = new Date()) {
  if (value instanceof Date) return value;
  if (typeof value === 'string' || typeof value === 'number') {
    const date = new Date(value);
    if (!Number.isNaN(date.getTime())) return date;
  }
  return fallback;
}

function normalizeJob(raw: any): Job | null {
  if (!raw) return null;
  return {
    id: String(raw.id),
    name: String(raw.name ?? ''),
    storage_key: raw.storage_key == null ? null : String(raw.storage_key),
    attempt_id: raw.attempt_id == null ? null : String(raw.attempt_id),
    process_started_at: typeof raw.process_started_at === 'number' ? raw.process_started_at : null,
    worker_id: String(raw.worker_id ?? 'local'),
    remote_job_id: raw.remote_job_id == null ? null : String(raw.remote_job_id),
    remote_sync_at: raw.remote_sync_at == null ? null : parseDate(raw.remote_sync_at),
    remote_error: raw.remote_error == null ? null : String(raw.remote_error),
    gpu_ids: String(raw.gpu_ids ?? ''),
    job_config: String(raw.job_config ?? ''),
    created_at: parseDate(raw.created_at),
    updated_at: parseDate(raw.updated_at),
    status: String(raw.status ?? 'stopped'),
    stop: Boolean(raw.stop),
    return_to_queue: Boolean(raw.return_to_queue),
    step: Number(raw.step ?? 0),
    info: String(raw.info ?? ''),
    speed_string: String(raw.speed_string ?? ''),
    queue_position: Number(raw.queue_position ?? 0),
    pid: raw.pid == null ? null : Number(raw.pid),
    job_type: String(raw.job_type ?? 'train'),
    job_ref: raw.job_ref == null ? null : String(raw.job_ref),
    save_now: Boolean(raw.save_now),
    sample_now: Boolean(raw.sample_now),
  };
}

function normalizeJobReplica(raw: any): JobReplica | null {
  if (!raw) return null;
  return {
    id: String(raw.id),
    job_id: String(raw.job_id),
    worker_id: String(raw.worker_id),
    remote_job_id: String(raw.remote_job_id),
    role: raw.role === 'home' ? 'home' : 'execution',
    last_synced_at: raw.last_synced_at == null ? null : parseDate(raw.last_synced_at),
    last_error: raw.last_error == null ? null : String(raw.last_error),
    created_at: parseDate(raw.created_at),
    updated_at: parseDate(raw.updated_at),
  };
}

function normalizeQueue(raw: any): Queue | null {
  if (!raw) return null;
  return {
    id: Number(raw.id ?? 0),
    worker_id: String(raw.worker_id ?? 'local'),
    gpu_ids: String(raw.gpu_ids ?? ''),
    is_running: Boolean(raw.is_running),
  };
}

function normalizeWorkerNode(raw: any): WorkerNodeRecord | null {
  if (!raw) return null;
  return {
    id: String(raw.id),
    name: String(raw.name ?? ''),
    base_url: String(raw.base_url ?? ''),
    api_token: String(raw.api_token ?? ''),
    enabled: Boolean(raw.enabled ?? true),
    offline_bypass_enabled: Boolean(raw.offline_bypass_enabled ?? false),
    last_status: String(raw.last_status ?? 'unknown'),
    last_error: raw.last_error == null ? null : String(raw.last_error),
    last_checked_at: raw.last_checked_at == null ? null : parseDate(raw.last_checked_at),
    capabilities: String(raw.capabilities ?? '{}'),
    gpus: String(raw.gpus ?? '[]'),
    created_at: parseDate(raw.created_at),
    updated_at: parseDate(raw.updated_at),
  };
}

function normalizeSetting(raw: any): SettingRecord | null {
  if (!raw) return null;
  return {
    id: raw.id == null ? undefined : Number(raw.id),
    key: String(raw.key ?? ''),
    value: String(raw.value ?? ''),
  };
}

function mongoCollection<T extends Document = Document>(db: Db, name: string): Collection<T> {
  return db.collection<T>(name);
}

function openSqliteDb(filename: string) {
  const sqlite = new sqlite3.Database(filename);
  sqlite.configure('busyTimeout', SQLITE_BUSY_TIMEOUT_MS);
  return sqlite;
}

function sqliteAll<T = any>(sqlite: sqlite3.Database, sql: string, params: any[] = []) {
  return new Promise<T[]>((resolve, reject) => {
    sqlite.all(sql, params, (err, rows) => {
      if (err) reject(err);
      else resolve(rows as T[]);
    });
  });
}

function sqliteGet<T = any>(sqlite: sqlite3.Database, sql: string, params: any[] = []) {
  return new Promise<T | undefined>((resolve, reject) => {
    sqlite.get(sql, params, (err, row) => {
      if (err) reject(err);
      else resolve(row as T | undefined);
    });
  });
}

function sqliteRun(sqlite: sqlite3.Database, sql: string, params: unknown[] = []) {
  return new Promise<void>((resolve, reject) => {
    sqlite.run(sql, params, err => (err ? reject(err) : resolve()));
  });
}

function closeSqliteDb(sqlite: sqlite3.Database) {
  return new Promise<void>((resolve, reject) => {
    sqlite.close(err => (err ? reject(err) : resolve()));
  });
}

async function pathExists(filePath: string) {
  try {
    await fs.promises.access(filePath);
    return true;
  } catch {
    return false;
  }
}

async function readSqliteLossLog(
  logPath: string,
  key: string,
  limit: number,
  sinceStep: number | null,
  stride: number,
): Promise<LossLogResult> {
  if (!(await pathExists(logPath))) {
    return { keys: [], key, points: [] };
  }

  const sqlite = openSqliteDb(logPath);
  try {
    const keysRows = await sqliteAll<{ key: string }>(sqlite, `SELECT key FROM metric_keys ORDER BY key ASC`);
    const keys = keysRows.map(row => row.key);
    const points = await sqliteAll<{
      step: number;
      wall_time: number;
      value: number | null;
      value_text: string | null;
    }>(
      sqlite,
      `
      SELECT
        m.step AS step,
        s.wall_time AS wall_time,
        m.value_real AS value,
        m.value_text AS value_text
      FROM metrics m
      JOIN steps s ON s.step = m.step
      WHERE m.key = ?
        AND (? IS NULL OR m.step > ?)
        AND (m.step % ?) = 0
      ORDER BY m.step ASC
      LIMIT ?
      `,
      [key, sinceStep, sinceStep, stride, limit],
    );

    return {
      key,
      keys,
      points: points.map(point => ({
        step: point.step,
        wall_time: point.wall_time,
        value: coerceMetricValue(point.value, point.value_text),
        value_text: point.value_text,
      })),
    };
  } finally {
    await closeSqliteDb(sqlite);
  }
}

async function readMongoLossLog(
  jobID: string,
  key: string,
  limit: number,
  sinceStep: number | null,
  stride: number,
): Promise<LossLogResult> {
  const mongo = await getMongoDb();
  const metricKeys = mongoCollection(mongo, 'metric_keys');
  const metrics = mongoCollection(mongo, 'metrics');

  const keysRows = await metricKeys
    .find({ job_id: jobID }, { projection: { _id: 0, key: 1 } })
    .sort({ key: 1 })
    .toArray();
  const keys = keysRows.map(row => String(row.key));

  const filter: Document = { job_id: jobID, key };
  if (sinceStep !== null) {
    filter.step = { $gt: sinceStep };
  }
  if (stride > 1) {
    filter.$expr = { $eq: [{ $mod: ['$step', stride] }, 0] };
  }

  const rows = await metrics
    .find(filter, { projection: { _id: 0, step: 1, wall_time: 1, value_real: 1, value_text: 1 } })
    .sort({ step: 1 })
    .limit(limit)
    .toArray();

  return {
    key,
    keys,
    points: rows.map(row => ({
      step: Number(row.step ?? 0),
      wall_time: Number(row.wall_time ?? 0),
      value: coerceMetricValue(row.value_real == null ? null : Number(row.value_real), row.value_text),
      value_text: row.value_text == null ? null : String(row.value_text),
    })),
  };
}

function expandMetricKeys(allKeys: string[], requestedKeys: string[]): string[] {
  const out = new Set<string>();
  const sortedKeys = [...allKeys].sort();

  for (const raw of requestedKeys) {
    const token = raw.trim();
    if (!token) continue;

    if (token === '*') {
      for (const key of sortedKeys) out.add(key);
      continue;
    }

    if (token.endsWith('*')) {
      const prefix = token.slice(0, -1);
      for (const key of sortedKeys) {
        if (key.startsWith(prefix)) out.add(key);
      }
      continue;
    }

    out.add(token);
  }

  return Array.from(out).sort();
}

function buildMetricSeries(
  key: string,
  points: LossPoint[],
  totalCount: number,
  firstStep: number | null,
  lastStep: number | null,
  latest: LossPoint | null,
  maxPoints: number,
): MetricSeriesResult {
  return buildMetricSeriesResult(key, points, totalCount, firstStep, lastStep, latest, maxPoints);
}

function parseStepMapValue(value: Record<string, number | null> | undefined, key: string, fallback: number | null) {
  if (!value) return fallback;
  const step = value[key];
  return typeof step === 'number' && Number.isFinite(step) ? step : fallback;
}

async function readSqliteMetrics(
  logPath: string,
  options: {
    keys: string[];
    maxPoints: number;
    sinceStep: number | null;
    sinceSteps?: Record<string, number | null>;
  },
): Promise<MetricsResult> {
  if (!(await pathExists(logPath))) {
    return { keys: [], keyInfo: [], series: {} };
  }

  const sqlite = openSqliteDb(logPath);
  try {
    const keyRows = await sqliteAll<MetricKeyInfo>(
      sqlite,
      `SELECT key, first_seen_step, last_seen_step FROM metric_keys ORDER BY key ASC`,
    );
    const allKeys = keyRows.map(row => row.key);
    const requestedKeys = expandMetricKeys(allKeys, options.keys);
    const maxPoints = normalizeMetricMaxPoints(options.maxPoints);
    const fetchLimit = maxPoints;
    const series: Record<string, MetricSeriesResult> = {};

    for (const key of requestedKeys) {
      const sinceStep = parseStepMapValue(options.sinceSteps, key, options.sinceStep);
      const info = keyRows.find(row => row.key === key);

      if (!info) {
        series[key] = buildMetricSeries(key, [], 0, null, null, null, maxPoints);
        continue;
      }

      const total = await sqliteGet<{ count: number }>(sqlite, `SELECT COUNT(*) AS count FROM metrics WHERE key = ?`, [
        key,
      ]);
      const latestRow = await sqliteGet<{
        step: number;
        wall_time: number;
        value: number | null;
        value_text: string | null;
      }>(
        sqlite,
        `
        SELECT
          m.step AS step,
          s.wall_time AS wall_time,
          m.value_real AS value,
          m.value_text AS value_text
        FROM metrics m
        JOIN steps s ON s.step = m.step
        WHERE m.key = ?
        ORDER BY m.step DESC
        LIMIT 1
        `,
        [key],
      );
      const rows = await sqliteAll<{
        step: number;
        wall_time: number;
        value: number | null;
        value_text: string | null;
      }>(
        sqlite,
        `
        SELECT *
        FROM (
          SELECT
            m.step AS step,
            s.wall_time AS wall_time,
            m.value_real AS value,
            m.value_text AS value_text
          FROM metrics m
          JOIN steps s ON s.step = m.step
          WHERE m.key = ?
            AND (? IS NULL OR m.step > ?)
          ORDER BY m.step DESC
          LIMIT ?
        ) AS bounded
        ORDER BY bounded.step ASC
        `,
        [key, sinceStep, sinceStep, fetchLimit],
      );
      const points = rows.map(point => ({
        step: point.step,
        wall_time: point.wall_time,
        value: coerceMetricValue(point.value, point.value_text),
        value_text: point.value_text,
      }));
      const latest = latestRow
        ? {
            step: latestRow.step,
            wall_time: latestRow.wall_time,
            value: coerceMetricValue(latestRow.value, latestRow.value_text),
            value_text: latestRow.value_text,
          }
        : null;

      series[key] = buildMetricSeries(
        key,
        points,
        Number(total?.count ?? 0),
        info.first_seen_step,
        info.last_seen_step,
        latest,
        maxPoints,
      );
    }

    return { keys: allKeys, keyInfo: keyRows, series };
  } finally {
    await closeSqliteDb(sqlite);
  }
}

async function readMongoMetrics(
  jobID: string,
  options: {
    keys: string[];
    maxPoints: number;
    sinceStep: number | null;
    sinceSteps?: Record<string, number | null>;
  },
): Promise<MetricsResult> {
  const mongo = await getMongoDb();
  const metricKeys = mongoCollection(mongo, 'metric_keys');
  const metrics = mongoCollection(mongo, 'metrics');
  const keyRowsRaw = await metricKeys
    .find({ job_id: jobID }, { projection: { _id: 0, key: 1, first_seen_step: 1, last_seen_step: 1 } })
    .sort({ key: 1 })
    .toArray();
  const keyRows: MetricKeyInfo[] = keyRowsRaw.map(row => ({
    key: String(row.key),
    first_seen_step: row.first_seen_step == null ? null : Number(row.first_seen_step),
    last_seen_step: row.last_seen_step == null ? null : Number(row.last_seen_step),
  }));
  const allKeys = keyRows.map(row => row.key);
  const requestedKeys = expandMetricKeys(allKeys, options.keys);
  const maxPoints = normalizeMetricMaxPoints(options.maxPoints);
  const fetchLimit = maxPoints;
  const series: Record<string, MetricSeriesResult> = {};

  for (const key of requestedKeys) {
    const sinceStep = parseStepMapValue(options.sinceSteps, key, options.sinceStep);
    const info = keyRows.find(row => row.key === key);

    if (!info) {
      series[key] = buildMetricSeries(key, [], 0, null, null, null, maxPoints);
      continue;
    }

    const filter: Document = { job_id: jobID, key };
    const pointFilter: Document = { ...filter };
    if (sinceStep !== null) {
      pointFilter.step = { $gt: sinceStep };
    }

    const [totalCount, latestRow, rows] = await Promise.all([
      metrics.countDocuments(filter),
      metrics
        .find(filter, { projection: { _id: 0, step: 1, wall_time: 1, value_real: 1, value_text: 1 } })
        .sort({ step: -1 })
        .limit(1)
        .next(),
      metrics
        .find(pointFilter, { projection: { _id: 0, step: 1, wall_time: 1, value_real: 1, value_text: 1 } })
        .sort({ step: -1 })
        .limit(fetchLimit)
        .toArray(),
    ]);
    const points = rows.reverse().map(row => ({
      step: Number(row.step ?? 0),
      wall_time: Number(row.wall_time ?? 0),
      value: coerceMetricValue(row.value_real == null ? null : Number(row.value_real), row.value_text),
      value_text: row.value_text == null ? null : String(row.value_text),
    }));
    const latest = latestRow
      ? {
          step: Number(latestRow.step ?? 0),
          wall_time: Number(latestRow.wall_time ?? 0),
          value: coerceMetricValue(
            latestRow.value_real == null ? null : Number(latestRow.value_real),
            latestRow.value_text,
          ),
          value_text: latestRow.value_text == null ? null : String(latestRow.value_text),
        }
      : null;

    series[key] = buildMetricSeries(
      key,
      points,
      totalCount,
      info.first_seen_step,
      info.last_seen_step,
      latest,
      maxPoints,
    );
  }

  return { keys: allKeys, keyInfo: keyRows, series };
}

async function ensureMongoIndexes() {
  const mongo = await getMongoDb();
  await Promise.all([
    mongoCollection(mongo, 'jobs').createIndexes([
      { key: { id: 1 }, unique: true },
      { key: { name: 1 }, unique: true },
      { key: { status: 1 } },
      { key: { worker_id: 1 } },
      { key: { remote_job_id: 1 } },
      { key: { gpu_ids: 1 } },
      { key: { job_type: 1 } },
      { key: { job_ref: 1 } },
      { key: { queue_position: 1 } },
    ]),
    mongoCollection(mongo, 'job_replicas').createIndexes([
      { key: { id: 1 }, unique: true },
      { key: { job_id: 1, worker_id: 1 }, unique: true },
      { key: { worker_id: 1, remote_job_id: 1 }, unique: true },
      { key: { job_id: 1 } },
      { key: { worker_id: 1 } },
    ]),
    mongoCollection(mongo, 'queues').createIndexes([
      { key: { id: 1 }, unique: true },
      { key: { worker_id: 1, gpu_ids: 1 }, unique: true },
      { key: { worker_id: 1 } },
      { key: { gpu_ids: 1 } },
    ]),
    mongoCollection(mongo, 'worker_nodes').createIndexes([
      { key: { id: 1 }, unique: true },
      { key: { name: 1 }, unique: true },
      { key: { enabled: 1 } },
    ]),
    mongoCollection(mongo, 'settings').createIndexes([{ key: { key: 1 }, unique: true }]),
    mongoCollection(mongo, 'metrics').createIndexes([
      { key: { job_id: 1, step: 1, key: 1 }, unique: true },
      { key: { job_id: 1, key: 1, step: 1 } },
    ]),
    mongoCollection(mongo, 'metric_keys').createIndexes([{ key: { job_id: 1, key: 1 }, unique: true }]),
  ]);

  const legacyRemoteJobs = await mongoCollection(mongo, 'jobs')
    .find({ remote_job_id: { $type: 'string', $ne: '' } }, { projection: { _id: 0 } })
    .toArray();
  if (legacyRemoteJobs.length > 0) {
    await mongoCollection(mongo, 'job_replicas').bulkWrite(
      legacyRemoteJobs.map(job => ({
        updateOne: {
          filter: { job_id: String(job.id), worker_id: String(job.worker_id || 'local') },
          update: {
            $setOnInsert: {
              id: `legacy-${String(job.id)}-${String(job.worker_id || 'local')}`,
              job_id: String(job.id),
              worker_id: String(job.worker_id || 'local'),
              remote_job_id: String(job.remote_job_id),
              role: 'execution',
              last_synced_at: job.remote_sync_at ?? null,
              last_error: job.remote_error ?? null,
              created_at: job.created_at ?? new Date(),
              updated_at: job.updated_at ?? new Date(),
            },
          },
          upsert: true,
        },
      })),
      { ordered: false },
    );
  }
}

async function nextMongoQueueId(queues: Collection<Document>) {
  const latest = await queues
    .find({}, { projection: { _id: 0, id: 1 } })
    .sort({ id: -1 })
    .limit(1)
    .next();
  const mongo = await getMongoDb();
  const counters = mongo.collection<{ _id: string; value: number }>('runtime_counters');
  try { await counters.updateOne({ _id: 'queue' }, { $max: { value: Number(latest?.id ?? 0) } }, { upsert: true }); }
  catch (error) { if (!(error && typeof error === 'object' && 'code' in error && error.code === 11000)) throw error; }
  const result = await counters.findOneAndUpdate({ _id: 'queue' }, { $inc: { value: 1 } }, { returnDocument: 'after' });
  return Number(result!.value);
}

export const db = {
  runtime: {
    async get(key: string): Promise<{ key: string; value: unknown; version: number } | null> {
      const row = isMongoProvider()
        ? await (await getMongoDb()).collection('runtime_records').findOne({ key })
        : await getPrisma().runtimeRecord.findUnique({ where: { key } });
      return row ? { key, value: JSON.parse(String(row.value)) as unknown, version: Number(row.version) } : null;
    },
    async compareAndSwap(key: string, version: number | null, value: unknown): Promise<boolean> {
      const encoded = JSON.stringify(value);
      if (Buffer.byteLength(encoded) > 8 * 1024 * 1024) throw new Error('Runtime record exceeds its size limit');
      if (isMongoProvider()) {
        const collection = (await getMongoDb()).collection<{ _id: string; key: string; value: string; version: number; updated_at: Date }>('runtime_records');
        if (version === null) {
          try { await collection.insertOne({ _id: key, key, value: encoded, version: 1, updated_at: new Date() }); return true; }
          catch (error) { if (error && typeof error === 'object' && 'code' in error && error.code === 11000) return false; throw error; }
        }
        const result = await collection.updateOne({ key, version }, { $set: { value: encoded, updated_at: new Date() }, $inc: { version: 1 } });
        return result.modifiedCount === 1;
      }
      if (version === null) {
        try { await getPrisma().runtimeRecord.create({ data: { key, value: encoded } }); return true; }
        catch (error) { if (error instanceof Prisma.PrismaClientKnownRequestError && error.code === 'P2002') return false; throw error; }
      }
      return (await getPrisma().runtimeRecord.updateMany({ where: { key, version }, data: { value: encoded, version: { increment: 1 } } })).count === 1;
    },
    async delete(key: string, version?: number): Promise<boolean> {
      const where = { key, ...(version === undefined ? {} : { version }) };
      if (isMongoProvider()) return (await (await getMongoDb()).collection('runtime_records').deleteOne(where)).deletedCount === 1;
      return (await getPrisma().runtimeRecord.deleteMany({ where })).count === 1;
    },
    async list(prefix: string, limit = 100, after = ''): Promise<Array<{ key: string; value: unknown; version: number }>> {
      const take = Math.min(1000, Math.max(1, limit));
      const rows = isMongoProvider()
        ? await (await getMongoDb()).collection('runtime_records').find({ key: { $gte: prefix, $lt: `${prefix}\uffff`, ...(after ? { $gt: after } : {}) } }).sort({ key: 1 }).limit(take).toArray()
        : await getPrisma().runtimeRecord.findMany({ where: { key: { startsWith: prefix, ...(after ? { gt: after } : {}) } }, orderBy: { key: 'asc' }, take });
      return rows.map(row => ({ key: String(row.key), value: JSON.parse(String(row.value)) as unknown, version: Number(row.version) }));
    },
  },
  settings: {
    async list(): Promise<SettingRecord[]> {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        const rows = await mongoCollection(mongo, 'settings')
          .find({}, { projection: { _id: 0 } })
          .sort({ key: 1 })
          .toArray();
        return rows.map(normalizeSetting).filter(Boolean) as SettingRecord[];
      }
      return getPrisma().settings.findMany();
    },

    async get(key: string): Promise<SettingRecord | null> {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        const row = await mongoCollection(mongo, 'settings').findOne({ key }, { projection: { _id: 0 } });
        return normalizeSetting(row);
      }
      return getPrisma().settings.findFirst({ where: { key } });
    },

    async upsert(key: string, value: string): Promise<SettingRecord> {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        await mongoCollection(mongo, 'settings').updateOne({ key }, { $set: { key, value } }, { upsert: true });
        return { key, value };
      }
      return getPrisma().settings.upsert({
        where: { key },
        update: { value },
        create: { key, value },
      });
    },

    async upsertMany(settings: Record<string, string>) {
      await Promise.all(Object.entries(settings).map(([key, value]) => db.settings.upsert(key, value ?? '')));
    },

    async delete(key: string, expectedValue?: string): Promise<void> {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        await mongoCollection(mongo, 'settings').deleteOne({ key, ...(expectedValue === undefined ? {} : { value: expectedValue }) });
        return;
      }

      try {
        await getPrisma().settings.deleteMany({ where: { key, ...(expectedValue === undefined ? {} : { value: expectedValue }) } });
      } catch (error: any) {
        if (error?.code !== 'P2025') throw error;
      }
    },
  },

  jobReplicas: {
    async listByJob(jobID: string): Promise<JobReplica[]> {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        const rows = await mongoCollection(mongo, 'job_replicas')
          .find({ job_id: jobID }, { projection: { _id: 0 } })
          .sort({ worker_id: 1 })
          .toArray();
        return rows.map(normalizeJobReplica).filter(Boolean) as JobReplica[];
      }
      const rows = await getPrisma().jobReplica.findMany({ where: { job_id: jobID }, orderBy: { worker_id: 'asc' } });
      return rows.map(normalizeJobReplica).filter(Boolean) as JobReplica[];
    },

    async findByJobAndWorker(jobID: string, workerID: string): Promise<JobReplica | null> {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        return normalizeJobReplica(
          await mongoCollection(mongo, 'job_replicas').findOne(
            { job_id: jobID, worker_id: workerID },
            { projection: { _id: 0 } },
          ),
        );
      }
      return normalizeJobReplica(
        await getPrisma().jobReplica.findUnique({
          where: { job_id_worker_id: { job_id: jobID, worker_id: workerID } },
        }),
      );
    },

    async findByRemote(workerID: string, remoteJobID: string): Promise<JobReplica | null> {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        return normalizeJobReplica(
          await mongoCollection(mongo, 'job_replicas').findOne(
            { worker_id: workerID, remote_job_id: remoteJobID },
            { projection: { _id: 0 } },
          ),
        );
      }
      return normalizeJobReplica(
        await getPrisma().jobReplica.findUnique({
          where: { worker_id_remote_job_id: { worker_id: workerID, remote_job_id: remoteJobID } },
        }),
      );
    },

    async upsert(input: JobReplicaCreateInput): Promise<JobReplica> {
      const now = new Date();
      const create = {
        id: input.id || randomUUID(),
        job_id: input.job_id,
        worker_id: input.worker_id,
        remote_job_id: input.remote_job_id,
        role: input.role ?? 'execution',
        last_synced_at: input.last_synced_at == null ? null : parseDate(input.last_synced_at),
        last_error: input.last_error ?? null,
        created_at: now,
        updated_at: now,
      };
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        const update = { ...create };
        delete (update as Partial<typeof update>).id;
        delete (update as Partial<typeof update>).created_at;
        const row = await mongoCollection(mongo, 'job_replicas').findOneAndUpdate(
          { job_id: input.job_id, worker_id: input.worker_id },
          { $set: update, $setOnInsert: { id: create.id, created_at: now } },
          { upsert: true, returnDocument: 'after', projection: { _id: 0 } },
        );
        return normalizeJobReplica(row) as JobReplica;
      }
      const row = await getPrisma().jobReplica.upsert({
        where: { job_id_worker_id: { job_id: input.job_id, worker_id: input.worker_id } },
        create,
        update: {
          remote_job_id: create.remote_job_id,
          role: create.role,
          last_synced_at: create.last_synced_at,
          last_error: create.last_error,
        },
      });
      return normalizeJobReplica(row) as JobReplica;
    },

    async update(id: string, data: JobReplicaUpdateInput): Promise<JobReplica> {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        const row = await mongoCollection(mongo, 'job_replicas').findOneAndUpdate(
          { id },
          { $set: { ...data, updated_at: new Date() } },
          { returnDocument: 'after', projection: { _id: 0 } },
        );
        const replica = normalizeJobReplica(row);
        if (!replica) throw new Error(`Job replica not found: ${id}`);
        return replica;
      }
      return normalizeJobReplica(await getPrisma().jobReplica.update({ where: { id }, data })) as JobReplica;
    },

    async deleteByJob(jobID: string): Promise<number> {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        return (await mongoCollection(mongo, 'job_replicas').deleteMany({ job_id: jobID })).deletedCount;
      }
      return (await getPrisma().jobReplica.deleteMany({ where: { job_id: jobID } })).count;
    },
  },

  jobs: {
    async statusCounts(options: { job_type?: string | null; worker_id?: string } = {}): Promise<Record<string, number>> {
      if (isMongoProvider()) {
        const filter: Document = {};
        if (options.job_type) filter.job_type = options.job_type;
        if (options.worker_id) filter.worker_id = options.worker_id;
        for (const key of ['project_id', 'projectID', 'projectId', 'remote_project_id']) filter[key] = { $in: [null, ''] };
        const rows = await (await getMongoDb()).collection('jobs').aggregate<{ _id: string; count: number }>([
          { $match: filter }, { $group: { _id: '$status', count: { $sum: 1 } } },
        ]).toArray();
        return Object.fromEntries(rows.map(row => [row._id, row.count]));
      }
      const rows = await getPrisma().job.groupBy({ by: ['status'],
        where: { ...(options.job_type ? { job_type: options.job_type } : {}),
          ...(options.worker_id ? { worker_id: options.worker_id } : {}) }, _count: { _all: true } });
      return Object.fromEntries(rows.map(row => [row.status, row._count._all]));
    },
    async updateIf(id: string, expected: { attempt_id: string | null; status?: string | string[]; updated_at?: Date | string }, data: JobUpdateInput): Promise<Job | null> {
      if (isMongoProvider()) {
        const filter: Document = { id, attempt_id: expected.attempt_id };
        if (expected.status) filter.status = Array.isArray(expected.status) ? { $in: expected.status } : expected.status;
        if (expected.updated_at) filter.updated_at = new Date(expected.updated_at);
        return normalizeJob(await (await getMongoDb()).collection('jobs').findOneAndUpdate(filter, { $set: { ...data, updated_at: new Date() } }, { returnDocument: 'after' }));
      }
      const where: Prisma.JobWhereInput = { id, attempt_id: expected.attempt_id,
        ...(expected.status ? { status: Array.isArray(expected.status) ? { in: expected.status } : expected.status } : {}),
        ...(expected.updated_at ? { updated_at: new Date(expected.updated_at) } : {}) };
      return getPrisma().$transaction(async transaction => {
        if ((await transaction.job.updateMany({ where, data })).count !== 1) return null;
        return transaction.job.findUnique({ where: { id } });
      });
    },
    async findById(id: string): Promise<Job | null> {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        const row = await mongoCollection(mongo, 'jobs').findOne({ id }, { projection: { _id: 0 } });
        return normalizeJob(row);
      }
      return getPrisma().job.findUnique({ where: { id } });
    },

    async findByName(name: string): Promise<Job | null> {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        const row = await mongoCollection(mongo, 'jobs').findOne({ name }, { projection: { _id: 0 } });
        return normalizeJob(row);
      }
      return getPrisma().job.findFirst({ where: { name } });
    },

    async findLatestByRef(jobRef: string, jobType?: string | null): Promise<Job | null> {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        const filter: Document = { job_ref: jobRef };
        if (jobType) filter.job_type = jobType;
        const row = await mongoCollection(mongo, 'jobs')
          .find(filter, { projection: { _id: 0 } })
          .sort({ updated_at: -1 })
          .limit(1)
          .next();
        return normalizeJob(row);
      }
      const where: Prisma.JobWhereInput = { job_ref: jobRef, ...(jobType ? { job_type: jobType } : {}) };
      return getPrisma().job.findFirst({
        where,
        orderBy: { updated_at: 'desc' },
      });
    },

    async list(
      options: {
        job_type?: string | null;
        ids?: string[];
        status?: string | string[];
        gpu_ids?: string;
        worker_id?: string;
        order?: 'created_desc' | 'queue_asc';
        limit?: number;
        before?: { created_at: string; id: string };
      } = {},
    ) {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        const filter: Document = {};
        if (options.ids) filter.id = { $in: options.ids };
        if (options.job_type) filter.job_type = options.job_type;
        if (options.gpu_ids) filter.gpu_ids = options.gpu_ids;
        if (options.worker_id) filter.worker_id = options.worker_id;
        if (Array.isArray(options.status)) filter.status = { $in: options.status };
        else if (options.status) filter.status = options.status;
        if (options.before) filter.$or = [{ created_at: { $lt: new Date(options.before.created_at) } }, { created_at: new Date(options.before.created_at), id: { $lt: options.before.id } }];
        const sort: Record<string, 1 | -1> = options.order === 'queue_asc' ? { queue_position: 1, id: 1 } : { created_at: -1, id: -1 };
        const rows = await mongoCollection(mongo, 'jobs')
          .find(filter, { projection: { _id: 0 } })
          .sort(sort)
          .limit(options.limit ? Math.max(1, Math.min(501, Math.floor(options.limit))) : 0)
          .toArray();
        return rows.map(normalizeJob).filter(Boolean) as Job[];
      }

      const where: Prisma.JobWhereInput = {};
      if (options.ids) where.id = { in: options.ids };
      if (options.job_type) where.job_type = options.job_type;
      if (options.gpu_ids) where.gpu_ids = options.gpu_ids;
      if (options.worker_id) where.worker_id = options.worker_id;
      if (Array.isArray(options.status)) where.status = { in: options.status };
      else if (options.status) where.status = options.status;
      if (options.before) where.OR = [{ created_at: { lt: new Date(options.before.created_at) } }, { created_at: new Date(options.before.created_at), id: { lt: options.before.id } }];
      return getPrisma().job.findMany({
        where: Object.keys(where).length > 0 ? where : undefined,
        orderBy: options.order === 'queue_asc' ? [{ queue_position: 'asc' }, { id: 'asc' }] : [{ created_at: 'desc' }, { id: 'desc' }],
        take: options.limit ? Math.max(1, Math.min(501, Math.floor(options.limit))) : undefined,
      });
    },

    async findFirst(
      options: { status?: string | string[]; gpu_ids?: string; worker_id?: string; order?: 'queue_asc' } = {},
    ) {
      const rows = await db.jobs.list({ ...options, limit: 1 });
      return rows[0] ?? null;
    },

    async findByRemoteId(workerId: string, remoteJobId: string): Promise<Job | null> {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        const row = await mongoCollection(mongo, 'jobs').findOne(
          { worker_id: workerId, remote_job_id: remoteJobId },
          { projection: { _id: 0 } },
        );
        return normalizeJob(row);
      }
      return getPrisma().job.findFirst({
        where: { worker_id: workerId, remote_job_id: remoteJobId },
      });
    },

    async maxQueuePosition() {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        const row = await mongoCollection(mongo, 'jobs')
          .find({}, { projection: { _id: 0, queue_position: 1 } })
          .sort({ queue_position: -1 })
          .limit(1)
          .next();
        return Number(row?.queue_position ?? 0);
      }

      const highestQueuePosition = await getPrisma().job.aggregate({
        _max: { queue_position: true },
      });
      return highestQueuePosition._max.queue_position || 0;
    },

    async create(input: JobCreateInput): Promise<Job> {
      input = { ...input, id: input.id || randomUUID() };
      // Existing/imported folders supply their actual key; new outputs get a portable identity.
      input.storage_key = input.storage_key ?? `job-${input.id}`;
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        const now = new Date();
        const job = normalizeJob({
          id: input.id || randomUUID(),
          name: input.name,
          worker_id: input.worker_id ?? 'local',
          remote_job_id: input.remote_job_id ?? null,
          remote_sync_at: input.remote_sync_at ?? null,
          remote_error: input.remote_error ?? null,
          gpu_ids: input.gpu_ids,
          storage_key: input.storage_key ?? input.name,
          attempt_id: input.attempt_id ?? null,
          process_started_at: input.process_started_at ?? null,
          job_config: input.job_config,
          created_at: now,
          updated_at: now,
          status: input.status ?? 'stopped',
          stop: input.stop ?? false,
          return_to_queue: input.return_to_queue ?? false,
          step: input.step ?? 0,
          info: input.info ?? '',
          speed_string: input.speed_string ?? '',
          queue_position: input.queue_position ?? 0,
          pid: input.pid ?? null,
          job_type: input.job_type ?? 'train',
          job_ref: input.job_ref ?? null,
          save_now: input.save_now ?? false,
          sample_now: input.sample_now ?? false,
        }) as Job;

        try {
          await mongoCollection(mongo, 'jobs').insertOne(job);
        } catch (error) {
          duplicateKeyToUniqueError(error);
        }
        return job;
      }

      return getPrisma().job.create({ data: { ...input, storage_key: input.storage_key ?? input.name } });
    },

    async update(id: string, data: JobUpdateInput): Promise<Job> {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        try {
          const result = await mongoCollection(mongo, 'jobs').findOneAndUpdate(
            { id },
            {
              $set: {
                ...data,
                updated_at: new Date(),
              },
            },
            { returnDocument: 'after', projection: { _id: 0 } },
          );
          const job = normalizeJob(result);
          if (!job) throw new Error(`Job not found: ${id}`);
          return job;
        } catch (error) {
          duplicateKeyToUniqueError(error);
        }
      }

      return getPrisma().job.update({ where: { id }, data });
    },

    async delete(id: string, expected?: { attempt_id: string | null; status: string }): Promise<Job | null> {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        const result = await mongoCollection(mongo, 'jobs').findOneAndDelete({ id, ...expected }, { projection: { _id: 0 } });
        return normalizeJob(result);
      }
      return getPrisma().job.delete({ where: { id, ...expected } });
    },
  },

  queues: {
    async list(order: 'id' | 'gpu_ids' = 'id', options: { worker_id?: string } = {}): Promise<Queue[]> {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        const filter: Document = {};
        if (options.worker_id) filter.worker_id = options.worker_id;
        const rows = await mongoCollection(mongo, 'queues')
          .find(filter, { projection: { _id: 0 } })
          .sort({ [order]: 1 })
          .toArray();
        return rows.map(normalizeQueue).filter(Boolean) as Queue[];
      }
      return getPrisma().queue.findMany({
        where: options.worker_id ? { worker_id: options.worker_id } : undefined,
        orderBy: { [order]: 'asc' },
      });
    },

    async findByGpuIds(gpuIds: string, workerId = 'local'): Promise<Queue | null> {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        const row = await mongoCollection(mongo, 'queues').findOne(
          { worker_id: workerId, gpu_ids: gpuIds },
          { projection: { _id: 0 } },
        );
        return normalizeQueue(row);
      }
      return getPrisma().queue.findUnique({ where: { worker_id_gpu_ids: { worker_id: workerId, gpu_ids: gpuIds } } });
    },

    async create(input: QueueCreateInput): Promise<Queue> {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        const queues = mongoCollection(mongo, 'queues');
        const queue = normalizeQueue({
          id: input.id ?? (await nextMongoQueueId(queues)),
          worker_id: input.worker_id ?? 'local',
          gpu_ids: input.gpu_ids,
          is_running: input.is_running ?? false,
        }) as Queue;
        try {
          await queues.insertOne(queue);
        } catch (error) {
          duplicateKeyToUniqueError(error);
        }
        return queue;
      }
      return getPrisma().queue.create({ data: input });
    },

    async upsert(input: QueueCreateInput): Promise<Queue> {
      const workerId = input.worker_id ?? 'local';
      const isRunning = input.is_running ?? false;
      if (isMongoProvider()) {
        const existing = await this.findByGpuIds(input.gpu_ids, workerId);
        if (existing) {
          return this.update(existing.id, { is_running: isRunning });
        }
        try {
          return await this.create({ ...input, worker_id: workerId, is_running: isRunning });
        } catch {
          const raced = await this.findByGpuIds(input.gpu_ids, workerId);
          if (raced) return this.update(raced.id, { is_running: isRunning });
          throw new Error(`Failed to upsert queue ${workerId}:${input.gpu_ids}`);
        }
      }
      return getPrisma().queue.upsert({
        where: { worker_id_gpu_ids: { worker_id: workerId, gpu_ids: input.gpu_ids } },
        create: { worker_id: workerId, gpu_ids: input.gpu_ids, is_running: isRunning },
        update: { is_running: isRunning },
      });
    },

    async update(id: number, data: QueueUpdateInput): Promise<Queue> {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        const result = await mongoCollection(mongo, 'queues').findOneAndUpdate(
          { id },
          { $set: data },
          { returnDocument: 'after', projection: { _id: 0 } },
        );
        const queue = normalizeQueue(result);
        if (!queue) throw new Error(`Queue not found: ${id}`);
        return queue;
      }
      return getPrisma().queue.update({ where: { id }, data });
    },

    async deleteMany(options: { worker_id?: string } = {}): Promise<number> {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        const filter: Document = {};
        if (options.worker_id) filter.worker_id = options.worker_id;
        const result = await mongoCollection(mongo, 'queues').deleteMany(filter);
        return result.deletedCount ?? 0;
      }
      const result = await getPrisma().queue.deleteMany({
        where: options.worker_id ? { worker_id: options.worker_id } : undefined,
      });
      return result.count;
    },
  },

  workerNodes: {
    async list(options: { enabled?: boolean } = {}): Promise<WorkerNodeRecord[]> {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        const filter: Document = {};
        if (typeof options.enabled === 'boolean') filter.enabled = options.enabled;
        const rows = await mongoCollection(mongo, 'worker_nodes')
          .find(filter, { projection: { _id: 0 } })
          .sort({ name: 1 })
          .toArray();
        return rows.map(normalizeWorkerNode).filter(Boolean) as WorkerNodeRecord[];
      }
      return getPrisma().workerNode.findMany({
        where: typeof options.enabled === 'boolean' ? { enabled: options.enabled } : undefined,
        orderBy: { name: 'asc' },
      }) as Promise<WorkerNodeRecord[]>;
    },

    async findById(id: string): Promise<WorkerNodeRecord | null> {
      if (id === 'local') return null;
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        const row = await mongoCollection(mongo, 'worker_nodes').findOne({ id }, { projection: { _id: 0 } });
        return normalizeWorkerNode(row);
      }
      return getPrisma().workerNode.findUnique({ where: { id } }) as Promise<WorkerNodeRecord | null>;
    },

    async create(input: WorkerNodeCreateInput): Promise<WorkerNodeRecord> {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        const now = new Date();
        const worker = normalizeWorkerNode({
          id: input.id || randomUUID(),
          name: input.name,
          base_url: input.base_url,
          api_token: input.api_token,
          enabled: input.enabled ?? true,
          offline_bypass_enabled: input.offline_bypass_enabled ?? false,
          last_status: input.last_status ?? 'unknown',
          last_error: input.last_error ?? null,
          last_checked_at: input.last_checked_at ?? null,
          capabilities: input.capabilities ?? '{}',
          gpus: input.gpus ?? '[]',
          created_at: now,
          updated_at: now,
        }) as WorkerNodeRecord;
        try {
          await mongoCollection(mongo, 'worker_nodes').insertOne(worker);
        } catch (error) {
          duplicateKeyToUniqueError(error);
        }
        return worker;
      }
      return getPrisma().workerNode.create({ data: input }) as Promise<WorkerNodeRecord>;
    },

    async update(id: string, data: WorkerNodeUpdateInput): Promise<WorkerNodeRecord> {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        try {
          const result = await mongoCollection(mongo, 'worker_nodes').findOneAndUpdate(
            { id },
            { $set: { ...data, updated_at: new Date() } },
            { returnDocument: 'after', projection: { _id: 0 } },
          );
          const worker = normalizeWorkerNode(result);
          if (!worker) throw new Error(`Worker node not found: ${id}`);
          return worker;
        } catch (error) {
          duplicateKeyToUniqueError(error);
        }
      }
      return getPrisma().workerNode.update({ where: { id }, data }) as Promise<WorkerNodeRecord>;
    },

    async delete(id: string): Promise<WorkerNodeRecord | null> {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        const result = await mongoCollection(mongo, 'worker_nodes').findOneAndDelete(
          { id },
          { projection: { _id: 0 } },
        );
        return normalizeWorkerNode(result);
      }
      try {
        return (await getPrisma().workerNode.delete({ where: { id } })) as WorkerNodeRecord;
      } catch (error: any) {
        if (error?.code === 'P2025') return null;
        throw error;
      }
    },
  },

  metrics: {
    async getLossLog(
      jobID: string,
      logPath: string,
      options: { key: string; limit: number; sinceStep: number | null; stride: number },
    ): Promise<LossLogResult> {
      if (isMongoProvider()) {
        return readMongoLossLog(jobID, options.key, options.limit, options.sinceStep, options.stride);
      }
      return readSqliteLossLog(logPath, options.key, options.limit, options.sinceStep, options.stride);
    },

    async getMetrics(
      jobID: string,
      logPath: string,
      options: {
        keys: string[];
        maxPoints: number;
        sinceStep: number | null;
        sinceSteps?: Record<string, number | null>;
      },
    ): Promise<MetricsResult> {
      if (isMongoProvider()) {
        return readMongoMetrics(jobID, options);
      }
      return readSqliteMetrics(logPath, options);
    },

    async deleteLossRange(jobID: string, logPath: string, minStep: number, maxStep: number): Promise<void> {
      if (isMongoProvider()) {
        const mongo = await getMongoDb();
        const metrics = mongoCollection(mongo, 'metrics');
        const metricKeys = mongoCollection(mongo, 'metric_keys');
        await metrics.deleteMany({ job_id: jobID, step: { $gte: minStep, $lte: maxStep } });
        const keys = await metrics.distinct('key', { job_id: jobID });
        await metricKeys.deleteMany({ job_id: jobID, key: { $nin: keys } });
        for (const key of keys) {
          const [first, last] = await Promise.all([
            metrics.find({ job_id: jobID, key }).sort({ step: 1 }).limit(1).next(),
            metrics.find({ job_id: jobID, key }).sort({ step: -1 }).limit(1).next(),
          ]);
          await metricKeys.updateOne(
            { job_id: jobID, key },
            { $set: { first_seen_step: Number(first?.step), last_seen_step: Number(last?.step) } },
          );
        }
        return;
      }

      if (!(await pathExists(logPath))) throw new Error('No loss log for this job');
      const sqlite = openSqliteDb(logPath);
      try {
        await sqliteRun(sqlite, 'BEGIN');
        try {
          await sqliteRun(sqlite, 'DELETE FROM metrics WHERE step >= ? AND step <= ?', [minStep, maxStep]);
          await sqliteRun(sqlite, 'DELETE FROM steps WHERE step >= ? AND step <= ?', [minStep, maxStep]);
          await sqliteRun(
            sqlite,
            'DELETE FROM metric_keys WHERE NOT EXISTS (SELECT 1 FROM metrics WHERE metrics.key = metric_keys.key)',
          );
          await sqliteRun(
            sqlite,
            `UPDATE metric_keys SET
              first_seen_step = (SELECT MIN(step) FROM metrics WHERE metrics.key = metric_keys.key),
              last_seen_step = (SELECT MAX(step) FROM metrics WHERE metrics.key = metric_keys.key)`,
          );
          await sqliteRun(sqlite, 'COMMIT');
        } catch (error) {
          await sqliteRun(sqlite, 'ROLLBACK').catch(() => undefined);
          throw error;
        }
      } finally {
        await closeSqliteDb(sqlite);
      }
    },

    async deleteForJob(jobID: string): Promise<void> {
      if (!isMongoProvider()) {
        return;
      }

      const mongo = await getMongoDb();
      await Promise.all([
        mongoCollection(mongo, 'metrics').deleteMany({ job_id: jobID }),
        mongoCollection(mongo, 'metric_keys').deleteMany({ job_id: jobID }),
      ]);
    },
  },

  async prepare() {
    if (isMongoProvider()) {
      await ensureMongoIndexes();
    }
  },
};

export async function disconnectDb() {
  if (globalThis.__aitkPrismaClient) {
    await globalThis.__aitkPrismaClient.$disconnect();
    globalThis.__aitkPrismaClient = undefined;
  }

  if (globalThis.__aitkMongoClientPromise) {
    const client = await globalThis.__aitkMongoClientPromise;
    await client.close();
    globalThis.__aitkMongoClientPromise = undefined;
  }
}
