export type SortDirection = 'asc' | 'desc';
export type SortValue = string | number | null | undefined;
export type TableSort = { key: string; direction: SortDirection };

export function sortRows<T>(rows: readonly T[], key: (row: T) => SortValue, direction: SortDirection): T[] {
  const empty = (value: SortValue) => value === null || value === undefined ||
    (typeof value === 'number' && !Number.isFinite(value));
  const sign = direction === 'asc' ? 1 : -1;
  return rows.map(row => ({ row, value: key(row) })).sort((a, b) => {
    if (empty(a.value) || empty(b.value)) return Number(empty(a.value)) - Number(empty(b.value));
    const cmp = typeof a.value === 'number' && typeof b.value === 'number'
      ? a.value - b.value : String(a.value).localeCompare(String(b.value), undefined, { numeric: true, sensitivity: 'base' });
    return sign * cmp;
  }).map(({ row }) => row);
}

export function nextTableSort(current: TableSort | null, key: string, first: SortDirection = 'asc'): TableSort | null {
  if (current?.key !== key) return { key, direction: first };
  if (current.direction === first) return { key, direction: first === 'asc' ? 'desc' : 'asc' };
  return null;
}

export function formatJobBytes(bytes: number): string {
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) { value /= 1024; unit++; }
  return `${unit === 0 ? value : value.toFixed(1)} ${units[unit]}`;
}

export function formatJobAge(date: Date, now = new Date()): string {
  if (!Number.isFinite(date.getTime())) return '—';
  let months = (now.getFullYear() - date.getFullYear()) * 12 + now.getMonth() - date.getMonth();
  if (now.getDate() < date.getDate()) months--;
  if (months >= 12) return `${Math.floor(months / 12)}y`;
  if (months >= 1) return `${months}mo`;
  const day = (d: Date) => Date.UTC(d.getFullYear(), d.getMonth(), d.getDate()) / 86_400_000;
  return `${Math.max(day(now) - day(date), 0)}d`;
}
