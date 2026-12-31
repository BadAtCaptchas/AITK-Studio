import Loading from './Loading';
import classNames from 'classnames';
import { PageNotice } from '@/components/OperatorPrimitives';
import { useMemo, useState } from 'react';
import type React from 'react';
import { ArrowDown, ArrowUp, ChevronsUpDown } from 'lucide-react';
import { nextTableSort, sortRows, type TableSort, type SortValue, type SortDirection } from '@/utils/tableSort';

export interface TableColumn {
  title: string;
  key: string;
  render?: (row: any) => React.ReactNode;
  className?: string;
  sortValue?: (row: any) => SortValue;
  firstSortDirection?: SortDirection;
}

interface TableRow {
  [key: string]: any;
}

interface TableProps {
  columns: TableColumn[];
  rows: TableRow[];
  isLoading: boolean;
  theadClassName?: string;
  onRefresh: () => void;
  emptyTitle?: string;
  emptyDescription?: string;
  errorMessage?: string | null;
  sortable?: boolean;
  defaultSort?: TableSort | null;
}

export default function UniversalTable({
  columns,
  rows,
  isLoading,
  theadClassName = 'text-gray-400',
  onRefresh = () => {},
  emptyTitle = 'No rows',
  emptyDescription = 'There is nothing to display for the current view.',
  errorMessage = null,
  sortable = false,
  defaultSort = null,
}: TableProps) {
  const [userSort, setUserSort] = useState<TableSort | null>(null);
  const selected = sortable ? (userSort ?? defaultSort) : null;
  const sort = columns.some(column => column.key === selected?.key && column.sortValue) ? selected : null;
  const sortedRows = useMemo(() => {
    const key = columns.find(column => column.key === sort?.key)?.sortValue;
    return sort && key ? sortRows(rows, key, sort.direction) : rows;
  }, [rows, columns, sort]);
  return (
    <div className="w-full overflow-hidden rounded-lg border border-gray-800 bg-gray-950/40">
      {isLoading ? (
        <div className="flex justify-center p-6">
          <Loading />
        </div>
      ) : errorMessage ? (
        <div className="p-3">
          <PageNotice
            tone="danger"
            title="Could not load table data"
            action={
              <button onClick={() => onRefresh()} className="operator-button py-1 text-xs">
                Retry
              </button>
            }
          >
            {errorMessage}
          </PageNotice>
        </div>
      ) : rows.length === 0 ? (
        <div className="p-3">
          <PageNotice
            tone="neutral"
            title={emptyTitle}
            action={
              <button onClick={() => onRefresh()} className="operator-button py-1 text-xs">
                Refresh
              </button>
            }
          >
            {emptyDescription}
          </PageNotice>
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full min-w-[760px] text-left text-sm text-gray-300">
            <thead className={classNames('border-b border-gray-800 bg-gray-900 text-xs uppercase', theadClassName)}>
              <tr>
                {columns.map(column => {
                  const direction = sort?.key === column.key ? sort.direction : null;
                  const Icon = direction === 'asc' ? ArrowUp : direction === 'desc' ? ArrowDown : ChevronsUpDown;
                  return (
                    <th key={column.key} className="px-4 py-3 font-medium tracking-wide"
                        aria-sort={sortable && column.sortValue ? direction === 'asc' ? 'ascending' : direction === 'desc' ? 'descending' : 'none' : undefined}>
                      {sortable && column.sortValue ? (
                        <button type="button" className="flex items-center gap-1 uppercase whitespace-nowrap hover:text-white"
                          onClick={() => setUserSort(nextTableSort(sort, column.key, column.firstSortDirection))}>
                          {column.title}<Icon className="h-3 w-3" aria-hidden="true" />
                        </button>
                      ) : column.title}
                    </th>
                  );
                })}
              </tr>
            </thead>
            <tbody>
              {sortedRows?.map((row, index) => {
                const rowClass = index % 2 === 0 ? 'bg-gray-950/20' : 'bg-gray-900/35';

                return (
                  <tr
                    key={row.id ?? index}
                    className={`${rowClass} border-b border-gray-800 last:border-b-0 hover:bg-gray-800/70`}
                  >
                    {columns.map(column => (
                      <td key={column.key} className={classNames('px-4 py-3 align-middle', column.className)}>
                        {column.render ? column.render(row) : row[column.key]}
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
