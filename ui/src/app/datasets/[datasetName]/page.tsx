'use client';

import { useParams } from 'react-router-dom';
import DatasetEditorPage from '@/components/DatasetEditorPage';
import { useSearchParams } from '@/navigation';

export default function DatasetPage() {
  const { datasetName = '' } = useParams<'datasetName'>();
  const searchParams = useSearchParams();
  const workerID = searchParams.get('worker_id') || 'local';
  return <DatasetEditorPage key={`${workerID}:${datasetName}`} datasetName={datasetName} />;
}
