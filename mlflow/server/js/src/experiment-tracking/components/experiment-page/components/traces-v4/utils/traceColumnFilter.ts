import { isExpectationAssessment, type ModelTraceInfoV3 } from '@databricks/web-shared/model-trace-explorer';
import { assessmentNameFromColumnId, isAssessmentColumnId, pickCellAssessment } from './assessmentColumns';
import { METADATA_COLUMN_PREFIX, TAG_COLUMN_PREFIX } from './customColumns';

const SCALAR_FILTER_COLUMNS = new Set([
  'trace_name',
  'duration',
  'state',
  'user',
  'session',
  'source',
  'input',
  'output',
]);

export const getTraceColumnFilter = (
  columnId: string,
  traces: ModelTraceInfoV3[],
): { field: string; key?: string } | undefined => {
  if (SCALAR_FILTER_COLUMNS.has(columnId)) return { field: columnId };
  if (columnId === 'tags') return { field: 'tag' };
  if (columnId === 'metadata') return { field: 'metadata' };
  if (columnId.startsWith(TAG_COLUMN_PREFIX)) return { field: 'tag', key: columnId.slice(TAG_COLUMN_PREFIX.length) };
  if (columnId.startsWith(METADATA_COLUMN_PREFIX)) {
    return { field: 'metadata', key: columnId.slice(METADATA_COLUMN_PREFIX.length) };
  }
  if (isAssessmentColumnId(columnId)) {
    const key = assessmentNameFromColumnId(columnId);
    let hasExpectation = false;
    for (const trace of traces) {
      const assessment = pickCellAssessment(trace, key);
      if (!assessment) continue;
      if (!isExpectationAssessment(assessment)) return { field: 'assessment', key };
      hasExpectation = true;
    }
    return hasExpectation ? { field: 'expectation', key } : undefined;
  }
  return undefined;
};
