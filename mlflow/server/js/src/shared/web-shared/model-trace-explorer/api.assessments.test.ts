import { beforeEach, describe, expect, it, jest } from '@jest/globals';

import { deleteAssessment, TracesServiceV4, updateAssessment } from './api';
import { fetchAPI } from './ModelTraceExplorer.request.utils';

jest.mock('./ModelTraceExplorer.request.utils', () => ({ fetchAPI: jest.fn(), getAjaxUrl: (url: string) => url }));
const fetchMock = jest.mocked(fetchAPI);

const payload = { assessment: { rationale: 'ok' }, update_mask: 'rationale' };
const requests = [
  [
    'v3 delete',
    (assessmentId: string) => deleteAssessment({ traceId: 'tr-1', assessmentId }),
    'ajax-api/3.0/mlflow/traces/tr-1/assessments/',
  ],
  [
    'v3 update',
    (assessmentId: string) => updateAssessment({ traceId: 'tr-1', assessmentId, payload }),
    'ajax-api/3.0/mlflow/traces/tr-1/assessments/',
  ],
  [
    'v4 delete',
    (assessmentId: string) => TracesServiceV4.deleteAssessmentV4({ traceId: 'tr-1', assessmentId, traceLocation: '1' }),
    'ajax-api/4.0/mlflow/traces/1/tr-1/assessments/',
  ],
  [
    'v4 update',
    (assessmentId: string) =>
      TracesServiceV4.updateAssessmentV4({ traceId: 'tr-1', assessmentId, payload, traceLocation: '1' }),
    'ajax-api/4.0/mlflow/traces/1/tr-1/assessments/',
  ],
] as const;

describe('assessment API paths', () => {
  beforeEach(() => {
    fetchMock.mockReset().mockResolvedValue({});
  });

  it.each(requests)('leaves generated assessment IDs unchanged (%s)', async (_name, request, prefix) => {
    await request('a-0123456789abcdef');
    expect(String(fetchMock.mock.calls[0][0]).split('?')[0]).toBe(`${prefix}a-0123456789abcdef`);
  });

  it.each(requests)('encodes the assessment ID as one path segment (%s)', async (_name, request, prefix) => {
    await request('a-1?x=1#y %');
    expect(String(fetchMock.mock.calls[0][0]).split('?')[0]).toBe(`${prefix}a-1%3Fx%3D1%23y%20%25`);
  });

  it.each(
    requests.flatMap(([name, request]) =>
      ['../../../workspaces/other', 'a-1/other', '.', '..'].map((id) => [name, id, request] as const),
    ),
  )('rejects an assessment ID that would change the endpoint (%s, %s)', async (_name, assessmentId, request) => {
    await expect(request(assessmentId)).rejects.toThrow('Invalid assessment ID');
    expect(fetchMock).not.toHaveBeenCalled();
  });
});
