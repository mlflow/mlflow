import { describe, expect, test } from '@jest/globals';
import { act, renderHook } from '@testing-library/react';
import type { ReactNode } from 'react';
import { MOCK_ASSESSMENT } from '../ModelTraceExplorer.test-utils';
import { AssessmentSchemaContextProvider, useAssessmentSchemas } from './AssessmentSchemaContext';

const renderSchemas = (experimentId: string) =>
  renderHook(useAssessmentSchemas, {
    wrapper: ({ children }: { children: ReactNode }) => (
      <AssessmentSchemaContextProvider experimentId={experimentId} assessments={[]}>
        {children}
      </AssessmentSchemaContextProvider>
    ),
  });

describe('AssessmentSchemaContextProvider', () => {
  test('remembers newly created feedback across mounts and scopes it to the owning experiment', () => {
    const first = renderSchemas('exp-1');
    act(() =>
      first.result.current.recordRecentFeedback?.({
        ...MOCK_ASSESSMENT,
        source: { source_type: 'HUMAN', source_id: 'Avery Chen' },
      }),
    );
    first.unmount();

    expect(renderSchemas('exp-2').result.current.recentFeedbackSchemas).toEqual([]);
    expect(renderSchemas('exp-1').result.current.recentFeedbackSchemas).toEqual([
      { name: 'Relevance', assessmentType: 'feedback', dataType: 'string' },
    ]);
  });
});
