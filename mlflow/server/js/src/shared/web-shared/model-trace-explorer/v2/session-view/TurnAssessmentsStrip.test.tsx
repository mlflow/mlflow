import { describe, it, expect } from '@jest/globals';
import { screen } from '@testing-library/react';
import { render } from '@databricks/web-shared/test-utils/render';

import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';

import { TurnAssessmentsStrip, classifyAssessmentVerdict } from './TurnAssessmentsStrip';
import { TraceAssessmentHoverContent } from '../../assessments-pane/TraceAssessmentHoverContent';
import type { Assessment, ModelTrace } from '../ModelTrace.types';

const feedback = (name: string, value: unknown, extra: Partial<Assessment> = {}): Assessment =>
  ({
    assessment_id: `id-${name}`,
    assessment_name: name,
    trace_id: 'trace-1',
    source: { source_type: 'LLM_JUDGE', source_id: 'judge-1' },
    create_time: '2025-04-19T09:04:07.875Z',
    last_update_time: '2025-04-19T09:04:07.875Z',
    feedback: { value },
    rationale: 'Because **reasons**',
    ...extra,
  }) as Assessment;

const makeTrace = (assessments: Assessment[]): ModelTrace =>
  ({
    data: { spans: [] },
    info: {
      trace_id: 'trace-1',
      request_time: '2025-04-19T09:04:07.875Z',
      state: 'OK',
      tags: {},
      trace_location: { type: 'MLFLOW_EXPERIMENT', mlflow_experiment: { experiment_id: 'exp-1' } },
      assessments,
    },
  }) as ModelTrace;

const wrap = (node: JSX.Element) =>
  render(
    <IntlProvider locale="en">
      <DesignSystemProvider>{node}</DesignSystemProvider>
    </IntlProvider>,
  );

describe('TurnAssessmentsStrip', () => {
  it('classifies verdicts', () => {
    expect(classifyAssessmentVerdict(feedback('a', 'pass'))).toBe('pass');
    expect(classifyAssessmentVerdict(feedback('a', 'thumbs_down'))).toBe('fail');
    expect(classifyAssessmentVerdict(feedback('a', 0.4))).toBe('neutral');
    expect(
      classifyAssessmentVerdict(
        feedback('a', 'pass', { feedback: { value: 'pass', error: { error_code: 'x' } } } as any),
      ),
    ).toBe('fail');
    expect(classifyAssessmentVerdict({ ...feedback('a', 'pass'), expectation: { value: 'pass' } } as any)).toBe(
      'neutral',
    );
  });

  it('renders tags, failures first, and skips session-level assessments', () => {
    const session = feedback('session_score', 'pass', { metadata: { 'mlflow.trace.session': 's1' } });
    wrap(<TurnAssessmentsStrip trace={makeTrace([feedback('ok', 'pass'), feedback('bad', 'fail'), session])} />);
    const verdicts = Array.from(document.querySelectorAll('[data-verdict]')).map((el) =>
      el.getAttribute('data-verdict'),
    );
    expect(verdicts).toEqual(['fail', 'pass']);
    expect(screen.getByText(/bad:/)).toBeInTheDocument();
    expect(screen.queryByText(/session_score/)).not.toBeInTheDocument();
  });

  it('shows rationale and source in the hover content', () => {
    wrap(<TraceAssessmentHoverContent assessment={feedback('ok', 'pass')} />);
    expect(screen.getByText('reasons')).toBeInTheDocument();
    expect(screen.getByText('judge-1')).toBeInTheDocument();
    expect(screen.getByText(/Updated/)).toBeInTheDocument();
  });
});
