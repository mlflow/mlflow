import { describe, expect, it, jest, afterEach } from '@jest/globals';
import { render, screen } from '@testing-library/react';
import { IntlProvider } from 'react-intl';
import { DesignSystemProvider } from '@databricks/design-system';
import { TestRouter, testRoute } from '../../../common/utils/RoutingTestUtils';
import * as FeatureUtils from '../../../common/utils/FeatureUtils';
import type { ModelTraceSpanNode } from './ModelTrace.types';
import { ModelSpanType } from './ModelTrace.types';
import { SpanReplayButton } from './SpanReplayButton';

const renderButton = (type: ModelSpanType) =>
  render(
    <IntlProvider locale="en">
      <DesignSystemProvider>
        <TestRouter
          routes={[
            testRoute(
              <SpanReplayButton
                experimentId="exp-1"
                span={
                  {
                    key: 'deep-span',
                    traceId: 'trace:/special/path',
                    type,
                    start: 0,
                    end: 1,
                    assessments: [],
                  } as ModelTraceSpanNode
                }
              />,
              '/',
            ),
          ]}
        />
      </DesignSystemProvider>
    </IntlProvider>,
  );

describe('SpanReplayButton', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });
  it('links the exact selected span without putting prompt content in the URL', () => {
    jest.spyOn(FeatureUtils, 'isSpanReplayEnabled').mockReturnValue(true);
    renderButton(ModelSpanType.CHAT_MODEL);
    const href = screen.getByRole('link', { name: 'Replay in Playground' }).getAttribute('href');
    expect(href).toContain('replaySpanId=deep-span');
    expect(href).toContain('replayTraceId=trace%3A%2Fspecial%2Fpath');
  });
  it('is absent for non-model spans', () => {
    jest.spyOn(FeatureUtils, 'isSpanReplayEnabled').mockReturnValue(true);
    renderButton(ModelSpanType.TOOL);
    expect(screen.queryByRole('link')).not.toBeInTheDocument();
  });
  it('is absent when the server flag is off', () => {
    jest.spyOn(FeatureUtils, 'isSpanReplayEnabled').mockReturnValue(false);
    renderButton(ModelSpanType.CHAT_MODEL);
    expect(screen.queryByRole('link')).not.toBeInTheDocument();
  });
});
