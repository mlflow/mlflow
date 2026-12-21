import React from 'react';
import { Empty, Spacer, GavelIcon, Typography } from '@databricks/design-system';
import { FormattedMessage } from '@databricks/i18n';

const getScorersDocUrl = () => {
  return 'https://mlflow.org/docs/latest/genai/eval-monitor/scorers/';
};

const ScorerEmptyStateRenderer = ({ action }: { action: React.ReactNode }) => {
  return (
    <div
      css={{
        display: 'flex',
        flexDirection: 'column',
        height: '100%',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 'var(--db-space-6)',
      }}
    >
      <Empty
        image={<GavelIcon css={{ fontSize: 48, color: 'var(--db-text-subtle)' }} />}
        title={
          <FormattedMessage
            defaultMessage="Add a judge to your experiment to measure your GenAI app quality"
            description="Title for the empty state when no judges exist"
          />
        }
        description={
          <div css={{ maxWidth: 600, textAlign: 'center' }}>
            <Spacer size="sm" />
            <FormattedMessage
              defaultMessage="Choose from a selection of built-in LLM judges or create your own custom code based judge. {learnMore}"
              description="Description for the empty state when no judges exist"
              values={{
                learnMore: (
                  <Typography.Link
                    componentId="codegen_no_dynamic_mlflow_web_js_src_experiment_tracking_pages_experiment_scorers_scoreremptystaterenderer_59"
                    href={getScorersDocUrl()}
                    openInNewTab
                  >
                    <FormattedMessage
                      defaultMessage="Learn more"
                      description="Link text for production monitoring documentation"
                    />
                  </Typography.Link>
                ),
              }}
            />
          </div>
        }
        button={action}
      />
    </div>
  );
};

export default ScorerEmptyStateRenderer;
