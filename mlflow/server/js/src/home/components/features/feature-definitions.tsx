import {
  BeakerIcon,
  CloudModelIcon,
  ForkHorizontalIcon,
  LinkIcon,
  ModelsIcon,
  NotebookIcon,
} from '@databricks/design-system';
import { FormattedMessage } from 'react-intl';
import type { ComponentType, ReactNode } from 'react';

export interface FeatureDefinition {
  id: string;
  icon: ComponentType<{ className?: string; css?: any }>;
  title: ReactNode;
  summary: ReactNode;
  docsLink: string;
  componentId: string;
}

export const featureDefinitions: FeatureDefinition[] = [
  {
    id: 'tracing',
    icon: ForkHorizontalIcon,
    title: <FormattedMessage defaultMessage="Tracing" description="Feature card title for tracing" />,
    summary: (
      <FormattedMessage
        defaultMessage="Capture and debug LLM interactions and agent workflows."
        description="Feature card summary for tracing"
      />
    ),
    docsLink: 'https://mlflow.org/docs/latest/llms/tracing/index.html',
    componentId: 'mlflow.home.feature_card.tracing',
  },
  {
    id: 'tracking-mcp',
    icon: LinkIcon,
    title: (
      <FormattedMessage
        defaultMessage="Connect via MCP"
        description="Home card for connecting to the tracking server using MCP"
      />
    ),
    summary: (
      <FormattedMessage
        defaultMessage="Use this tracking server from VS Code or another MCP client."
        description="Summary of the tracking server MCP connection card"
      />
    ),
    docsLink: 'https://mlflow.org/docs/latest/genai/mcp/#connect-to-a-tracking-server-over-http',
    componentId: 'mlflow.home.feature_card.tracking_mcp',
  },
  {
    id: 'evaluation',
    icon: BeakerIcon,
    title: <FormattedMessage defaultMessage="Evaluation" description="Feature card title for evaluation" />,
    summary: (
      <FormattedMessage
        defaultMessage="Measure and compare LLM quality with built-in and custom scorers."
        description="Feature card summary for evaluation"
      />
    ),
    docsLink: 'https://mlflow.org/docs/latest/llms/llm-evaluate/index.html',
    componentId: 'mlflow.home.feature_card.evaluation',
  },
  {
    id: 'prompts',
    icon: ModelsIcon,
    title: <FormattedMessage defaultMessage="Prompts" description="Feature card title for prompts" />,
    summary: (
      <FormattedMessage
        defaultMessage="Version control and manage prompts with aliases across teams."
        description="Feature card summary for prompts"
      />
    ),
    docsLink: 'https://mlflow.org/docs/latest/genai/prompt-registry/',
    componentId: 'mlflow.home.feature_card.prompts',
  },
  {
    id: 'ai-gateway',
    icon: CloudModelIcon,
    title: <FormattedMessage defaultMessage="AI Gateway" description="Feature card title for AI Gateway" />,
    summary: (
      <FormattedMessage
        defaultMessage="Unified API for multiple LLM providers with rate limiting."
        description="Feature card summary for AI Gateway"
      />
    ),
    docsLink: 'https://mlflow.org/docs/latest/genai/governance/ai-gateway/',
    componentId: 'mlflow.home.feature_card.ai_gateway',
  },
  {
    id: 'experiments',
    icon: NotebookIcon,
    title: <FormattedMessage defaultMessage="Model Training" description="Feature card title for model training" />,
    summary: (
      <FormattedMessage
        defaultMessage="Track experiments with parameters, metrics, and artifacts."
        description="Feature card summary for experiments"
      />
    ),
    docsLink: 'https://mlflow.org/docs/latest/ml/tracking/quickstart/',
    componentId: 'mlflow.home.feature_card.experiments',
  },
];
