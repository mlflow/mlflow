import { Tag } from '@databricks/design-system';
import { FormattedMessage } from 'react-intl';

export const AgentPluginBetaTag = () => (
  <Tag componentId="mlflow.agent_plugin.beta_tag" color="turquoise">
    <FormattedMessage defaultMessage="Beta" description="Agent Plugin Registry beta feature tag" />
  </Tag>
);
