import { Spacer, Header } from '@databricks/design-system';
import { withErrorBoundary } from '../../common/utils/withErrorBoundary';
import { FormattedMessage } from 'react-intl';
import { ScrollablePageWrapper } from '../../common/components/ScrollablePageWrapper';
import ErrorUtils from '../../common/utils/ErrorUtils';
import { AgentPluginRegistryEmptyState } from '../components/AgentPluginsEmptyState';

const AgentPluginDetailPage = () => {
  return (
    <ScrollablePageWrapper>
      <Spacer shrinks={false} />
      <Header title="" />
      <AgentPluginRegistryEmptyState
        title={
          <FormattedMessage
            defaultMessage="Agent Plugin not found"
            description="Title when a Agent Plugin cannot be loaded"
          />
        }
        description={
          <FormattedMessage
            defaultMessage="This Agent Plugin may have been deleted or the URL may be incorrect."
            description="Description when a Agent Plugin cannot be loaded"
          />
        }
      />
    </ScrollablePageWrapper>
  );
};

export default withErrorBoundary(ErrorUtils.mlflowServices.AGENT_PLUGIN_REGISTRY, AgentPluginDetailPage);
