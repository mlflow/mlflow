import { CopyIcon, Typography, useDesignSystemTheme } from '@databricks/design-system';
import { FormattedMessage, useIntl } from 'react-intl';

import { overlayButtonStyles } from '../../../common/styles/registry-styles';
import { LazyJsonRecordEditor } from '../../../experiment-tracking/pages/experiment-evaluation-datasets-v2/components/LazyJsonRecordEditor';
import { CopyButton } from '../../../shared/building_blocks/CopyButton';
import type { PluginJSONPayload } from '../../types';

const AgentPluginVersionDetailJSON = ({ manifest }: { manifest?: PluginJSONPayload | null }) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();

  if (!manifest) {
    return (
      <Typography.Text color="secondary">
        <FormattedMessage
          defaultMessage="No plugin.json available for this version."
          description="Empty Agent Plugin manifest tab"
        />
      </Typography.Text>
    );
  }

  const json = JSON.stringify(manifest, null, 2);

  return (
    <>
      <div css={{ position: 'relative', minWidth: 0 }}>
        <CopyButton
          componentId="mlflow.agent_plugin_registry.detail.manifest.copy"
          type="tertiary"
          size="small"
          showLabel={false}
          copyText={json}
          icon={<CopyIcon />}
          aria-label={intl.formatMessage({
            defaultMessage: 'Copy plugin.json',
            description: 'Accessible label for the Agent Plugin manifest copy button',
          })}
          css={overlayButtonStyles(theme)}
        />
        <LazyJsonRecordEditor
          value={json}
          onChange={() => {}}
          readOnly
          height="180px"
          maxHeight="400px"
          ariaLabel={intl.formatMessage({
            defaultMessage: 'Raw plugin.json',
            description: 'Accessible label for the read-only Agent Plugin manifest editor',
          })}
        />
      </div>
    </>
  );
};

export default AgentPluginVersionDetailJSON;
