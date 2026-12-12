import { Button, TagIcon, Tooltip } from '@databricks/design-system';
import { useIntl } from 'react-intl';
import { useNavigate } from '../../../../../common/utils/RoutingUtils';
import { shouldEnableExperimentSettingsPage } from '../../../../../common/utils/FeatureUtils';
import { ExperimentPageTabName } from '../../../../constants';
import Routes from '../../../../routes';

export const EXPERIMENT_SETTINGS_TAGS_HASH = '#tags';

export interface ExperimentViewManageTagsButtonProps {
  experimentId: string;
  componentId: string;
}

export const ExperimentViewManageTagsButton = ({ experimentId, componentId }: ExperimentViewManageTagsButtonProps) => {
  const intl = useIntl();
  const navigate = useNavigate();
  const label = intl.formatMessage({
    defaultMessage: 'Manage experiment tags',
    description: 'Label for the experiment header button that opens Settings to edit experiment tags',
  });

  if (!shouldEnableExperimentSettingsPage()) {
    return null;
  }

  return (
    <Tooltip componentId={`${componentId}.tooltip`} content={label}>
      <Button
        componentId={componentId}
        type="tertiary"
        size="small"
        icon={<TagIcon />}
        aria-label={label}
        onClick={() =>
          navigate(
            `${Routes.getExperimentPageTabRoute(experimentId, ExperimentPageTabName.Settings)}${EXPERIMENT_SETTINGS_TAGS_HASH}`,
          )
        }
      />
    </Tooltip>
  );
};
