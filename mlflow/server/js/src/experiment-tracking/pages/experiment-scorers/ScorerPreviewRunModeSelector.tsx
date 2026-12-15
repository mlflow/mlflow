import React, { useMemo } from 'react';
import { uniqueId } from 'lodash';
import {
  FormUI,
  InfoTooltip,
  SegmentedControlButton,
  SegmentedControlGroup,
  useDesignSystemTheme,
} from '@databricks/design-system';
import { FormattedMessage, useIntl } from '@databricks/i18n';

export type ScorerPreviewRunMode = 'quick' | 'dryRun';

interface ScorerPreviewRunModeSelectorProps {
  mode: ScorerPreviewRunMode;
  onChange: (mode: ScorerPreviewRunMode) => void;
  // Set while a test runs, so its mode can't change under it.
  disabled: boolean;
  // The scorer can only be dry run (custom code), so there's no choice to offer.
  isDryRunOnly?: boolean;
  // Why this scorer can't be dry run. That mode is disabled, with the reason under the options.
  dryRunUnavailableReason?: string;
  // Shown under the label, e.g. that a dry run won't test unsaved edits.
  warning?: string;
}

const ScorerPreviewRunModeName = ({ mode }: { mode: ScorerPreviewRunMode }) =>
  mode === 'quick' ? (
    <FormattedMessage defaultMessage="Quick test" description="Scorer preview mode that tests the current edits" />
  ) : (
    <FormattedMessage
      defaultMessage="Dry run"
      description="Scorer preview mode that tests the saved scorer the way automatic evaluation runs it"
    />
  );

/**
 * What the test modes do, in one info tooltip next to the label. An icon inside a mode's button would put a focusable
 * control inside the radio button.
 */
const ScorerPreviewRunModesInfo = ({ modes }: { modes: ScorerPreviewRunMode[] }) => {
  const intl = useIntl();
  return (
    <InfoTooltip
      componentId="mlflow.scorer-preview.run-mode.info"
      iconTitle={intl.formatMessage({
        defaultMessage: 'About the test modes',
        description: "Accessible label for the info icon that describes the scorer preview's test modes",
      })}
      content={
        <>
          {modes.includes('quick') && (
            <div>
              <FormattedMessage
                defaultMessage="Quick test: Test your current edits for quick results and iteration."
                description="Description of the scorer preview's quick test mode"
              />
            </div>
          )}
          <div>
            <FormattedMessage
              defaultMessage="Dry run: Test the latest saved version the way automatic evaluation runs it. Nothing is saved to the traces."
              description="Description of the scorer preview's dry run mode"
            />
          </div>
        </>
      }
    />
  );
};

/** Chooses between a quick test of the current edits and a dry run of the saved scorer through automatic evaluation. */
export const ScorerPreviewRunModeSelector = ({
  mode,
  onChange,
  disabled,
  isDryRunOnly,
  dryRunUnavailableReason,
  warning,
}: ScorerPreviewRunModeSelectorProps) => {
  const { theme } = useDesignSystemTheme();
  const groupId = useMemo(() => uniqueId('scorer-preview-run-mode-'), []);
  const labelId = `${groupId}-label`;
  return (
    <div>
      <div css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.xs }}>
        <FormUI.Label id={labelId}>
          {isDryRunOnly ? (
            <FormattedMessage
              defaultMessage="Test mode"
              description="Label for the scorer preview's test mode when the scorer can only be dry run"
            />
          ) : (
            <FormattedMessage
              defaultMessage="Choose a test mode"
              description="Label for choosing whether the scorer preview runs a quick test or a dry run"
            />
          )}
        </FormUI.Label>
        <ScorerPreviewRunModesInfo modes={isDryRunOnly ? ['dryRun'] : ['quick', 'dryRun']} />
      </div>
      {warning && <FormUI.Message type="warning" message={warning} css={{ marginBottom: theme.spacing.sm }} />}
      {isDryRunOnly ? (
        <div aria-labelledby={labelId} role="group">
          <ScorerPreviewRunModeName mode="dryRun" />
        </div>
      ) : (
        <SegmentedControlGroup
          name={groupId}
          componentId="mlflow.scorer-preview.run-mode"
          aria-labelledby={labelId}
          value={mode}
          onChange={(event) => onChange(event.target.value === 'dryRun' ? 'dryRun' : 'quick')}
        >
          <SegmentedControlButton value="quick" disabled={disabled}>
            <ScorerPreviewRunModeName mode="quick" />
          </SegmentedControlButton>
          <SegmentedControlButton value="dryRun" disabled={disabled || Boolean(dryRunUnavailableReason)}>
            <ScorerPreviewRunModeName mode="dryRun" />
          </SegmentedControlButton>
        </SegmentedControlGroup>
      )}
      {/* A disabled option's tooltip is hard to reach, so why a mode is unavailable shows here. */}
      {dryRunUnavailableReason && <FormUI.Hint>{dryRunUnavailableReason}</FormUI.Hint>}
    </div>
  );
};
