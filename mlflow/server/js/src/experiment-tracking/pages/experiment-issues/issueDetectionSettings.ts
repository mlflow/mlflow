import { MlflowService } from '../../sdk/MlflowService';
import { MLFLOW_ISSUE_DETECTION_PRIORITIES_TAG } from '../../constants';
import { ALL_ISSUE_CATEGORIES } from '../../components/experiment-page/components/traces-v3/IssueDetectionCategories';

export interface IssueDetectionSettings {
  instructions: string;
  categories: Record<string, boolean>;
}

interface ExperimentTag {
  key: string;
  value?: string | null;
}

const DEFAULT_CATEGORIES: Record<string, boolean> = Object.fromEntries(
  ALL_ISSUE_CATEGORIES.map((category) => [category, true]),
);

export const defaultIssueDetectionSettings = (): IssueDetectionSettings => ({
  instructions: '',
  categories: { ...DEFAULT_CATEGORIES },
});

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

const normalizeCategories = (value: unknown): Record<string, boolean> => {
  if (!isRecord(value)) {
    return {};
  }
  return Object.fromEntries(
    Object.entries(value).flatMap(([category, selected]) => {
      const normalizedCategory = category.trim();
      return normalizedCategory && typeof selected === 'boolean' ? [[normalizedCategory, selected]] : [];
    }),
  );
};

export const readIssueDetectionSettingsFromTags = (
  tags: readonly ExperimentTag[] | undefined | null,
): IssueDetectionSettings => {
  const raw = tags?.find(({ key }) => key === MLFLOW_ISSUE_DETECTION_PRIORITIES_TAG)?.value;
  if (!raw) {
    return defaultIssueDetectionSettings();
  }

  try {
    const parsed: unknown = JSON.parse(raw);
    if (!isRecord(parsed)) {
      return defaultIssueDetectionSettings();
    }
    return {
      instructions: typeof parsed['instructions'] === 'string' ? parsed['instructions'] : '',
      // Taken as-is, matching upstream: a focus area is selected only where the tag says so
      // explicitly. A built-in the tag does not mention is therefore not selected. A tag that
      // selects nothing is kept as it is: the server runs every category for it, which
      // `noFocusAreaSelected` lets the dialogs disclose.
      categories: normalizeCategories(parsed['categories']),
    };
  } catch {
    return defaultIssueDetectionSettings();
  }
};

export const loadIssueDetectionSettings = async (experimentId: string): Promise<IssueDetectionSettings> => {
  const { experiment } = await MlflowService.getExperiment({ experiment_id: experimentId });
  return readIssueDetectionSettingsFromTags(experiment?.tags);
};

export const saveIssueDetectionSettings = async (
  experimentId: string,
  settings: IssueDetectionSettings,
): Promise<IssueDetectionSettings> => {
  const normalized = {
    instructions: settings.instructions.trim(),
    categories: normalizeCategories(settings.categories),
  };
  await MlflowService.setExperimentTag({
    experiment_id: experimentId,
    key: MLFLOW_ISSUE_DETECTION_PRIORITIES_TAG,
    value: JSON.stringify(normalized),
  });
  return normalized;
};

/**
 * Whether the settings restrict detection to nothing at all, which no run can honour literally.
 *
 * The server, which reads the saved settings when a run starts, runs every category for them:
 * "detect none of these" and "detect all of these" both mean "do not restrict by category". The
 * state stays storable, since a tag written by hand or by another client can hold it. Both
 * surfaces that can produce or launch it say so before the run starts: the settings modal while
 * nothing is selected, and the detection modal when the saved settings select nothing.
 */
export const noFocusAreaSelected = (settings: IssueDetectionSettings | undefined): boolean =>
  Boolean(settings) && !Object.values(settings?.categories ?? {}).some(Boolean);
