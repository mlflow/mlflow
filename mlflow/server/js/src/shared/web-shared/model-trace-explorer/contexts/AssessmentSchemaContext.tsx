import React, { createContext, useContext, type ReactNode, useMemo, useCallback } from 'react';

import { create } from 'zustand';
import {
  getRecentFeedbackNames,
  isRecentHumanFeedback,
  MAX_RECENT_FEEDBACK_NAMES,
  parseAssessmentSchemas,
} from './AssessmentSchemaContext.utils';
import type { Assessment } from '../ModelTrace.types';
import type { AssessmentFormInputDataType } from '../assessments-pane/AssessmentsPane.utils';

export type AssessmentSchema = {
  name: string;
  assessmentType: 'feedback' | 'expectation';
  dataType: AssessmentFormInputDataType;
};

// Keep locally created choices across drawer mounts as the trace pages change.
const useRecentFeedbackStore = create<{
  byExperiment: Record<string, AssessmentSchema[]>;
  record: (experimentId: string, schema: AssessmentSchema) => void;
}>((set) => ({
  byExperiment: {},
  record: (experimentId, schema) =>
    set(({ byExperiment }) => ({
      byExperiment: {
        ...byExperiment,
        [experimentId]: [
          schema,
          ...(byExperiment[experimentId] ?? []).filter((item) => item.name !== schema.name),
        ].slice(0, MAX_RECENT_FEEDBACK_NAMES),
      },
    })),
}));

interface AssessmentSchemaContextValue {
  schemas: AssessmentSchema[];
  recentFeedbackSchemas: AssessmentSchema[];
  recordRecentFeedback?: (assessment: Assessment) => void;
}

const AssessmentSchemaContext = createContext<AssessmentSchemaContextValue>({
  schemas: [],
  recentFeedbackSchemas: [],
});

interface AssessmentSchemaContextProviderProps {
  children: ReactNode;
  assessments: Assessment[];
  experimentId?: string;
}

export const AssessmentSchemaContextProvider: React.FC<AssessmentSchemaContextProviderProps> = ({
  children,
  assessments,
  experimentId,
}) => {
  const sessionRecent = useRecentFeedbackStore((state) =>
    experimentId ? state.byExperiment[experimentId] : undefined,
  );
  const record = useRecentFeedbackStore((state) => state.record);
  const recordRecentFeedback = useCallback(
    (assessment: Assessment) => {
      if (experimentId && isRecentHumanFeedback(assessment)) {
        const [schema] = parseAssessmentSchemas([assessment]);
        if (schema) {
          record(experimentId, schema);
        }
      }
    },
    [experimentId, record],
  );
  const schemas = useMemo(() => parseAssessmentSchemas(assessments), [assessments]);
  const recentFeedbackSchemas = useMemo(() => {
    const recentNames = new Set([
      ...(sessionRecent ?? []).map((schema) => schema.name),
      ...getRecentFeedbackNames(assessments),
    ]);
    const schemasByName = new Map([...(sessionRecent ?? []), ...schemas].map((schema) => [schema.name, schema]));
    return [...recentNames].slice(0, MAX_RECENT_FEEDBACK_NAMES).flatMap((name) => {
      const schema = schemasByName.get(name);
      return schema ? [schema] : [];
    });
  }, [assessments, schemas, sessionRecent]);
  const value: AssessmentSchemaContextValue = useMemo(
    () => ({ schemas, recentFeedbackSchemas, recordRecentFeedback }),
    [schemas, recentFeedbackSchemas, recordRecentFeedback],
  );

  return <AssessmentSchemaContext.Provider value={value}>{children}</AssessmentSchemaContext.Provider>;
};

export const useAssessmentSchemas = (): AssessmentSchemaContextValue => {
  return useContext(AssessmentSchemaContext);
};
