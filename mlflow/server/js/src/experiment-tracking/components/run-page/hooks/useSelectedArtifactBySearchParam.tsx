import { useCallback, useEffect, useRef, useState } from 'react';
import { useSearchParams } from '@mlflow/mlflow/src/common/utils/RoutingUtils';

const QUERY_PARAM_KEY = 'selectedArtifact';

export const getSelectedArtifactSearch = (sourceId: string, artifactPath: string) =>
  `?${new URLSearchParams({ [QUERY_PARAM_KEY]: `${sourceId}:${artifactPath}` })}`;

/**
 * Query param-powered hook that returns the selected artifact information.
 * Used to persist artifact selection in the URL for the artifacts tab.
 *
 * The selectedArtifact format is: "sourceId:artifactPath"
 * - sourceId: The ID of the source (run UUID or model ID)
 * - artifactPath: The path to the artifact within that source
 */
export const useSelectedArtifactBySearchParam = () => {
  const [searchParams, setSearchParams] = useSearchParams();
  const selectedArtifact = searchParams.get(QUERY_PARAM_KEY);
  const [{ linkedArtifact, revision }, setLinkedArtifact] = useState({ linkedArtifact: selectedArtifact, revision: 0 });
  const lastReadArtifact = useRef(selectedArtifact);
  const lastWrittenArtifact = useRef<string>();

  useEffect(() => {
    if (selectedArtifact === lastReadArtifact.current) return;
    lastReadArtifact.current = selectedArtifact;
    const writtenArtifact = lastWrittenArtifact.current;
    lastWrittenArtifact.current = undefined;
    // The browser already selected the file for local clicks. Restore only incoming links.
    if (selectedArtifact !== writtenArtifact) {
      setLinkedArtifact((current) => ({ linkedArtifact: selectedArtifact, revision: current.revision + 1 }));
    }
  }, [selectedArtifact]);

  const setSelectedArtifact = useCallback(
    (sourceId: string, artifactPath: string) => {
      const value = `${sourceId}:${artifactPath}`;
      if (selectedArtifact === value) return;
      lastWrittenArtifact.current = value;
      setSearchParams(
        (params) => {
          params.set(QUERY_PARAM_KEY, value);
          return params;
        },
        { replace: true },
      );
    },
    [selectedArtifact, setSearchParams],
  );

  const separator = linkedArtifact?.indexOf(':') ?? -1;
  const sourceId = linkedArtifact?.slice(0, separator);
  const artifactPath = linkedArtifact?.slice(separator + 1);
  const parsedSelectedArtifact =
    separator > 0 && sourceId && artifactPath?.split('/').every((part) => part && part !== '.' && part !== '..')
      ? { sourceId, artifactPath }
      : undefined;

  return [parsedSelectedArtifact, setSelectedArtifact, revision] as const;
};
