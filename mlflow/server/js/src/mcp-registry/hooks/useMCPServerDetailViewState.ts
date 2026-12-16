import { useCallback, useEffect, useReducer } from 'react';
import { first } from 'lodash';
import { useSearchParamSelector } from '../../common/utils/RoutingUtils';
import { TRACES_V4_URL_PARAMS } from '../../experiment-tracking/components/experiment-page/components/traces-v4/hooks/useTracesV4UrlState';
import type { MCPServerDetailViewState, MCPServerVersion } from '../types';
import { MCPServerDetailViewMode } from '../types';

const VIEW_QUERY_PARAM = 'view';

const isTracesView = (params: URLSearchParams) => params.get(VIEW_QUERY_PARAM) === MCPServerDetailViewMode.TRACES;

type ViewAction =
  | { type: 'setPreviewMode' }
  | { type: 'setCompareMode'; comparedVersion?: string }
  | { type: 'setComparedVersion'; comparedVersion?: string }
  | { type: 'syncVersions'; versions: string[]; selectedVersion?: string };

const viewStateReducer = (state: MCPServerDetailViewState, action: ViewAction): MCPServerDetailViewState => {
  switch (action.type) {
    case 'setPreviewMode':
      return { ...state, mode: MCPServerDetailViewMode.PREVIEW, comparedVersion: undefined };
    case 'setCompareMode':
      return {
        ...state,
        mode: MCPServerDetailViewMode.COMPARE,
        comparedVersion: action.comparedVersion,
      };
    case 'setComparedVersion':
      return { ...state, comparedVersion: action.comparedVersion };
    case 'syncVersions': {
      let next = state;
      if (next.mode === MCPServerDetailViewMode.COMPARE && action.versions.length < 2) {
        next = { ...next, mode: MCPServerDetailViewMode.PREVIEW, comparedVersion: undefined };
      }
      if (next.comparedVersion && !action.versions.includes(next.comparedVersion)) {
        const fallback = action.versions.find((v) => v !== action.selectedVersion);
        next = { ...next, comparedVersion: fallback };
      }
      return next;
    }
    default:
      return state;
  }
};

/**
 * Only the Traces mode is in the URL (`view=traces`), with a history entry of its own. It is laid over the
 * in-memory Preview or Compare mode, so Back from Traces returns to it.
 */
export const useMCPServerDetailViewState = (
  versions: MCPServerVersion[] | undefined,
  selectedVersion: string | undefined,
  setSelectedVersion: (version: string | undefined) => void,
) => {
  const [state, dispatch] = useReducer(viewStateReducer, {
    mode: MCPServerDetailViewMode.PREVIEW,
    comparedVersion: undefined,
  });
  const [isTracesMode, setSearchParams] = useSearchParamSelector(isTracesView);

  const switchTracesMode = useCallback(
    (tracesMode: boolean) => {
      setSearchParams((params) => {
        // So a trace or search left open doesn't come back the next time the mode opens.
        TRACES_V4_URL_PARAMS.forEach((param) => params.delete(param));
        if (tracesMode) {
          params.set(VIEW_QUERY_PARAM, MCPServerDetailViewMode.TRACES);
        } else {
          params.delete(VIEW_QUERY_PARAM);
        }
        return params;
      });
    },
    [setSearchParams],
  );

  const setPreviewMode = useCallback(() => {
    if (isTracesMode) {
      switchTracesMode(false);
    }
    dispatch({ type: 'setPreviewMode' });
  }, [isTracesMode, switchTracesMode]);

  const setCompareMode = useCallback(() => {
    const latestVersion = first(versions)?.version;
    const baselineVersion = selectedVersion ?? versions?.[1]?.version;
    const comparedVersion = baselineVersion === latestVersion ? versions?.[1]?.version : latestVersion;

    // Written only when it changes: a second URL write in the same tick would start from the old URL.
    if (baselineVersion !== selectedVersion) {
      setSelectedVersion(baselineVersion);
    }
    if (isTracesMode) {
      switchTracesMode(false);
    }
    dispatch({ type: 'setCompareMode', comparedVersion });
  }, [versions, selectedVersion, setSelectedVersion, isTracesMode, switchTracesMode]);

  // Keeps the selected version, so going back to Preview shows the same version.
  const setTracesMode = useCallback(() => {
    if (!isTracesMode) {
      switchTracesMode(true);
    }
  }, [isTracesMode, switchTracesMode]);

  const setComparedVersion = useCallback((comparedVersion: string) => {
    dispatch({ type: 'setComparedVersion', comparedVersion });
  }, []);

  const switchSides = useCallback(() => {
    if (!selectedVersion || !state.comparedVersion) {
      return;
    }
    const tempSelected = selectedVersion;
    setSelectedVersion(state.comparedVersion);
    setComparedVersion(tempSelected);
  }, [selectedVersion, state.comparedVersion, setSelectedVersion, setComparedVersion]);

  useEffect(() => {
    if (!versions?.length) return;
    const resolved = selectedVersion ?? first(versions)?.version;
    if (!selectedVersion) {
      setSelectedVersion(resolved);
    }
    const versionStrings = versions.map((v) => v.version);
    dispatch({ type: 'syncVersions', versions: versionStrings, selectedVersion: resolved });
  }, [versions, selectedVersion, setSelectedVersion]);

  return {
    viewState: isTracesMode
      ? { mode: MCPServerDetailViewMode.TRACES, comparedVersion: undefined }
      : { mode: state.mode, comparedVersion: state.comparedVersion },
    setPreviewMode,
    setCompareMode,
    setTracesMode,
    setComparedVersion,
    switchSides,
  };
};
