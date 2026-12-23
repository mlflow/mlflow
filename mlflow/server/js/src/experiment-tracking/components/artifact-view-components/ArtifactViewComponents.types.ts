export interface LoggedModelArtifactViewerProps {
  /** Root URI used to select the direct or proxied presigned artifact flow. */
  artifactRootUri?: string;

  /**
   * Artifact viewer can also work with logged models instead of runs.
   * Set this to `true` to enable the logged models mode.
   */
  isLoggedModelsMode?: boolean;

  /**
   * ID of the logged model to display artifacts for. Works only in logged models mode.
   */
  loggedModelId?: string;

  /**
   * Indicates if the artifact viewer falls back from displaying run artifacts to logged model artifacts.
   * This is used when the run does not have the artifacts but the related logged model does.
   */
  isFallbackToLoggedModelArtifacts?: boolean;
}

/** A source tree stays in its section while the selected source renders in the shared preview. */
export interface ArtifactBrowserSourceView {
  previewContainer: HTMLElement | null;
  useRouteArtifactPath?: boolean;
  onSelect: (path: string) => void;
}
