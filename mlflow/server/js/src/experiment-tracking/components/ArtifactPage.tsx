/**
 * NOTE: this code file was automatically migrated to TypeScript using ts-migrate and
 * may contain multiple `any` type annotations and `@ts-expect-error` directives.
 * If possible, please improve types while making changes to this file. If the type
 * annotations are already looking good, please remove this comment.
 */

import { first, isUndefined } from 'lodash';
import React, { Component } from 'react';
import { createPortal } from 'react-dom';
import { FormattedMessage } from 'react-intl';
import type { WithRouterNextProps } from '../../common/utils/withRouterNext';
import { withRouterNext } from '../../common/utils/withRouterNext';
import { ArtifactView } from './ArtifactView';
import { listArtifactsApi, listArtifactsLoggedModelApi } from '../actions';
import { searchModelVersionsApi } from '../../model-registry/actions';
import { connect } from 'react-redux';
import { getArtifactRootUri } from '../reducers/Reducers';
import { MODEL_VERSION_STATUS_POLL_INTERVAL as POLL_INTERVAL } from '../../model-registry/constants';
import RequestStateWrapper from '../../common/components/RequestStateWrapper';
import Utils from '../../common/utils/Utils';
import { getUUID } from '../../common/utils/ActionUtils';
import { getLoggedModelPathsFromTags } from '../../common/utils/TagUtils';
import { ArtifactViewBrowserSkeleton, ArtifactViewSkeleton } from './artifact-view-components/ArtifactViewSkeleton';
import { ArtifactViewErrorState } from './artifact-view-components/ArtifactViewErrorState';
import type {
  ArtifactBrowserSourceView,
  LoggedModelArtifactViewerProps,
} from './artifact-view-components/ArtifactViewComponents.types';
import { ErrorWrapper } from '../../common/utils/ErrorWrapper';
import type { KeyValueEntity } from '../../common/types';

type ArtifactPageImplProps = {
  experimentId: string;
  runUuid?: string;
  initialSelectedArtifactPath?: string;
  selectedArtifactPath?: string;
  onArtifactSelect?: (path: string) => void;
  artifactRootUri?: string;
  apis: any;
  listArtifactsApi: (...args: any[]) => any;
  listArtifactsLoggedModelApi: typeof listArtifactsLoggedModelApi;
  searchModelVersionsApi: (...args: any[]) => any;
  runTags?: any;
  sourceView?: ArtifactBrowserSourceView;
  entityTags?: Partial<KeyValueEntity>[];

  /**
   * If true, the artifact browser will try to use all available height
   */
  useAutoHeight?: boolean;
} & LoggedModelArtifactViewerProps;

type ArtifactPageImplState = {
  errorThrown: boolean;
  activeNodeIsDirectory: boolean;
};

export class ArtifactPageImpl extends Component<ArtifactPageImplProps, ArtifactPageImplState> {
  pollIntervalId: any;

  getFailedtoListArtifactsMsg = () => {
    return (
      <span>
        <FormattedMessage
          defaultMessage="Unable to list artifacts stored under {artifactUri} for the current run. Please contact your tracking server administrator to notify them of this error, which can happen when the tracking server lacks permission to list artifacts under the current run's root artifact directory."
          description="Error message when the artifact is unable to load. This message is displayed in the open source ML flow only"
          values={{ artifactUri: this.props.artifactRootUri }}
        />
      </span>
    );
  };

  state: ArtifactPageImplState = { activeNodeIsDirectory: false, errorThrown: false };

  searchRequestId = getUUID();

  listArtifactRequestIds = [getUUID()].concat(
    this.props.initialSelectedArtifactPath
      ? this.props.initialSelectedArtifactPath.split('/').map((s) => getUUID())
      : [],
  );

  pollModelVersionsForCurrentRun = async () => {
    const { apis, runUuid, isLoggedModelsMode } = this.props;
    const { activeNodeIsDirectory } = this.state;
    const searchRequest = apis[this.searchRequestId];
    // Do not poll for run's model versions if we are in the logged models mode
    if (isLoggedModelsMode && !runUuid) {
      return;
    }
    if (activeNodeIsDirectory && !(searchRequest && searchRequest.active)) {
      try {
        // searchModelVersionsApi may be sync or async so we're not using <promise>.catch() syntax
        await this.props.searchModelVersionsApi({ run_id: runUuid }, this.searchRequestId);
      } catch (error) {
        // We're not reporting errors more than once when polling
        // in order to avoid flooding logs
        if (!this.state.errorThrown) {
          const errorString = error instanceof Error ? error.toString() : JSON.stringify(error);
          const errorMessage = `Error while fetching model version for run: ${errorString}`;
          Utils.logErrorAndNotifyUser(errorMessage);
          this.setState({ errorThrown: true });
        }
      }
    }
  };

  handleActiveNodeChange = (activeNodeIsDirectory: any) => {
    this.setState({ activeNodeIsDirectory });
  };

  pollArtifactsForCurrentRun = async () => {
    const { runUuid, loggedModelId } = this.props;

    const usingLoggedModels = this.props.isLoggedModelsMode;

    // In the logged models mode, fetch artifacts for the model instead of the run
    if (usingLoggedModels && loggedModelId) {
      await this.props.listArtifactsLoggedModelApi(
        this.props.loggedModelId,
        undefined,
        this.props.experimentId,
        this.listArtifactRequestIds[0],
        this.props.entityTags,
      );
    } else {
      await this.props.listArtifactsApi(
        runUuid,
        undefined,
        this.listArtifactRequestIds[0],
        this.props.experimentId,
        this.props.entityTags,
      );
    }
    if (this.props.initialSelectedArtifactPath) {
      const parts = this.props.initialSelectedArtifactPath.split('/');
      let pathSoFar = '';
      for (let i = 0; i < parts.length; i++) {
        pathSoFar += parts[i];
        // ML-12477: ListArtifacts API requests need to be sent and fulfilled for parent
        // directories before nested child directories, as our Reducers assume that parent
        // directories are listed before their children to construct the correct artifact tree.
        // Index i + 1 because listArtifactRequestIds[0] would have been used up by
        // root-level artifact API call above.

        // In the logged models mode, fetch artifacts for the model instead of the run
        if (usingLoggedModels && loggedModelId) {
          await this.props.listArtifactsLoggedModelApi(
            this.props.loggedModelId,
            pathSoFar,
            this.props.experimentId,
            this.listArtifactRequestIds[i + 1],
            this.props.entityTags,
          );
        } else {
          await this.props.listArtifactsApi(
            runUuid,
            pathSoFar,
            this.listArtifactRequestIds[i + 1],
            this.props.experimentId,
            this.props.entityTags,
          );
        }
        pathSoFar += '/';
      }
    }
  };

  componentDidMount() {
    if (this.props.runUuid && this.isWorkspaceModelRegistryEnabled && !this.props.sourceView?.getArtifactLink) {
      this.pollModelVersionsForCurrentRun();
      this.pollIntervalId = setInterval(this.pollModelVersionsForCurrentRun, POLL_INTERVAL);
    }
    this.pollArtifactsForCurrentRun();
  }

  componentDidUpdate(prevProps: ArtifactPageImplProps) {
    if (prevProps.runUuid !== this.props.runUuid) {
      this.setState({
        errorThrown: false,
      });
    }
  }

  get isWorkspaceModelRegistryEnabled() {
    return Utils.isModelRegistryEnabled();
  }

  componentWillUnmount() {
    if (this.isWorkspaceModelRegistryEnabled && !isUndefined(this.pollIntervalId)) {
      clearInterval(this.pollIntervalId);
    }
  }

  renderErrorCondition = (shouldRenderError: any) => {
    return shouldRenderError;
  };

  renderArtifactView(isLoading: boolean, shouldRenderError: boolean, requests: any[]) {
    if (isLoading && !shouldRenderError) {
      return this.props.sourceView ? <ArtifactViewSkeleton /> : <ArtifactViewBrowserSkeleton />;
    }
    if (this.renderErrorCondition(shouldRenderError)) {
      const failedReq = requests[0];
      if (failedReq && failedReq.error) {
        // error is handled by the component below
      }
      const errorDescription = (() => {
        const error = failedReq?.error;
        if (error instanceof ErrorWrapper) {
          return error.getMessageField();
        }

        return this.getFailedtoListArtifactsMsg();
      })();
      const errorView = (
        <ArtifactViewErrorState
          css={{ flex: this.props.useAutoHeight ? 1 : 'unset', height: this.props.useAutoHeight ? 'auto' : undefined }}
          data-testid="artifact-view-error"
          error={failedReq?.error}
          description={errorDescription}
        />
      );
      const preview = this.props.sourceView?.previewContainer;
      return preview ? createPortal(errorView, preview) : errorView;
    }
    return <ArtifactView {...this.props} handleActiveNodeChange={this.handleActiveNodeChange} />;
  }

  render() {
    return (
      <RequestStateWrapper
        // prettier-ignore
        requestIds={this.listArtifactRequestIds}
      >
        {(isLoading, shouldRenderError, requests) => this.renderArtifactView(isLoading, shouldRenderError, requests)}
      </RequestStateWrapper>
    );
  }
}

type ArtifactPageOwnProps = Omit<
  ArtifactPageImplProps,
  | 'apis'
  | 'initialSelectedArtifactPath'
  | 'listArtifactsApi'
  | 'listArtifactsLoggedModelApi'
  | 'searchModelVersionsApi'
  /* prettier-ignore */
>;

const mapStateToProps = (state: any, ownProps: ArtifactPageOwnProps & WithRouterNextProps) => {
  const { runUuid, location } = ownProps;
  const currentPathname = location?.pathname || '';

  const initialSelectedArtifactPathMatch =
    ownProps.sourceView && !ownProps.sourceView.useRouteArtifactPath
      ? null
      : currentPathname.match(/\/(?:artifactPath|artifacts)\/(.+)/);

  // The dot ("*") parameter behavior is not stable between implementations
  // so we'll extract the catch-all after /artifactPath, e.g.
  // `/experiments/123/runs/321/artifactPath/models/requirements.txt`
  // is getting transformed into
  // `models/requirements.txt`
  const initialSelectedArtifactPath =
    initialSelectedArtifactPathMatch?.[1]
      ?.split('/')
      .map((segment) => {
        try {
          return decodeURIComponent(segment);
        } catch {
          return segment;
        }
      })
      .join('/') || undefined;

  const { apis } = state;
  const artifactRootUri =
    ownProps.artifactRootUri ?? (ownProps.isLoggedModelsMode ? undefined : getArtifactRootUri(runUuid, state));

  // Autoselect most recently created logged model
  let selectedPath = ownProps.selectedArtifactPath ?? initialSelectedArtifactPath;
  if (!selectedPath) {
    const loggedModelPaths = getLoggedModelPathsFromTags(ownProps.runTags ?? {});
    if (loggedModelPaths.length > 0) {
      selectedPath = first(loggedModelPaths);
    }
  }
  return {
    artifactRootUri,
    apis,
    initialSelectedArtifactPath: selectedPath,
  };
};

const mapDispatchToProps = {
  listArtifactsApi,
  listArtifactsLoggedModelApi,
  searchModelVersionsApi,
};

export const ConnectedArtifactPage = connect(mapStateToProps, mapDispatchToProps)(ArtifactPageImpl);

export default withRouterNext(ConnectedArtifactPage);
