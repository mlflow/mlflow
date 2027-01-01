/**
 * NOTE: this code file was automatically migrated to TypeScript using ts-migrate and
 * may contain multiple `any` type annotations and `@ts-expect-error` directives.
 * If possible, please improve types while making changes to this file. If the type
 * annotations are already looking good, please remove this comment.
 */

import React, { Component } from 'react';
import yaml from 'js-yaml';
import '../../../common/styles/CodeSnippet.css';
import { MLMODEL_FILE_NAME } from '../../constants';
import { getArtifactContent } from '../../../common/utils/ArtifactUtils';
import { SchemaTable } from '../../../model-registry/components/SchemaTable';
import {
  RegisteringModelDocUrl,
  ModelSignatureUrl,
  PyfuncDocUrl,
  CustomPyfuncModelsDocUrl,
} from '../../../common/constants';
import { Button, Typography } from '@databricks/design-system';
import type { IntlShape } from 'react-intl';
import { FormattedMessage, injectIntl } from 'react-intl';

import './ShowArtifactLoggedModelView.css';
import { ArtifactViewSkeleton } from './ArtifactViewSkeleton';
import { ArtifactViewErrorState } from './ArtifactViewErrorState';
import { ShowArtifactCodeSnippet } from './ShowArtifactCodeSnippet';
import ShowArtifactTextView, { VERY_LARGE_ARTIFACT_SIZE } from './ShowArtifactTextView';
import { fetchArtifactUnified } from './utils/fetchArtifactUnified';
import type { LoggedModelArtifactViewerProps } from './ArtifactViewComponents.types';

const { Paragraph, Text, Title } = Typography;

type Props = {
  runUuid: string;
  path: string;
  getArtifact?: (...args: any[]) => any;
  artifactRootUri: string;
  isMLmodelFile?: boolean;
  registeredModelLink?: string;
  intl: IntlShape;
} & LoggedModelArtifactViewerProps;

type State = any;

export class ShowArtifactLoggedModelViewImpl extends Component<Props, State> {
  constructor(props: Props) {
    super(props);
    this.fetchLoggedModelMetadata = this.fetchLoggedModelMetadata.bind(this);
  }

  private artifactRequestId = 0;

  componentWillUnmount() {
    this.artifactRequestId += 1;
  }

  state = {
    loading: true,
    error: undefined,
    inputs: undefined,
    outputs: undefined,
    flavor: undefined,
    loader_module: undefined,
    hasInputExample: false,
    rawContent: undefined as string | undefined,
    showRaw: false,
  };

  componentDidMount() {
    this.fetchLoggedModelMetadata();
  }

  componentDidUpdate(prevProps: Props) {
    if (
      this.props.path !== prevProps.path ||
      this.props.runUuid !== prevProps.runUuid ||
      this.props.artifactRootUri !== prevProps.artifactRootUri ||
      this.props.isLoggedModelsMode !== prevProps.isLoggedModelsMode ||
      this.props.loggedModelId !== prevProps.loggedModelId ||
      this.props.isMLmodelFile !== prevProps.isMLmodelFile
    ) {
      this.fetchLoggedModelMetadata();
    }
  }
  static getDerivedStateFromError(error: Error) {
    return { error, loading: false };
  }

  static getLearnModelRegistryLinkUrl = () => RegisteringModelDocUrl;

  get modelUri() {
    const { runUuid, path, isMLmodelFile, isLoggedModelsMode, loggedModelId } = this.props;
    const directory = isMLmodelFile ? path.slice(0, Math.max(0, path.lastIndexOf('/'))) : path;
    return isLoggedModelsMode && loggedModelId ? `models:/${loggedModelId}` : `runs:/${runUuid}/${directory}`;
  }

  renderModelRegistryText() {
    return this.props.registeredModelLink ? (
      <>
        <FormattedMessage
          defaultMessage="This model is also registered to the <link>model registry</link>."
          description="Sub text to tell the users where the registered models are located "
          values={{
            link: (
              chunks: any, // Reported during ESLint upgrade
            ) => (
              // eslint-disable-next-line react/jsx-no-target-blank
              <a href={ShowArtifactLoggedModelViewImpl.getLearnModelRegistryLinkUrl()} target="_blank">
                {chunks}
              </a>
            ),
          }}
        />
      </>
    ) : (
      <>
        <FormattedMessage
          defaultMessage="You can also <link>register it to the model registry</link> to version control"
          description="Sub text to tell the users where one can go to register the model artifact"
          values={{
            link: (
              chunks: any, // Reported during ESLint upgrade
            ) => (
              // eslint-disable-next-line react/jsx-no-target-blank
              <a href={ShowArtifactLoggedModelViewImpl.getLearnModelRegistryLinkUrl()} target="_blank">
                {chunks}
              </a>
            ),
          }}
        />
      </>
    );
  }

  sparkDataFrameCodeText(modelPath: any) {
    return (
      `import mlflow\n` +
      `from pyspark.sql.functions import struct, col\n` +
      `logged_model = '${modelPath}'\n\n` +
      `# ${this.props.intl.formatMessage({
        defaultMessage: 'Load model as a Spark UDF. Override result_type if the model does not return double values.',
        description: 'Code comment which states how to load model using spark UDF',
      })}\n` +
      `loaded_model = mlflow.pyfunc.spark_udf(spark, model_uri=logged_model)\n\n` +
      `# ${this.props.intl.formatMessage({
        defaultMessage: 'Predict on a Spark DataFrame.',
        description: 'Code comment which states on how we can predict using spark DataFrame',
      })}\n` +
      `df.withColumn('predictions', loaded_model(struct(*map(col, df.columns))))`
    );
  }

  loadModelCodeText(modelPath: any, flavor: any) {
    return (
      `import mlflow\n` +
      `logged_model = '${modelPath}'\n\n` +
      `# ${this.props.intl.formatMessage({
        defaultMessage: 'Load model',
        description: 'Code comment which states how to load the model',
      })}\n` +
      `loaded_model = mlflow.${flavor}.load_model(logged_model)\n`
    );
  }

  pandasDataFrameCodeText(modelPath: any) {
    return (
      `import mlflow\n` +
      `logged_model = '${modelPath}'\n\n` +
      `# ${this.props.intl.formatMessage({
        defaultMessage: 'Load model as a PyFuncModel.',
        description: 'Code comment which states how to load model using PyFuncModel',
      })}\n` +
      `loaded_model = mlflow.pyfunc.load_model(logged_model)\n\n` +
      `# ${this.props.intl.formatMessage({
        defaultMessage: 'Predict on a Pandas DataFrame.',
        description: 'Code comment which states on how we can predict using pandas DataFrame',
      })}\n` +
      `import pandas as pd\n` +
      `loaded_model.predict(pd.DataFrame(data))`
    );
  }

  mlflowSparkCodeText(modelPath: any) {
    return (
      `import mlflow\n` +
      `logged_model = '${modelPath}'\n\n` +
      `# ${this.props.intl.formatMessage({
        defaultMessage: 'Load model',
        description: 'Code comment which states how to load a SparkML model',
      })}\n` +
      `loaded_model = mlflow.spark.load_model(logged_model)\n\n` +
      `# ${this.props.intl.formatMessage({
        defaultMessage: 'Perform inference via model.transform()',
        description: 'Code comment which states how we can perform SparkML inference',
      })}\n` +
      `loaded_model.transform(data)`
    );
  }

  validateModelPredict(modelPath: any) {
    if (this.state.hasInputExample) {
      return `import mlflow
from mlflow.models import Model

model_uri = '${modelPath}'
# The model is logged with an input example
pyfunc_model = mlflow.pyfunc.load_model(model_uri)
input_data = pyfunc_model.input_example

# Verify the model with the provided input data using the logged dependencies.
# For more details, refer to:
# https://mlflow.org/docs/latest/models.html#validate-models-before-deployment
mlflow.models.predict(
    model_uri=model_uri,
    input_data=input_data,
    env_manager="uv",
)`;
    } else {
      return `import mlflow

model_uri = '${modelPath}'

# Replace INPUT_EXAMPLE with your own input example to the model
# A valid input example is a data instance suitable for pyfunc prediction
input_data = INPUT_EXAMPLE

# Verify the model with the provided input data using the logged dependencies.
# For more details, refer to:
# https://mlflow.org/docs/latest/models.html#validate-models-before-deployment
mlflow.models.predict(
    model_uri=model_uri,
    input_data=input_data,
    env_manager="uv",
)`;
    }
  }

  renderNonPyfuncCodeSnippet() {
    const { flavor } = this.state;
    const modelPath = this.modelUri;

    if (flavor === 'mleap') {
      // MLeap models can't be reloaded in Python.
      return <></>;
    }

    return (
      <>
        <Title level={3}>
          <FormattedMessage
            defaultMessage="Load the model"
            description="Heading text for stating how to load the model from the experiment run"
          />
        </Title>
        <div className="artifact-logged-model-view-code-content">
          <div>
            <ShowArtifactCodeSnippet code={this.loadModelCodeText(modelPath, flavor)} />
            <FormattedMessage
              defaultMessage="See the documents below to learn how to customize this model and deploy it for batch or real-time scoring using the pyfunc model flavor."
              description="Subtext heading for a list of documents that describe how to customize the model using the mlflow.pyfunc module"
            />
            <ul>
              <li>
                <a href={PyfuncDocUrl}>API reference for the mlflow.pyfunc module</a>
              </li>
              <li>
                <a href={CustomPyfuncModelsDocUrl}>Creating custom Pyfunc models</a>
              </li>
            </ul>
          </div>
        </div>
      </>
    );
  }

  renderPandasDataFramePrediction(modelPath: any) {
    return (
      <div css={{ marginBottom: 16 }}>
        <Text>
          <FormattedMessage
            defaultMessage="Predict on a Pandas DataFrame:"
            description="Section heading to display the code block on how we can use registered model to predict using pandas DataFrame"
          />
        </Text>
        <ShowArtifactCodeSnippet code={this.pandasDataFrameCodeText(modelPath)} />
      </div>
    );
  }

  renderPyfuncCodeSnippet() {
    if (this.state.loader_module === 'mlflow.spark') {
      return this.renderMlflowSparkCodeSnippet();
    }
    const modelPath = this.modelUri;
    return (
      <>
        <Title level={3}>
          <FormattedMessage
            defaultMessage="Make Predictions"
            description="Heading text for the prediction section on the registered model from the experiment run"
          />
        </Title>
        <div className="artifact-logged-model-view-code-content">
          {this.renderPandasDataFramePrediction(modelPath)}
          <Text>
            <FormattedMessage
              defaultMessage="Predict on a Spark DataFrame:"
              description="Section heading to display the code block on how we can use registered model to predict using spark DataFrame"
            />
          </Text>
          <ShowArtifactCodeSnippet code={this.sparkDataFrameCodeText(modelPath)} />
        </div>
      </>
    );
  }

  renderMlflowSparkCodeSnippet() {
    const modelPath = this.modelUri;
    return (
      <>
        <Title level={3}>
          <FormattedMessage
            defaultMessage="Make Predictions"
            description="Heading text for the prediction section on the registered model from the experiment run"
          />
        </Title>
        <div className="artifact-logged-model-view-code-content">
          {this.renderPandasDataFramePrediction(modelPath)}
          <ShowArtifactCodeSnippet code={this.mlflowSparkCodeText(modelPath)} />
        </div>
      </>
    );
  }

  renderModelPredict(modelPath: any) {
    return (
      <div css={{ marginBottom: 16 }}>
        <Text>
          <FormattedMessage
            defaultMessage="Run the following code to validate model inference works on the example input data and logged model dependencies, prior to deploying it to a serving endpoint"
            description="Section heading to display the code block on how we can validate a model locally prior to serving"
          />
        </Text>
        <ShowArtifactCodeSnippet code={this.validateModelPredict(modelPath)} />
      </div>
    );
  }

  renderModelPredictCodeSnippet() {
    const modelPath = this.modelUri;
    return (
      <>
        <Title level={3}>
          <FormattedMessage
            defaultMessage="Validate the model before deployment"
            description="Heading text for validating the model before deploying it for serving"
          />
        </Title>
        <div className="artifact-logged-model-view-code-content">{this.renderModelPredict(modelPath)}</div>
      </>
    );
  }

  renderRawToggle() {
    return (
      <Button
        componentId="mlflow.artifact-logged-model.show-raw"
        type="tertiary"
        onClick={() => this.setState(({ showRaw }: { showRaw: boolean }) => ({ showRaw: !showRaw }))}
      >
        {this.state.showRaw ? (
          <FormattedMessage
            defaultMessage="Show model details"
            description="Switch from raw MLmodel YAML to the model preview"
          />
        ) : (
          <FormattedMessage
            defaultMessage="Show raw YAML"
            description="Switch from the model preview to the raw MLmodel file"
          />
        )}
      </Button>
    );
  }

  render() {
    if (this.state.loading) {
      return <ArtifactViewSkeleton className="artifact-logged-model-view-loading" />;
    } else if (this.state.rawContent !== undefined && (this.state.showRaw || this.state.error)) {
      return (
        <div css={{ display: 'flex', flex: 1, flexDirection: 'column', minHeight: 0 }}>
          {!this.state.error && this.state.rawContent.length <= VERY_LARGE_ARTIFACT_SIZE && this.renderRawToggle()}
          <ShowArtifactTextView
            {...this.props}
            size={this.state.rawContent.length}
            getArtifact={async () => this.state.rawContent}
          />
        </div>
      );
    } else if (this.state.error) {
      return (
        <ArtifactViewErrorState
          error={this.state.error}
          className="artifact-logged-model-view-error"
          description={
            <FormattedMessage
              defaultMessage="Couldn't load model information due to an error."
              description="Error state text when the model artifact was unable to load"
            />
          }
        />
      );
    } else {
      const { isLoggedModelsMode, isMLmodelFile, path } = this.props;
      const isNestedLoggedModel = isLoggedModelsMode && isMLmodelFile && path.includes('/');
      const flavor = isNestedLoggedModel ? undefined : this.state.flavor;
      const showRegistryText = !isLoggedModelsMode && (!isMLmodelFile || this.props.registeredModelLink);
      return (
        <div className="mlflow-ShowArtifactPage">
          <div className="mlflow-show-artifact-logged-model-view">
            <div
              className="artifact-logged-model-view-header"
              style={{ marginTop: 16, marginBottom: 16, marginLeft: 16 }}
            >
              {this.props.isMLmodelFile && this.renderRawToggle()}
              <Title level={2}>
                <FormattedMessage defaultMessage="MLflow Model" description="Heading text for mlflow model artifact" />
              </Title>
              {flavor === 'pyfunc' ? (
                <FormattedMessage
                  defaultMessage="The code snippets below demonstrate how to make predictions using the logged model."
                  description="Subtext heading explaining the below section of the model artifact view on how users can prediction using the registered logged model"
                />
              ) : flavor ? (
                <FormattedMessage
                  defaultMessage="The code snippets below demonstrate how to load the logged model."
                  description="Subtext heading explaining the below section of the model artifact view on how users can load the registered logged model"
                />
              ) : null}{' '}
              {showRegistryText && this.renderModelRegistryText()}
            </div>
            <hr />
            <div css={{ display: 'flex', flexWrap: 'wrap', gap: 16, paddingInline: 16 }}>
              <div className="artifact-logged-model-view-schema-table" css={{ flex: '1 1 320px', minWidth: 0 }}>
                <Title level={3}>
                  <FormattedMessage
                    defaultMessage="Model schema"
                    description="Heading text for the model schema of the registered model from the experiment run"
                  />
                </Title>
                <div className="content">
                  <Text>
                    <FormattedMessage
                      defaultMessage="Input and output schema for your model. <link>Learn more</link>"
                      description="Input and output params of the model that is registered from the experiment run"
                      values={{
                        link: (
                          chunks: any, // Reported during ESLint upgrade
                        ) => (
                          // eslint-disable-next-line react/jsx-no-target-blank
                          <a href={ModelSignatureUrl} target="_blank">
                            {chunks}
                          </a>
                        ),
                      }}
                    />
                  </Text>
                </div>
                <div style={{ marginTop: 12 }}>
                  <SchemaTable
                    schema={{ inputs: this.state.inputs, outputs: this.state.outputs }}
                    defaultExpandAllRows
                  />
                </div>
              </div>
              {flavor && (
                <div className="artifact-logged-model-view-code-group" css={{ flex: '1 1 320px', minWidth: 0 }}>
                  {this.renderModelPredictCodeSnippet()}
                  {flavor === 'pyfunc' ? this.renderPyfuncCodeSnippet() : this.renderNonPyfuncCodeSnippet()}
                </div>
              )}
            </div>
          </div>
        </div>
      );
    }
  }

  /** Fetches artifacts and updates component state with the result */
  fetchLoggedModelMetadata() {
    const requestId = ++this.artifactRequestId;
    this.setState({ loading: true, error: undefined, rawContent: undefined, showRaw: false });
    const {
      artifactRootUri,
      getArtifact = getArtifactContent,
      isMLmodelFile,
      isLoggedModelsMode,
      loggedModelId,
      path,
      runUuid,
    } = this.props;
    const MLModelArtifactPath = isMLmodelFile ? path : `${path}/${MLMODEL_FILE_NAME}`;

    fetchArtifactUnified(
      {
        path: MLModelArtifactPath,
        runUuid,
        artifactRootUri,
        isLoggedModelsMode,
        loggedModelId,
      },
      getArtifact,
    )
      .then((response: any) => {
        if (requestId !== this.artifactRequestId) return;
        if (isMLmodelFile) {
          this.setState({ rawContent: response });
          if (response.length > VERY_LARGE_ARTIFACT_SIZE) {
            this.setState({ showRaw: true, loading: false });
            return;
          }
        }
        const parsedJson = yaml.safeLoad(response);
        if (parsedJson.signature) {
          const inputs = Array.isArray(parsedJson.signature.inputs)
            ? parsedJson.signature.inputs
            : JSON.parse(parsedJson.signature.inputs || '[]');

          const outputs = Array.isArray(parsedJson.signature.outputs)
            ? parsedJson.signature.outputs
            : JSON.parse(parsedJson.signature.outputs || '[]');

          if (!Array.isArray(inputs) || !Array.isArray(outputs)) {
            throw new Error('Invalid model signature');
          }
          this.setState({ inputs, outputs });
        } else {
          this.setState({ inputs: '', outputs: '' });
        }
        if (parsedJson.flavors.mleap) {
          this.setState({ flavor: 'mleap' });
        } else if (parsedJson.flavors.python_function) {
          this.setState({
            flavor: 'pyfunc',
            loader_module: parsedJson.flavors.python_function.loader_module,
          });
        } else {
          this.setState({ flavor: Object.keys(parsedJson.flavors)[0] });
        }
        this.setState({ loading: false, hasInputExample: Boolean(parsedJson.saved_input_example_info?.artifact_path) });
      })
      .catch((error: any) => {
        if (requestId !== this.artifactRequestId) return;
        this.setState({ error: error, loading: false });
      });
  }
}

export default injectIntl(ShowArtifactLoggedModelViewImpl);
