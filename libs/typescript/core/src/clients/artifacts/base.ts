import { TraceData } from '../../core/entities/trace_data';
import { TraceInfo } from '../../core/entities/trace_info';

export interface UploadTraceDataOptions {
  /**
   * For `s3://` artifact locations, the S3 endpoint to write to in place of
   * `MLFLOW_S3_ENDPOINT_URL` of the current process. An empty string selects the default AWS
   * endpoint.
   */
  s3EndpointUrl?: string;
}

export interface ArtifactsClient {
  uploadTraceData(
    traceInfo: TraceInfo,
    traceData: TraceData,
    options?: UploadTraceDataOptions,
  ): Promise<void>;
  downloadTraceData(traceInfo: TraceInfo): Promise<TraceData>;
}
