import base64
import hashlib
import json
import logging
import os
import posixpath
import urllib.parse
from datetime import datetime, timezone
from functools import lru_cache
from io import BytesIO
from mimetypes import guess_type
from pathlib import Path
from typing import BinaryIO

from mlflow.entities import FileInfo
from mlflow.entities.multipart_upload import (
    CreateMultipartUploadResponse,
    MultipartUploadCredential,
)
from mlflow.entities.presigned_download import PresignedDownloadUrlResponse
from mlflow.environment_variables import (
    MLFLOW_BOTO_CLIENT_ADDRESSING_STYLE,
    MLFLOW_S3_ENDPOINT_URL,
    MLFLOW_S3_EXPECTED_BUCKET_OWNER,
    MLFLOW_S3_IGNORE_TLS,
    MLFLOW_S3_UPLOAD_EXTRA_ARGS,
)
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import (
    INTERNAL_ERROR,
    NOT_IMPLEMENTED,
    PERMISSION_DENIED,
    RESOURCE_DOES_NOT_EXIST,
    UNAUTHENTICATED,
)
from mlflow.store.artifact.artifact_repo import (
    ArtifactRepository,
    MultipartDownloadMixin,
    MultipartUploadMixin,
    PresignedUploadMixin,
    _is_object_key_within_path,
    _validate_multipart_upload_num_parts,
)
from mlflow.tracing.utils.suppression import _IN_TRACE_EXPORT
from mlflow.utils.file_utils import relative_path_to_artifact_path

_logger = logging.getLogger(__name__)

_MAX_CACHE_SECONDS = 300
# https://docs.aws.amazon.com/AmazonS3/latest/userguide/qfacts.html
_S3_MAX_NUM_PARTS = 10_000

BOTO_TO_MLFLOW_ERROR = {
    "AccessDenied": PERMISSION_DENIED,
    "NoSuchBucket": RESOURCE_DOES_NOT_EXIST,
    "NoSuchKey": RESOURCE_DOES_NOT_EXIST,
    "InvalidAccessKeyId": UNAUTHENTICATED,
    "SignatureDoesNotMatch": UNAUTHENTICATED,
    # HEAD responses (e.g. head_object) carry no error body, so botocore reports the
    # bare HTTP status code instead of an S3 error code.
    "403": PERMISSION_DENIED,
    "404": RESOURCE_DOES_NOT_EXIST,
}

# Maps boto3 put_object parameter names to their HTTP header equivalents.
# Used by create_presigned_upload_url() to build the headers dict that clients
# must include in the presigned PUT request.
_S3_PARAM_TO_HEADER = {
    "ACL": "x-amz-acl",
    "CacheControl": "Cache-Control",
    "ContentDisposition": "Content-Disposition",
    "ContentEncoding": "Content-Encoding",
    "ContentLanguage": "Content-Language",
    "ExpectedBucketOwner": "x-amz-expected-bucket-owner",
    "Expires": "Expires",
    "GrantFullControl": "x-amz-grant-full-control",
    "GrantRead": "x-amz-grant-read",
    "GrantReadACP": "x-amz-grant-read-acp",
    "GrantWriteACP": "x-amz-grant-write-acp",
    "ObjectLockLegalHoldStatus": "x-amz-object-lock-legal-hold",
    "ObjectLockMode": "x-amz-object-lock-mode",
    "ObjectLockRetainUntilDate": "x-amz-object-lock-retain-until-date",
    "RequestPayer": "x-amz-request-payer",
    "ChecksumAlgorithm": "x-amz-sdk-checksum-algorithm",
    "SSECustomerAlgorithm": "x-amz-server-side-encryption-customer-algorithm",
    "SSECustomerKey": "x-amz-server-side-encryption-customer-key",
    "SSECustomerKeyMD5": "x-amz-server-side-encryption-customer-key-MD5",
    "SSEKMSEncryptionContext": "x-amz-server-side-encryption-context",
    "SSEKMSKeyId": "x-amz-server-side-encryption-aws-kms-key-id",
    "ServerSideEncryption": "x-amz-server-side-encryption",
    "StorageClass": "x-amz-storage-class",
    "Tagging": "x-amz-tagging",
    "WebsiteRedirectLocation": "x-amz-website-redirect-location",
}

_S3_MULTIPART_REQUEST_ARGS = {
    "ExpectedBucketOwner",
    "RequestPayer",
    "SSECustomerAlgorithm",
    "SSECustomerKey",
    "SSECustomerKeyMD5",
}


def _normalize_sse_customer_args(upload_part_args):
    """Match Botocore's SSE-C header transformation for multipart requests."""
    if "SSECustomerKey" not in upload_part_args or "SSECustomerKeyMD5" in upload_part_args:
        return upload_part_args

    key = upload_part_args["SSECustomerKey"]
    key_bytes = key.encode("utf-8") if isinstance(key, str) else key
    return {
        **upload_part_args,
        "SSECustomerKey": base64.b64encode(key_bytes).decode("utf-8"),
        "SSECustomerKeyMD5": base64.b64encode(
            hashlib.md5(key_bytes, usedforsecurity=False).digest()
        ).decode("utf-8"),
    }


def _reject_sse_customer_key_for_presigned_transfer(extra_args):
    if extra_args and "SSECustomerKey" in extra_args:
        _logger.error(
            "Presigned S3 transfers cannot be used with SSECustomerKey in "
            "MLFLOW_S3_UPLOAD_EXTRA_ARGS because they would disclose the key to clients. "
            "Remove SSECustomerKey to use presigned transfers."
        )
        raise MlflowException(
            "Presigned artifact transfers are unavailable.", error_code=NOT_IMPLEMENTED
        )


def _get_utcnow_timestamp():
    return datetime.now(timezone.utc).timestamp()


def _hoist_expected_bucket_owner(request, **kwargs):
    """Make ``ExpectedBucketOwner`` usable from a top-level browser navigation.

    For a presigned GET, botocore serializes ``ExpectedBucketOwner`` as the
    ``x-amz-expected-bucket-owner`` request header and signs it, leaving the owner value out
    of the URL (``X-Amz-SignedHeaders=host;x-amz-expected-bucket-owner``). A browser
    navigating directly to the URL cannot attach that header, so S3 rejects it with
    ``SignatureDoesNotMatch``. Moving the value into the signed query before signing keeps the
    owner enforced (it is covered by the SigV4 signature and cannot be tampered with) while the
    browser needs no custom header (``X-Amz-SignedHeaders=host``). Presign-only, so regular S3
    calls are unaffected.
    """
    if not request.context.get("is_presign_request"):
        return
    if owner := request.headers.get("x-amz-expected-bucket-owner"):
        del request.headers["x-amz-expected-bucket-owner"]
        request.params["x-amz-expected-bucket-owner"] = owner


def _attachment_content_disposition(filename):
    """Build an RFC 6266 ``attachment`` Content-Disposition value for ``filename``.

    Printable-ASCII filenames use the plain ``filename=`` parameter (quoted-string
    form, with ``\\`` and ``"`` escaped). Anything else — non-ASCII names (RFC 5987)
    or names containing control characters, which must never reach a header value
    verbatim — uses the percent-encoded ``filename*=UTF-8''...`` extended parameter,
    which browsers decode natively.
    """
    if not filename.isascii() or not filename.isprintable():
        return f"attachment; filename*=UTF-8''{urllib.parse.quote(filename)}"
    escaped = filename.replace("\\", "\\\\").replace('"', '\\"')
    return f'attachment; filename="{escaped}"'


@lru_cache(maxsize=64)
def _cached_get_s3_client(
    signature_version,
    addressing_style,
    s3_endpoint_url,
    verify,
    timestamp,
    access_key_id=None,
    secret_access_key=None,
    session_token=None,
    region_name=None,
):
    """Returns a boto3 client, caching to avoid extra boto3 verify calls.

    This method is outside of the S3ArtifactRepository as it is
    agnostic and could be used by other instances.

    `maxsize` set to avoid excessive memory consumption in the case
    a user has dynamic endpoints (intentionally or as a bug).

    Some of the boto3 endpoint urls, in very edge cases, might expire
    after twelve hours as that is the current expiration time. To ensure
    we throw an error on verification instead of using an expired endpoint
    we utilise the `timestamp` parameter to invalidate cache.
    """
    import boto3
    from botocore.client import Config

    # Making it possible to access public S3 buckets
    # Workaround for https://github.com/boto/botocore/issues/2442
    if signature_version.lower() == "unsigned":
        from botocore import UNSIGNED

        signature_version = UNSIGNED

    s3_client = boto3.client(
        "s3",
        config=Config(
            signature_version=signature_version, s3={"addressing_style": addressing_style}
        ),
        endpoint_url=s3_endpoint_url,
        verify=verify,
        aws_access_key_id=access_key_id,
        aws_secret_access_key=secret_access_key,
        aws_session_token=session_token,
        region_name=region_name,
    )
    # Move a signed ``ExpectedBucketOwner`` from a request header into the presigned query so
    # presigned GET URLs are usable from a top-level browser navigation. See
    # _hoist_expected_bucket_owner for details.
    s3_client.meta.events.register(
        "before-sign.s3.GetObject",
        _hoist_expected_bucket_owner,
        unique_id="mlflow-hoist-expected-bucket-owner",
    )
    return s3_client


def _get_s3_client(
    addressing_style=None,
    access_key_id=None,
    secret_access_key=None,
    session_token=None,
    region_name=None,
    s3_endpoint_url=None,
):
    if not s3_endpoint_url:
        s3_endpoint_url = MLFLOW_S3_ENDPOINT_URL.get()
    do_verify = not MLFLOW_S3_IGNORE_TLS.get()

    # The valid verify argument value is None/False/path to cert bundle file, See
    # https://github.com/boto/boto3/blob/73865126cad3938ca80a2f567a1c79cb248169a7/
    # boto3/session.py#L212
    verify = None if do_verify else False

    # NOTE: If you need to specify this env variable, please file an issue at
    # https://github.com/mlflow/mlflow/issues so we know your use-case!
    signature_version = os.environ.get("MLFLOW_EXPERIMENTAL_S3_SIGNATURE_VERSION", "s3v4")

    # Invalidate cache every `_MAX_CACHE_SECONDS`
    timestamp = int(_get_utcnow_timestamp() / _MAX_CACHE_SECONDS)

    if not addressing_style:
        addressing_style = MLFLOW_BOTO_CLIENT_ADDRESSING_STYLE.get()

    return _cached_get_s3_client(
        signature_version,
        addressing_style,
        s3_endpoint_url,
        verify,
        timestamp,
        access_key_id=access_key_id,
        secret_access_key=secret_access_key,
        session_token=session_token,
        region_name=region_name,
    )


def _file_is_directory_marker(file_path, file_size):
    """Check if a file is a standard S3 directory marker."""
    return file_size == 0 and bool(file_path) and file_path.endswith("/")


class S3ArtifactRepository(
    ArtifactRepository, MultipartUploadMixin, MultipartDownloadMixin, PresignedUploadMixin
):
    """
    Stores artifacts on Amazon S3.

    This repository provides MLflow artifact storage using Amazon S3 as the backend.
    It supports both single-file uploads and multipart uploads for large files,
    with automatic content type detection and configurable upload parameters.

    The repository uses boto3 for S3 operations and supports various authentication
    methods including AWS credentials, IAM roles, and environment variables.

    Environment Variables:
        AWS_ACCESS_KEY_ID: AWS access key ID for authentication
        AWS_SECRET_ACCESS_KEY: AWS secret access key for authentication
        AWS_SESSION_TOKEN: AWS session token for temporary credentials
        AWS_DEFAULT_REGION: Default AWS region for S3 operations
        MLFLOW_S3_ENDPOINT_URL: Custom S3 endpoint URL (for S3-compatible storage)
        MLFLOW_S3_IGNORE_TLS: Set to 'true' to disable TLS verification
        MLFLOW_S3_UPLOAD_EXTRA_ARGS: JSON string of extra arguments for S3 uploads
        MLFLOW_BOTO_CLIENT_ADDRESSING_STYLE: S3 addressing style ('path' or 'virtual')

    Note:
        This class inherits from ArtifactRepository, MultipartUploadMixin, and
        MultipartDownloadMixin, providing full artifact management capabilities
        including efficient large file uploads and multipart downloads.
    """

    def __init__(
        self,
        artifact_uri: str,
        access_key_id=None,
        secret_access_key=None,
        session_token=None,
        tracking_uri: str | None = None,
        registry_uri: str | None = None,
    ) -> None:
        """
        Initialize an S3 artifact repository.

        Args:
            artifact_uri: S3 URI in the format 's3://bucket-name/path/to/artifacts'.
                The URI must be a valid S3 URI with a bucket that exists and is accessible.
            access_key_id: Optional AWS access key ID. If None, uses default AWS credential
                resolution (environment variables, IAM roles, etc.).
            secret_access_key: Optional AWS secret access key. Must be provided if
                access_key_id is provided.
            session_token: Optional AWS session token for temporary credentials.
                Used with STS tokens or IAM roles.
            tracking_uri: Optional URI for the MLflow tracking server.
                If None, uses the current tracking URI context.
            registry_uri: Optional URI for the MLflow model registry.
                If None, uses the current registry URI context.
        """
        super().__init__(artifact_uri, tracking_uri, registry_uri)
        self._access_key_id = access_key_id
        self._secret_access_key = secret_access_key
        self._session_token = session_token
        self._bucket_owner_params = (
            {"ExpectedBucketOwner": owner}
            if (owner := MLFLOW_S3_EXPECTED_BUCKET_OWNER.get())
            else {}
        )

    def _get_s3_client(self):
        return _get_s3_client(
            access_key_id=self._access_key_id,
            secret_access_key=self._secret_access_key,
            session_token=self._session_token,
        )

    def parse_s3_compliant_uri(self, uri):
        """
        Parse an S3 URI into bucket and path components.

        Args:
            uri: S3 URI in the format 's3://bucket-name/path/to/object'

        Returns:
            A tuple containing (bucket_name, object_path) where:
            - bucket_name: The S3 bucket name
            - object_path: The path within the bucket (without leading slash)
        """
        parsed = urllib.parse.urlparse(uri)
        if parsed.scheme != "s3":
            raise Exception(f"Not an S3 URI: {uri}")
        path = parsed.path
        path = path.removeprefix("/")
        return parsed.netloc, path

    @staticmethod
    def get_s3_file_upload_extra_args():
        """
        Get additional S3 upload arguments from environment variables.

        Returns:
            Dictionary of extra arguments for S3 uploads, or None if not configured.
            These arguments are passed to boto3's upload_file method.

        Environment Variables:
            MLFLOW_S3_UPLOAD_EXTRA_ARGS: JSON string containing extra arguments
                for S3 uploads (e.g., '{"ServerSideEncryption": "AES256"}')
        """
        if s3_file_upload_extra_args := MLFLOW_S3_UPLOAD_EXTRA_ARGS.get():
            return json.loads(s3_file_upload_extra_args)
        else:
            return None

    def _upload_file(self, s3_client, local_file, bucket, key):
        extra_args = self._get_upload_extra_args(local_file)
        config = {}
        if _IN_TRACE_EXPORT.get():
            from boto3.s3.transfer import TransferConfig

            # s3transfer's worker threads don't inherit the suppressed-instrumentation context
            # that trace export runs in. Without threads, large files still use multipart.
            config["Config"] = TransferConfig(use_threads=False)
        s3_client.upload_file(
            Filename=local_file, Bucket=bucket, Key=key, ExtraArgs=extra_args, **config
        )

    def _get_upload_extra_args(self, local_file):
        extra_args = {}
        guessed_type, guessed_encoding = guess_type(local_file)
        if guessed_type is not None:
            extra_args["ContentType"] = guessed_type
        if guessed_encoding is not None:
            extra_args["ContentEncoding"] = guessed_encoding
        extra_args.update(self._bucket_owner_params)
        environ_extra_args = self.get_s3_file_upload_extra_args()
        if environ_extra_args is not None:
            extra_args.update(environ_extra_args)
        return extra_args

    def log_artifact(self, local_file, artifact_path=None):
        """
        Log a local file as an artifact to S3.

        This method uploads a single file to S3 with automatic content type detection
        and optional extra upload arguments from environment variables.

        Args:
            local_file: Absolute path to the local file to upload. The file must
                exist and be readable.
            artifact_path: Optional relative path within the S3 bucket where the
                artifact should be stored. If None, the file is stored in the root
                of the configured S3 path. Use forward slashes (/) for path separators.
        """
        (bucket, dest_path) = self.parse_s3_compliant_uri(self.artifact_uri)
        if artifact_path:
            dest_path = posixpath.join(dest_path, artifact_path)
        dest_path = posixpath.join(dest_path, os.path.basename(local_file))
        self._upload_file(
            s3_client=self._get_s3_client(), local_file=local_file, bucket=bucket, key=dest_path
        )

    def log_artifacts(self, local_dir, artifact_path=None):
        """
        Log all files in a local directory as artifacts to S3.

        This method recursively uploads all files in the specified directory,
        preserving the directory structure in S3. Each file is uploaded with
        automatic content type detection.

        Args:
            local_dir: Absolute path to the local directory containing files to upload.
                The directory must exist and be readable.
            artifact_path: Optional relative path within the S3 bucket where the
                artifacts should be stored. If None, files are stored in the root
                of the configured S3 path. Use forward slashes (/) for path separators.
        """
        (bucket, dest_path) = self.parse_s3_compliant_uri(self.artifact_uri)
        if artifact_path:
            dest_path = posixpath.join(dest_path, artifact_path)
        s3_client = self._get_s3_client()
        local_dir = os.path.abspath(local_dir)
        for root, _, filenames in os.walk(local_dir):
            upload_path = dest_path
            if root != local_dir:
                rel_path = os.path.relpath(root, local_dir)
                rel_path = relative_path_to_artifact_path(rel_path)
                upload_path = posixpath.join(dest_path, rel_path)

            for f in filenames:
                self._upload_file(
                    s3_client=s3_client,
                    local_file=os.path.join(root, f),
                    bucket=bucket,
                    key=posixpath.join(upload_path, f),
                )

    def upload_archived_trace_data_bytes(self, data: bytes) -> None:
        self._upload_archived_trace_data_fileobj(BytesIO(data))

    def _upload_archived_trace_data_file(self, local_file: Path) -> None:
        # Subclasses that only override the bytes hook must keep receiving the payload through it.
        if (
            type(self).upload_archived_trace_data_bytes
            is not S3ArtifactRepository.upload_archived_trace_data_bytes
        ):
            self.upload_archived_trace_data_bytes(local_file.read_bytes())
            return
        with local_file.open("rb") as f:
            self._upload_archived_trace_data_fileobj(f)

    def _upload_archived_trace_data_fileobj(self, fileobj: BinaryIO) -> None:
        from mlflow.tracing.otel.otel_archival import TRACE_ARCHIVAL_FILENAME

        (bucket, dest_path) = self.parse_s3_compliant_uri(self.artifact_uri)
        key = posixpath.join(dest_path, TRACE_ARCHIVAL_FILENAME)
        extra_args = {"ContentType": "application/octet-stream"}
        extra_args.update(self._bucket_owner_params)
        environ_extra_args = self.get_s3_file_upload_extra_args()
        if environ_extra_args is not None:
            extra_args.update(environ_extra_args)
        self._get_s3_client().upload_fileobj(
            Fileobj=fileobj,
            Bucket=bucket,
            Key=key,
            ExtraArgs=extra_args,
        )

    def _iterate_s3_paginated_results(self, bucket, prefix):
        """
        Iterate over paginated S3 list_objects_v2 results with error handling.

        This helper method isolates the S3 client operations that can raise ClientError
        and provides appropriate error handling and mapping to MLflow exceptions.
        The ClientError can occur during both paginator setup and iteration, because
        the botocore library makes lazy calls.

        Args:
            bucket: S3 bucket name
            prefix: S3 prefix to list objects under

        Yields:
            Individual result pages from S3 list_objects_v2 operation

        Raises:
            MlflowException: If S3 client operations fail
        """
        from botocore.exceptions import ClientError

        try:
            s3_client = self._get_s3_client()
            paginator = s3_client.get_paginator("list_objects_v2")
            results = paginator.paginate(
                Bucket=bucket, Prefix=prefix, Delimiter="/", **self._bucket_owner_params
            )
            for result in results:
                yield result
        except ClientError as error:
            error_code = error.response["Error"]["Code"]
            mlflow_error_code = BOTO_TO_MLFLOW_ERROR.get(error_code, INTERNAL_ERROR)
            error_message = error.response["Error"]["Message"]
            raise MlflowException(
                f"Failed to list artifacts in {self.artifact_uri}: {error_message}",
                error_code=mlflow_error_code,
            )

    def list_artifacts(self, path=None):
        """
        List all artifacts directly under the specified S3 path.

        This method uses S3's list_objects_v2 API with pagination to efficiently
        list artifacts. It treats S3 prefixes as directories and returns both
        files and directories as FileInfo objects.

        Args:
            path: Optional relative path within the S3 bucket to list. If None,
                lists artifacts in the root of the configured S3 path. If the path
                refers to a single file, returns an empty list per MLflow convention.

        Returns:
            A list of FileInfo objects representing artifacts directly under the
            specified path. Each FileInfo contains:
            - path: Relative path of the artifact from the repository root
            - is_dir: True if the artifact represents a directory (S3 prefix)
            - file_size: Size in bytes for files, None for directories
        """
        (bucket, artifact_path) = self.parse_s3_compliant_uri(self.artifact_uri)
        dest_path = artifact_path
        if path:
            dest_path = posixpath.join(dest_path, path)
        dest_path = dest_path.rstrip("/") if dest_path else ""
        infos = []
        prefix = dest_path + "/" if dest_path else ""
        for result in self._iterate_s3_paginated_results(bucket, prefix):
            # Subdirectories will be listed as "common prefixes"
            # due to the way we made the request
            for obj in result.get("CommonPrefixes", []):
                subdir_path = obj.get("Prefix")
                self._verify_listed_object_contains_artifact_path_prefix(
                    listed_object_path=subdir_path, artifact_path=artifact_path
                )
                subdir_rel_path = posixpath.relpath(path=subdir_path, start=artifact_path)
                subdir_rel_path = subdir_rel_path.removesuffix("/")
                infos.append(FileInfo(subdir_rel_path, True, None))
            # Objects listed directly will be files
            for obj in result.get("Contents", []):
                file_path = obj.get("Key")
                self._verify_listed_object_contains_artifact_path_prefix(
                    listed_object_path=file_path, artifact_path=artifact_path
                )
                file_size = int(obj.get("Size"))
                if _file_is_directory_marker(file_path, file_size):
                    continue

                file_rel_path = posixpath.relpath(path=file_path, start=artifact_path)
                infos.append(FileInfo(file_rel_path, False, file_size))
        return sorted(infos, key=lambda f: f.path)

    @staticmethod
    def _verify_listed_object_contains_artifact_path_prefix(listed_object_path, artifact_path):
        if not listed_object_path.startswith(artifact_path):
            raise MlflowException(
                "The path of the listed S3 object does not begin with the specified"
                f" artifact path. Artifact path: {artifact_path}. Object path:"
                f" {listed_object_path}."
            )

    def _download_file(self, remote_file_path, local_path):
        """
        Download a file from S3 to the local filesystem.

        This method downloads a single file from S3 to the specified local path.
        It's used internally by the download_artifacts method.

        Args:
            remote_file_path: Relative path of the file within the S3 bucket,
                relative to the repository's root path.
            local_path: Absolute path where the file should be saved locally.
                The parent directory must exist.
        """
        from botocore.exceptions import ClientError

        (bucket, s3_root_path) = self.parse_s3_compliant_uri(self.artifact_uri)
        s3_full_path = posixpath.join(s3_root_path, remote_file_path)
        s3_client = self._get_s3_client()
        download_args = _normalize_sse_customer_args({
            name: value
            for name, value in (self.get_s3_file_upload_extra_args() or {}).items()
            if name
            in {"SSECustomerAlgorithm", "SSECustomerKey", "SSECustomerKeyMD5", "RequestPayer"}
        })
        download_args.update(self._bucket_owner_params)
        download_kwargs = {"ExtraArgs": download_args} if download_args else {}
        try:
            s3_client.download_file(bucket, s3_full_path, local_path, **download_kwargs)
        except ClientError as error:
            error_code = error.response["Error"]["Code"]
            mlflow_error_code = BOTO_TO_MLFLOW_ERROR.get(error_code, INTERNAL_ERROR)
            error_message = error.response["Error"]["Message"]
            raise MlflowException(
                f"Failed to download s3://{bucket}/{s3_full_path}: {error_message}",
                error_code=mlflow_error_code,
            ) from error

    def delete_artifacts(self, artifact_path=None):
        (bucket, dest_path) = self.parse_s3_compliant_uri(self.artifact_uri)
        if artifact_path:
            dest_path = posixpath.join(dest_path, artifact_path)

        dest_path = dest_path.rstrip("/") if dest_path else ""
        s3_client = self._get_s3_client()
        paginator = s3_client.get_paginator("list_objects_v2")
        results = paginator.paginate(Bucket=bucket, Prefix=dest_path, **self._bucket_owner_params)
        for result in results:
            keys = []
            for to_delete_obj in result.get("Contents", []):
                file_path = to_delete_obj.get("Key")
                self._verify_listed_object_contains_artifact_path_prefix(
                    listed_object_path=file_path, artifact_path=dest_path
                )
                if _is_object_key_within_path(file_path, dest_path):
                    keys.append({"Key": file_path})
            if keys:
                s3_client.delete_objects(
                    Bucket=bucket, Delete={"Objects": keys}, **self._bucket_owner_params
                )

    def create_multipart_upload(self, local_file, num_parts=1, artifact_path=None):
        """
        Initiate a multipart upload for efficient large file uploads to S3.

        This method creates a multipart upload session in S3 and generates
        presigned URLs for uploading each part. This is more efficient than
        single-part uploads for large files and provides better error recovery.

        Args:
            local_file: Absolute path to the local file to upload. The file must
                exist and be readable.
            num_parts: Number of parts to split the upload into. Must be between
                1 and 10,000 (S3 limit). More parts allow greater parallelism
                but increase overhead.
            artifact_path: Optional relative path within the S3 bucket where the
                artifact should be stored. If None, the file is stored in the root
                of the configured S3 path.

        Returns:
            CreateMultipartUploadResponse containing:
            - credentials: List of MultipartUploadCredential objects with presigned URLs
            - upload_id: S3 upload ID for tracking this multipart upload
        """
        (bucket, dest_path) = self.parse_s3_compliant_uri(self.artifact_uri)
        if artifact_path:
            dest_path = posixpath.join(dest_path, artifact_path)
        dest_path = posixpath.join(dest_path, os.path.basename(local_file))
        upload_extra_args = self._get_upload_extra_args(local_file)
        _reject_sse_customer_key_for_presigned_transfer(upload_extra_args)
        if "ChecksumAlgorithm" in upload_extra_args:
            _logger.error(
                "Presigned multipart uploads do not support ChecksumAlgorithm in "
                "MLFLOW_S3_UPLOAD_EXTRA_ARGS. Remove this option or upload directly to S3 "
                "with a client that computes and submits checksums for every part."
            )
            raise MlflowException(
                "Presigned artifact transfers are unavailable.", error_code=NOT_IMPLEMENTED
            )
        _validate_multipart_upload_num_parts(num_parts, _S3_MAX_NUM_PARTS)
        s3_client = self._get_s3_client()
        create_allowed_args = s3_client.meta.service_model.operation_model(
            "CreateMultipartUpload"
        ).input_shape.members
        create_response = s3_client.create_multipart_upload(
            Bucket=bucket,
            Key=dest_path,
            **{
                key: value for key, value in upload_extra_args.items() if key in create_allowed_args
            },
        )
        upload_id = create_response["UploadId"]
        upload_part_args = _normalize_sse_customer_args({
            key: value
            for key, value in upload_extra_args.items()
            if key in _S3_MULTIPART_REQUEST_ARGS
        })
        upload_part_headers = {
            _S3_PARAM_TO_HEADER[key]: str(value) for key, value in upload_part_args.items()
        }
        credentials = []
        for i in range(1, num_parts + 1):  # part number must be in [1, 10000]
            url = s3_client.generate_presigned_url(
                "upload_part",
                Params={
                    "Bucket": bucket,
                    "Key": dest_path,
                    "PartNumber": i,
                    "UploadId": upload_id,
                    **upload_part_args,
                },
            )
            credentials.append(
                MultipartUploadCredential(
                    url=url,
                    part_number=i,
                    headers=upload_part_headers,
                )
            )
        return CreateMultipartUploadResponse(
            credentials=credentials,
            upload_id=upload_id,
        )

    def complete_multipart_upload(self, local_file, upload_id, parts=None, artifact_path=None):
        """
        Complete a multipart upload by combining all parts into a single S3 object.

        This method should be called after all parts have been successfully uploaded
        using the presigned URLs from create_multipart_upload. It tells S3 to combine
        all the parts into the final object.

        Args:
            local_file: Absolute path to the local file that was uploaded. Must match
                the local_file used in create_multipart_upload.
            upload_id: The S3 upload ID returned by create_multipart_upload.
            parts: List of MultipartUploadPart objects containing metadata for each
                successfully uploaded part. Must include part_number and etag for each part.
                Parts must be provided in order (part 1, part 2, etc.).
            artifact_path: Optional relative path where the artifact should be stored.
                Must match the artifact_path used in create_multipart_upload.
        """
        (bucket, dest_path) = self.parse_s3_compliant_uri(self.artifact_uri)
        if artifact_path:
            dest_path = posixpath.join(dest_path, artifact_path)
        dest_path = posixpath.join(dest_path, os.path.basename(local_file))
        parts = [{"PartNumber": part.part_number, "ETag": part.etag} for part in parts]
        s3_client = self._get_s3_client()
        complete_args = _normalize_sse_customer_args({
            key: value
            for key, value in self._get_upload_extra_args(local_file).items()
            if key in _S3_MULTIPART_REQUEST_ARGS
        })
        s3_client.complete_multipart_upload(
            Bucket=bucket,
            Key=dest_path,
            UploadId=upload_id,
            MultipartUpload={"Parts": parts},
            **complete_args,
        )

    def abort_multipart_upload(self, local_file, upload_id, artifact_path=None):
        """
        Abort a multipart upload and clean up any uploaded parts.

        This method should be called if a multipart upload fails or is cancelled.
        It cleans up any parts that were successfully uploaded and cancels the
        multipart upload session in S3.

        Args:
            local_file: Absolute path to the local file that was being uploaded.
                Must match the local_file used in create_multipart_upload.
            upload_id: The S3 upload ID returned by create_multipart_upload.
            artifact_path: Optional relative path where the artifact would have been stored.
                Must match the artifact_path used in create_multipart_upload.
        """
        (bucket, dest_path) = self.parse_s3_compliant_uri(self.artifact_uri)
        if artifact_path:
            dest_path = posixpath.join(dest_path, artifact_path)
        dest_path = posixpath.join(dest_path, os.path.basename(local_file))
        s3_client = self._get_s3_client()
        abort_args = {
            key: value
            for key, value in self._get_upload_extra_args(local_file).items()
            if key in {"ExpectedBucketOwner", "RequestPayer"}
        }
        s3_client.abort_multipart_upload(
            Bucket=bucket,
            Key=dest_path,
            UploadId=upload_id,
            **abort_args,
        )

    def create_presigned_upload_url(self, artifact_path, expiration=900):
        """
        Generate a presigned URL for uploading an artifact directly to S3.

        Args:
            artifact_path: Relative path within the run's artifact directory
                          (e.g. "models/model.pkl").
            expiration: URL expiration time in seconds (default: 900).

        Returns:
            CreatePresignedUploadResponse with presigned_url and headers.
        """
        from mlflow.entities.presigned_upload import CreatePresignedUploadResponse

        (bucket, dest_path) = self.parse_s3_compliant_uri(self.artifact_uri)
        dest_path = posixpath.join(dest_path, artifact_path)

        content_type, _ = guess_type(artifact_path)
        if not content_type:
            content_type = "application/octet-stream"

        params = {
            "Bucket": bucket,
            "Key": dest_path,
            "ContentType": content_type,
            **self._bucket_owner_params,
        }

        # Honor MLFLOW_S3_UPLOAD_EXTRA_ARGS (e.g., ServerSideEncryption, ACL).
        # Without this, buckets with policies requiring specific headers (like
        # x-amz-server-side-encryption) would reject the presigned PUT with 403.
        # This matches the behavior of _upload_file() for direct S3 uploads.
        environ_extra_args = self.get_s3_file_upload_extra_args()
        _reject_sse_customer_key_for_presigned_transfer(environ_extra_args)
        if environ_extra_args:
            params.update(environ_extra_args)

        s3_client = self._get_s3_client()
        presigned_url = s3_client.generate_presigned_url(
            "put_object",
            Params=params,
            ExpiresIn=expiration,
        )

        # Build the headers dict that the client MUST send with the PUT request.
        # Any param that S3 treats as a "presigned condition" (ContentType, plus
        # any extra args like ServerSideEncryption) must be echoed as headers,
        # otherwise S3 rejects the request with SignatureDoesNotMatch.
        headers = {"Content-Type": content_type}
        if environ_extra_args:
            for param_key, param_value in environ_extra_args.items():
                header_name = _S3_PARAM_TO_HEADER.get(param_key)
                if header_name is None:
                    _logger.warning(
                        "Skipping unmapped S3 upload extra arg '%s': no known HTTP "
                        "header mapping. The presigned URL may fail with "
                        "SignatureDoesNotMatch.",
                        param_key,
                    )
                    continue
                headers[header_name] = str(param_value)

        return CreatePresignedUploadResponse(
            presigned_url=presigned_url,
            headers=headers,
        )

    def get_download_presigned_url(self, artifact_path, expiration=300):
        """Generate a presigned URL for downloading an artifact directly from S3."""
        from botocore.exceptions import ClientError

        (bucket, dest_path) = self.parse_s3_compliant_uri(self.artifact_uri)
        key = posixpath.join(dest_path, artifact_path) if artifact_path else dest_path
        upload_extra_args = self.get_s3_file_upload_extra_args() or {}
        _reject_sse_customer_key_for_presigned_transfer(upload_extra_args)
        download_args = _normalize_sse_customer_args({
            name: value
            for name, value in upload_extra_args.items()
            if name
            in {"SSECustomerAlgorithm", "SSECustomerKey", "SSECustomerKeyMD5", "RequestPayer"}
        })
        s3_client = self._get_s3_client()

        try:
            head_response = s3_client.head_object(
                Bucket=bucket, Key=key, **download_args, **self._bucket_owner_params
            )
        except ClientError as error:
            error_code = error.response["Error"]["Code"]
            mlflow_error_code = BOTO_TO_MLFLOW_ERROR.get(error_code, INTERNAL_ERROR)
            raise MlflowException(
                error.response["Error"]["Message"],
                error_code=mlflow_error_code,
            )
        file_size = head_response.get("ContentLength")

        # Serve the object as a download with the artifact's own filename. Without an
        # `attachment` disposition, a browser navigating to the URL would render
        # renderable types (text, HTML, images, PDF) inline instead of saving them.
        # The override is part of the SigV4-signed query, so it cannot be stripped or
        # altered without invalidating the URL, and it is ignored for programmatic
        # clients and subresource loads (e.g. `<img>`), which do not honor
        # Content-Disposition. The stored Content-Type is deliberately NOT overridden,
        # so the downloaded file keeps its correct MIME metadata.
        url = s3_client.generate_presigned_url(
            "get_object",
            Params={
                "Bucket": bucket,
                "Key": key,
                "ResponseContentDisposition": _attachment_content_disposition(
                    posixpath.basename(key)
                ),
                # Range offsets refer to stored bytes. Prevent automatic gzip decompression.
                "ResponseContentEncoding": "identity",
                **download_args,
                **self._bucket_owner_params,
            },
            ExpiresIn=expiration,
        )
        headers = {_S3_PARAM_TO_HEADER[name]: str(value) for name, value in download_args.items()}
        return PresignedDownloadUrlResponse(url=url, headers=headers, file_size=file_size)
