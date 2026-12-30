import base64
import hashlib
import json
from unittest import mock

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel

import mlflow
from mlflow.entities import TraceLocation
from mlflow.entities.span import LiveSpan
from mlflow.environment_variables import MLFLOW_TRACE_ENABLE_OTLP_DUAL_EXPORT
from mlflow.tracing.attachments import Attachment
from mlflow.tracing.constant import SpanAttributeKey, TraceMetadataKey
from mlflow.tracing.provider import provider as tracer_provider
from mlflow.tracing.trace_manager import InMemoryTraceManager

from tests.tracing.helper import create_test_trace_info


def _make_live_span(trace_id="tr-test123"):
    from opentelemetry.sdk.trace import TracerProvider

    tracer = TracerProvider().get_tracer("test")
    otel_span = tracer.start_span("test_span")
    return LiveSpan(otel_span, trace_id=trace_id)


PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwADhQGAWjR9awAAAABJRU5ErkJggg=="
)
PNG_DATA_URI = f"data:image/png;base64,{base64.b64encode(PNG_BYTES).decode()}"

WAV_B64 = base64.b64encode(b"RIFF\x00\x00\x00\x00WAVEfmt ").decode()

PDF_BYTES = b"%PDF-1.4\n1 0 obj<</Type/Catalog>>endobj\ntrailer<</Root 1 0 R>>\n%%EOF\n"


# --- Data URI extraction ---


def test_extracts_image_data_uri():
    span = _make_live_span()
    span.set_inputs({"image": PNG_DATA_URI})

    inputs = span.inputs
    assert inputs["image"].startswith("mlflow-attachment://")
    assert len(span._attachments) == 1
    att = next(iter(span._attachments.values()))
    assert att.content_type == "image/png"
    assert att.content_bytes == PNG_BYTES


def test_extracts_nested_data_uri():
    span = _make_live_span()
    span.set_inputs({
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": PNG_DATA_URI},
                    },
                ],
            }
        ]
    })

    inputs = span.inputs
    url = inputs["messages"][0]["content"][1]["image_url"]["url"]
    assert url.startswith("mlflow-attachment://")
    assert len(span._attachments) == 1


def test_leaves_http_urls_alone():
    span = _make_live_span()
    url = "https://example.com/photo.png"
    span.set_inputs({"image_url": {"url": url}})
    assert span.inputs["image_url"]["url"] == url
    assert len(span._attachments) == 0


def test_leaves_plain_strings_alone():
    span = _make_live_span()
    span.set_inputs({"text": "hello world"})
    assert span.inputs["text"] == "hello world"
    assert len(span._attachments) == 0


def test_handles_invalid_base64_gracefully():
    span = _make_live_span()
    bad_uri = "data:image/png;base64,!!!not-valid-base64!!!"
    span.set_inputs({"image": bad_uri})
    assert span.inputs["image"] == bad_uri
    assert len(span._attachments) == 0


def test_rejects_base64_with_trailing_garbage():
    # "Zg==!!!" is silently accepted by b64decode without validate=True
    span = _make_live_span()
    bad_uri = "data:image/png;base64,Zg==!!!"
    span.set_inputs({"image": bad_uri})
    assert span.inputs["image"] == bad_uri
    assert len(span._attachments) == 0


def test_handles_empty_mime_type():
    span = _make_live_span()
    bad_uri = "data:;base64,dGVzdA=="
    span.set_inputs({"val": bad_uri})
    assert span.inputs["val"] == bad_uri
    assert len(span._attachments) == 0


def test_multiple_data_uris():
    span = _make_live_span()
    span.set_inputs({"img1": PNG_DATA_URI, "img2": PNG_DATA_URI})
    assert span.inputs["img1"].startswith("mlflow-attachment://")
    assert span.inputs["img2"].startswith("mlflow-attachment://")
    assert len(span._attachments) == 2


# --- Structured content extraction ---


def test_extracts_input_audio():
    span = _make_live_span()
    span.set_inputs({
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What does this say?"},
                    {
                        "type": "input_audio",
                        "input_audio": {"data": WAV_B64, "format": "wav"},
                    },
                ],
            }
        ]
    })

    audio_part = span.inputs["messages"][0]["content"][1]
    assert audio_part["type"] == "input_audio"
    assert audio_part["input_audio"]["data"].startswith("mlflow-attachment://")
    assert audio_part["input_audio"]["format"] == "wav"
    assert len(span._attachments) == 1
    att = next(iter(span._attachments.values()))
    assert att.content_type == "audio/wav"


def test_extracts_b64_json():
    span = _make_live_span()
    img_b64 = base64.b64encode(PNG_BYTES).decode()
    span.set_outputs({"data": [{"b64_json": img_b64, "revised_prompt": "a sunset"}]})

    output = span.outputs
    item = output["data"][0]
    assert item["b64_json"].startswith("mlflow-attachment://")
    assert item["revised_prompt"] == "a sunset"
    assert len(span._attachments) == 1
    att = next(iter(span._attachments.values()))
    assert att.content_type == "image/png"
    assert att.content_bytes == PNG_BYTES


def test_input_audio_with_invalid_base64():
    span = _make_live_span()
    span.set_inputs({
        "content": [
            {
                "type": "input_audio",
                "input_audio": {"data": "!!!bad!!!", "format": "wav"},
            }
        ]
    })
    audio_part = span.inputs["content"][0]
    assert audio_part["input_audio"]["data"] == "!!!bad!!!"
    assert len(span._attachments) == 0


def test_structured_content_with_sibling_data_uri():
    span = _make_live_span()
    span.set_inputs({
        "content": [
            {
                "type": "input_audio",
                "input_audio": {"data": WAV_B64, "format": "wav"},
                "extra_image": PNG_DATA_URI,
            }
        ]
    })
    part = span.inputs["content"][0]
    assert part["input_audio"]["data"].startswith("mlflow-attachment://")
    assert part["extra_image"].startswith("mlflow-attachment://")
    assert len(span._attachments) == 2


def test_mixed_content_parts():
    span = _make_live_span()
    span.set_inputs({
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe both"},
                    {
                        "type": "image_url",
                        "image_url": {"url": PNG_DATA_URI},
                    },
                    {
                        "type": "input_audio",
                        "input_audio": {"data": WAV_B64, "format": "mp3"},
                    },
                ],
            }
        ]
    })
    content = span.inputs["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "Describe both"}
    assert content[1]["image_url"]["url"].startswith("mlflow-attachment://")
    assert content[2]["input_audio"]["data"].startswith("mlflow-attachment://")
    assert len(span._attachments) == 2


# --- Anthropic image pattern ---


def test_extracts_anthropic_image():
    span = _make_live_span()
    span.set_inputs({
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this?"},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": base64.b64encode(PNG_BYTES).decode(),
                        },
                    },
                ],
            }
        ]
    })

    content = span.inputs["messages"][0]["content"]
    assert content[1]["type"] == "image"
    assert content[1]["source"]["data"].startswith("mlflow-attachment://")
    assert content[1]["source"]["type"] == "base64"
    assert content[1]["source"]["media_type"] == "image/png"
    assert len(span._attachments) == 1
    att = next(iter(span._attachments.values()))
    assert att.content_type == "image/png"
    assert att.content_bytes == PNG_BYTES


def test_extracts_multiple_anthropic_images():
    span = _make_live_span()
    img2_bytes = b"fake jpeg bytes"
    span.set_inputs({
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": base64.b64encode(PNG_BYTES).decode(),
                        },
                    },
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": base64.b64encode(img2_bytes).decode(),
                        },
                    },
                ],
            }
        ]
    })

    content = span.inputs["messages"][0]["content"]
    assert content[0]["source"]["data"].startswith("mlflow-attachment://")
    assert content[1]["source"]["data"].startswith("mlflow-attachment://")
    assert len(span._attachments) == 2


# --- Audio output pattern ---


def test_extracts_audio_output():
    span = _make_live_span()
    audio_b64 = base64.b64encode(b"RIFF\x00\x00\x00\x00WAVEfmt ").decode()
    span.set_outputs({
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "audio": {
                        "id": "audio_123",
                        "data": audio_b64,
                        "transcript": "Hello world",
                    },
                }
            }
        ]
    })

    outputs = span.outputs
    audio = outputs["choices"][0]["message"]["audio"]
    assert audio["data"].startswith("mlflow-attachment://")
    assert audio["transcript"] == "Hello world"
    assert audio["id"] == "audio_123"
    assert len(span._attachments) == 1
    att = next(iter(span._attachments.values()))
    assert att.content_type == "audio/wav"


def test_extracts_b64_json_multiple():
    span = _make_live_span()
    img_b64 = base64.b64encode(PNG_BYTES).decode()
    span.set_outputs({
        "data": [
            {"b64_json": img_b64, "revised_prompt": "a circle"},
            {"b64_json": img_b64, "revised_prompt": "a triangle"},
        ]
    })

    output = span.outputs
    assert output["data"][0]["b64_json"].startswith("mlflow-attachment://")
    assert output["data"][1]["b64_json"].startswith("mlflow-attachment://")
    assert output["data"][0]["revised_prompt"] == "a circle"
    assert output["data"][1]["revised_prompt"] == "a triangle"
    assert len(span._attachments) == 2


# --- Bedrock image pattern ---


def test_extracts_bedrock_image():
    span = _make_live_span()
    img_b64 = base64.b64encode(PNG_BYTES).decode()
    span.set_outputs({
        "output": {
            "message": {
                "content": [
                    {"text": "Here is the image."},
                    {
                        "image": {
                            "format": "png",
                            "source": {"bytes": img_b64},
                        }
                    },
                ]
            }
        }
    })

    content = span.outputs["output"]["message"]["content"]
    assert content[0] == {"text": "Here is the image."}
    img_block = content[1]
    assert img_block["image"]["format"] == "png"
    assert img_block["image"]["source"]["bytes"].startswith("mlflow-attachment://")
    assert len(span._attachments) == 1
    att = next(iter(span._attachments.values()))
    assert att.content_type == "image/png"
    assert att.content_bytes == PNG_BYTES


def test_bedrock_image_with_invalid_base64():
    span = _make_live_span()
    span.set_outputs({
        "content": [
            {
                "image": {
                    "format": "png",
                    "source": {"bytes": "!!!bad!!!"},
                }
            }
        ]
    })
    img_block = span.outputs["content"][0]
    assert img_block["image"]["source"]["bytes"] == "!!!bad!!!"
    assert len(span._attachments) == 0


# --- Anthropic and Bedrock document blocks ---


def test_extracts_anthropic_pdf_document():
    span = _make_live_span()
    pdf_b64 = base64.b64encode(PDF_BYTES).decode()
    span.set_inputs({
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "document",
                        "source": {
                            "type": "base64",
                            "media_type": "application/pdf",
                            "data": pdf_b64,
                        },
                    },
                    {"type": "text", "text": "Summarize this document."},
                ],
            }
        ]
    })

    doc_block = span.inputs["messages"][0]["content"][0]
    assert doc_block["type"] == "document"
    assert doc_block["source"]["media_type"] == "application/pdf"
    assert doc_block["source"]["data"].startswith("mlflow-attachment://")
    assert len(span._attachments) == 1
    att = next(iter(span._attachments.values()))
    assert att.content_type == "application/pdf"
    assert att.content_bytes == PDF_BYTES


def test_anthropic_plain_text_document_left_alone():
    span = _make_live_span()
    doc_block = {
        "type": "document",
        "source": {"type": "text", "media_type": "text/plain", "data": "Plain text document."},
    }
    span.set_inputs({"content": [doc_block]})

    assert span.inputs["content"][0] == doc_block
    assert len(span._attachments) == 0


@pytest.mark.parametrize(
    ("fmt", "content_type"),
    [
        ("pdf", "application/pdf"),
        ("csv", "text/csv"),
        ("docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        ("unknown", "application/octet-stream"),
    ],
)
def test_extracts_bedrock_document(fmt, content_type):
    span = _make_live_span()
    span.set_inputs({
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "document": {
                            "format": fmt,
                            "name": "report",
                            "source": {"bytes": base64.b64encode(PDF_BYTES).decode()},
                        }
                    },
                    {"text": "Summarize this document."},
                ],
            }
        ]
    })

    doc_block = span.inputs["messages"][0]["content"][0]["document"]
    assert doc_block["format"] == fmt
    assert doc_block["name"] == "report"
    assert doc_block["source"]["bytes"].startswith("mlflow-attachment://")
    assert len(span._attachments) == 1
    att = next(iter(span._attachments.values()))
    assert att.content_type == content_type
    assert att.content_bytes == PDF_BYTES


def test_extracts_bedrock_document_without_format_as_octet_stream():
    span = _make_live_span()
    span.set_inputs({
        "content": [{"document": {"source": {"bytes": base64.b64encode(PDF_BYTES).decode()}}}]
    })

    assert span.inputs["content"][0]["document"]["source"]["bytes"].startswith(
        "mlflow-attachment://"
    )
    assert len(span._attachments) == 1
    att = next(iter(span._attachments.values()))
    assert att.content_type == "application/octet-stream"
    assert att.content_bytes == PDF_BYTES


def test_bedrock_document_with_invalid_base64():
    span = _make_live_span()
    span.set_inputs({
        "content": [{"document": {"format": "pdf", "source": {"bytes": "!!!bad!!!"}}}]
    })

    assert span.inputs["content"][0]["document"]["source"]["bytes"] == "!!!bad!!!"
    assert len(span._attachments) == 0


def test_extracts_bedrock_document_passed_as_raw_bytes():
    # boto3 takes raw bytes and base64-encodes them itself, so autolog records the bytes' repr.
    span = _make_live_span()
    span.set_inputs({
        "content": [{"document": {"format": "pdf", "source": {"bytes": repr(PDF_BYTES)}}}]
    })

    assert span.inputs["content"][0]["document"]["source"]["bytes"].startswith(
        "mlflow-attachment://"
    )
    (att,) = span._attachments.values()
    assert att.content_type == "application/pdf"
    assert att.content_bytes == PDF_BYTES


def test_extracts_bedrock_image_passed_as_raw_bytes():
    span = _make_live_span()
    span.set_inputs({
        "content": [{"image": {"format": "png", "source": {"bytes": repr(PNG_BYTES)}}}]
    })

    assert span.inputs["content"][0]["image"]["source"]["bytes"].startswith("mlflow-attachment://")
    (att,) = span._attachments.values()
    assert att.content_type == "image/png"
    assert att.content_bytes == PNG_BYTES


# --- Gemini inline_data pattern ---


def test_extracts_gemini_inline_data():
    span = _make_live_span()
    img_b64 = base64.b64encode(PNG_BYTES).decode()
    span.set_outputs({
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "Here is what I see."},
                        {
                            "inline_data": {
                                "mime_type": "image/png",
                                "data": img_b64,
                            }
                        },
                    ]
                }
            }
        ]
    })

    parts = span.outputs["candidates"][0]["content"]["parts"]
    assert parts[0] == {"text": "Here is what I see."}
    inline = parts[1]
    assert inline["inline_data"]["mime_type"] == "image/png"
    assert inline["inline_data"]["data"].startswith("mlflow-attachment://")
    assert len(span._attachments) == 1
    att = next(iter(span._attachments.values()))
    assert att.content_type == "image/png"
    assert att.content_bytes == PNG_BYTES


def test_extracts_gemini_inline_data_bytes_repr():
    # Gemini SDK Pydantic serialization produces repr(bytes) instead of base64
    span = _make_live_span()
    bytes_repr = repr(PNG_BYTES)
    span.set_outputs({
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "A small image."},
                        {
                            "inline_data": {
                                "mime_type": "image/png",
                                "data": bytes_repr,
                            }
                        },
                    ]
                }
            }
        ]
    })

    parts = span.outputs["candidates"][0]["content"]["parts"]
    assert parts[0] == {"text": "A small image."}
    inline = parts[1]
    assert inline["inline_data"]["data"].startswith("mlflow-attachment://")
    assert len(span._attachments) == 1
    att = next(iter(span._attachments.values()))
    assert att.content_type == "image/png"
    assert att.content_bytes == PNG_BYTES


def test_gemini_inline_data_with_invalid_base64():
    span = _make_live_span()
    span.set_outputs({
        "parts": [
            {
                "inline_data": {
                    "mime_type": "image/jpeg",
                    "data": "!!!bad!!!",
                }
            }
        ]
    })
    inline = span.outputs["parts"][0]
    assert inline["inline_data"]["data"] == "!!!bad!!!"
    assert len(span._attachments) == 0


# --- Responses API image_generation_call pattern ---


def test_extracts_responses_api_image_generation():
    span = _make_live_span()
    img_b64 = base64.b64encode(PNG_BYTES).decode()
    span.set_outputs({
        "output": [
            {
                "type": "image_generation_call",
                "result": img_b64,
                "output_format": "png",
                "revised_prompt": "a blue square",
            },
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "Here is the image."}],
            },
        ]
    })

    outputs = span.outputs
    img_call = outputs["output"][0]
    assert img_call["type"] == "image_generation_call"
    assert img_call["result"].startswith("mlflow-attachment://")
    assert img_call["revised_prompt"] == "a blue square"
    assert img_call["output_format"] == "png"
    msg = outputs["output"][1]
    assert msg["type"] == "message"
    assert len(span._attachments) == 1
    att = next(iter(span._attachments.values()))
    assert att.content_type == "image/png"
    assert att.content_bytes == PNG_BYTES


def test_responses_api_image_generation_with_invalid_base64():
    span = _make_live_span()
    span.set_outputs({
        "output": [
            {
                "type": "image_generation_call",
                "result": "!!!bad!!!",
                "output_format": "png",
            }
        ]
    })
    img_call = span.outputs["output"][0]
    assert img_call["result"] == "!!!bad!!!"
    assert len(span._attachments) == 0


# --- Two-pass serialization extraction ---


def test_extracts_base64_from_pydantic_model():
    """Pydantic models aren't traversable in the first pass but become
    plain dicts after JSON serialization. The second pass should extract
    the base64 data from the serialized form.
    """

    class AudioOutput(BaseModel):
        transcript: str
        audio: dict[str, str]

    audio_b64 = base64.b64encode(b"RIFF\x00\x00\x00\x00WAVEfmt ").decode()
    output = AudioOutput(
        transcript="Hello",
        audio={"data": audio_b64, "id": "audio_123"},
    )

    span = _make_live_span()
    span.set_outputs({"result": output})

    outputs = span.outputs
    assert outputs["result"]["audio"]["data"].startswith("mlflow-attachment://")
    assert outputs["result"]["transcript"] == "Hello"
    assert len(span._attachments) == 1
    att = next(iter(span._attachments.values()))
    assert att.content_type == "audio/wav"


def test_two_pass_with_explicit_attachment_and_pydantic():
    """When a span has both an explicit Attachment (first pass) AND a Pydantic
    model with base64 (second pass), both should be extracted.
    """

    class ImageResult(BaseModel):
        b64_json: str
        revised_prompt: str

    img_b64 = base64.b64encode(PNG_BYTES).decode()
    pydantic_output = ImageResult(b64_json=img_b64, revised_prompt="a sunset")
    explicit_att = Attachment(content_type="image/png", content_bytes=PNG_BYTES)

    span = _make_live_span()
    span.set_outputs({"image": pydantic_output, "thumbnail": explicit_att})

    outputs = span.outputs
    assert outputs["thumbnail"].startswith("mlflow-attachment://")
    assert outputs["image"]["b64_json"].startswith("mlflow-attachment://")
    assert len(span._attachments) == 2


# --- Opt-out ---


def test_opt_out_via_env_var(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACE_EXTRACT_ATTACHMENTS", "false")
    span = _make_live_span()
    span.set_inputs({"image": PNG_DATA_URI})
    assert span.inputs["image"] == PNG_DATA_URI
    assert len(span._attachments) == 0


def test_explicit_attachment_still_works_when_opted_out(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACE_EXTRACT_ATTACHMENTS", "false")
    span = _make_live_span()
    att = Attachment(content_type="image/png", content_bytes=PNG_BYTES)
    span.set_inputs({"image": att})
    assert span.inputs["image"].startswith("mlflow-attachment://")
    assert len(span._attachments) == 1


# --- Attachment size limit ---


def test_attachment_under_size_limit_is_extracted(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACE_MAX_ATTACHMENT_SIZE", str(len(PNG_BYTES) + 1))
    span = _make_live_span()
    span.set_inputs({"image": PNG_DATA_URI})

    assert span.inputs["image"].startswith("mlflow-attachment://")
    assert len(span._attachments) == 1


def test_attachment_over_size_limit_is_discarded(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACE_MAX_ATTACHMENT_SIZE", str(len(PNG_BYTES) - 1))
    span = _make_live_span()
    span.set_inputs({"image": PNG_DATA_URI})

    assert "[Attachment too large:" in span.inputs["image"]
    assert len(span._attachments) == 0


def test_attachment_size_limit_unset_allows_all():
    # Default is None (unset) — no limit enforced
    span = _make_live_span()
    span.set_inputs({"image": PNG_DATA_URI})

    assert span.inputs["image"].startswith("mlflow-attachment://")
    assert len(span._attachments) == 1


def test_structured_content_over_size_limit_is_discarded(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACE_MAX_ATTACHMENT_SIZE", "1")
    span = _make_live_span()
    span.set_inputs({
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {"data": WAV_B64, "format": "wav"},
                    }
                ],
            }
        ]
    })

    audio_part = span.inputs["messages"][0]["content"][0]
    assert "[Attachment too large:" in audio_part["input_audio"]["data"]
    assert len(span._attachments) == 0


def test_explicit_attachment_over_size_limit_is_discarded(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACE_MAX_ATTACHMENT_SIZE", "1")
    span = _make_live_span()
    att = Attachment(content_type="image/png", content_bytes=PNG_BYTES)
    span.set_inputs({"image": att})

    assert "[Attachment too large:" in span.inputs["image"]
    assert len(span._attachments) == 0


def test_attachment_size_limit_negative_treated_as_disabled(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACE_MAX_ATTACHMENT_SIZE", "-1")
    span = _make_live_span()
    span.set_inputs({"image": PNG_DATA_URI})

    assert span.inputs["image"].startswith("mlflow-attachment://")
    assert len(span._attachments) == 1


# --- Unity Catalog traces ---

UC_TRACE_ID = "trace:/catalog.schema.prefix/0123456789abcdef0123456789abcdef"


def test_uc_trace_keeps_data_uri_inline():
    span = _make_live_span(trace_id=UC_TRACE_ID)
    span.set_inputs({"image": PNG_DATA_URI})

    assert span.inputs["image"] == PNG_DATA_URI
    assert len(span._attachments) == 0


def test_uc_trace_keeps_provider_base64_inline():
    span = _make_live_span(trace_id=UC_TRACE_ID)
    image_block = {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": base64.b64encode(PNG_BYTES).decode(),
        },
    }
    span.set_inputs({"messages": [{"role": "user", "content": [image_block]}]})

    assert span.inputs["messages"][0]["content"][0] == image_block
    assert len(span._attachments) == 0


def test_uc_trace_inlines_explicit_attachment():
    span = _make_live_span(trace_id=UC_TRACE_ID)
    with mock.patch("mlflow.entities.span._logger.warning") as mock_warning:
        span.set_outputs({"image": Attachment(content_type="image/png", content_bytes=PNG_BYTES)})

    assert span.outputs["image"] == PNG_DATA_URI
    assert len(span._attachments) == 0
    mock_warning.assert_called_once()
    message = mock_warning.call_args[0][0]
    assert "Unity Catalog" in message
    assert (
        "call `mlflow.tracing.enable_attachments()`. This fails if trace attachments aren't "
        "available in your workspace yet."
    ) in message


def test_uc_trace_explicit_attachment_over_size_limit_is_discarded(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACE_MAX_ATTACHMENT_SIZE", "1")
    span = _make_live_span(trace_id=UC_TRACE_ID)
    span.set_inputs({"image": Attachment(content_type="image/png", content_bytes=PNG_BYTES)})

    assert "[Attachment too large:" in span.inputs["image"]
    assert len(span._attachments) == 0


# --- Unity Catalog traces: per-span inline media budget ---


def _data_uri(num_bytes, content_type="image/png"):
    return f"data:{content_type};base64,{base64.b64encode(b'x' * num_bytes).decode()}"


@pytest.fixture
def small_inline_budget(monkeypatch):
    monkeypatch.setattr("mlflow.entities.span._UC_INLINE_MEDIA_BUDGET_BYTES", 400)
    monkeypatch.setattr("mlflow.entities.span._uc_inline_media_budget_warning_logged", False)


@pytest.fixture
def uc_trace():
    trace_manager = InMemoryTraceManager.get_instance()
    span = _make_live_span(trace_id=UC_TRACE_ID)
    trace_manager.register_trace(span._span.context.trace_id, create_test_trace_info(UC_TRACE_ID))
    yield span
    InMemoryTraceManager.reset()


def _trace_metadata():
    with InMemoryTraceManager.get_instance().get_trace(UC_TRACE_ID) as trace:
        return trace.info.trace_metadata


@pytest.mark.usefixtures("small_inline_budget")
def test_uc_trace_replaces_media_that_does_not_fit_and_keeps_going():
    span = _make_live_span(trace_id=UC_TRACE_ID)
    first = _data_uri(200)
    second = _data_uri(300)
    third = _data_uri(100)
    span.set_inputs({"images": [first, second, third]})

    images = span.inputs["images"]
    assert images[0] == first
    assert images[1].startswith("[Attachment not stored: image/png, 0.3 KiB doesn't fit")
    assert images[2] == third
    assert len(span._attachments) == 0


@pytest.mark.usefixtures("small_inline_budget")
def test_uc_trace_inputs_and_outputs_share_one_budget():
    span = _make_live_span(trace_id=UC_TRACE_ID)
    span.set_inputs({"image": _data_uri(300)})
    span.set_outputs({"image": _data_uri(200)})

    assert span.inputs["image"] == _data_uri(300)
    assert span.outputs["image"].startswith("[Attachment not stored:")


@pytest.mark.usefixtures("small_inline_budget")
def test_uc_trace_setting_inputs_again_releases_their_budget():
    span = _make_live_span(trace_id=UC_TRACE_ID)
    span.set_inputs({"image": _data_uri(300)})
    span.set_inputs({"image": _data_uri(300)})
    span.set_outputs({"image": _data_uri(50)})

    assert span.inputs["image"] == _data_uri(300)
    assert span.outputs["image"] == _data_uri(50)


@pytest.mark.usefixtures("small_inline_budget")
def test_uc_trace_keeps_provider_base64_in_its_original_form():
    span = _make_live_span(trace_id=UC_TRACE_ID)
    audio_part = {
        "type": "input_audio",
        "input_audio": {"data": base64.b64encode(b"x" * 100).decode(), "format": "wav"},
    }
    span.set_inputs({"messages": [{"role": "user", "content": [audio_part]}]})

    assert span.inputs["messages"][0]["content"][0] == audio_part


@pytest.mark.usefixtures("small_inline_budget")
def test_uc_trace_replaces_provider_base64_that_does_not_fit():
    span = _make_live_span(trace_id=UC_TRACE_ID)
    image_block = {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/jpeg",
            "data": base64.b64encode(b"x" * 500).decode(),
        },
    }
    span.set_inputs({"messages": [{"role": "user", "content": [image_block]}]})

    data = span.inputs["messages"][0]["content"][0]["source"]["data"]
    assert data.startswith("[Attachment not stored: image/jpeg")


def _anthropic_pdf_block(data):
    return {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": data},
    }


def _bedrock_pdf_block(data):
    return {"document": {"format": "pdf", "name": "report", "source": {"bytes": data}}}


@pytest.mark.usefixtures("small_inline_budget")
@pytest.mark.parametrize("make_block", [_anthropic_pdf_block, _bedrock_pdf_block])
def test_uc_trace_keeps_document_block_that_fits_in_its_original_form(make_block):
    block = make_block(base64.b64encode(b"x" * 100).decode())
    span = _make_live_span(trace_id=UC_TRACE_ID)
    span.set_inputs({"messages": [{"role": "user", "content": [block]}]})

    assert span.inputs["messages"][0]["content"][0] == block
    assert len(span._attachments) == 0


@pytest.mark.usefixtures("small_inline_budget")
@pytest.mark.parametrize("make_block", [_anthropic_pdf_block, _bedrock_pdf_block])
def test_uc_trace_replaces_document_block_that_does_not_fit(make_block):
    span = _make_live_span(trace_id=UC_TRACE_ID)
    span.set_inputs({
        "messages": [
            {"role": "user", "content": [make_block(base64.b64encode(b"x" * 500).decode())]}
        ]
    })

    placeholder = (
        "[Attachment not stored: application/pdf, 0.5 KiB doesn't fit in this span's "
        "0.4 KiB inline media budget]"
    )
    assert span.inputs["messages"][0]["content"][0] == make_block(placeholder)
    assert len(span._attachments) == 0


@pytest.mark.usefixtures("small_inline_budget")
def test_uc_trace_charges_gemini_bytes_repr_by_its_inline_size():
    # 150 raw bytes would fit, but their repr is 4 characters per byte.
    part = {"inline_data": {"mime_type": "audio/wav", "data": repr(b"\x00" * 150)}}
    span = _make_live_span(trace_id=UC_TRACE_ID)
    span.set_inputs({"contents": [{"parts": [part]}]})

    data = span.inputs["contents"][0]["parts"][0]["inline_data"]["data"]
    assert data.startswith("[Attachment not stored: audio/wav")


@pytest.mark.usefixtures("small_inline_budget")
def test_uc_trace_keeps_gemini_bytes_repr_that_fits():
    part = {"inline_data": {"mime_type": "audio/wav", "data": repr(b"\x00" * 50)}}
    span = _make_live_span(trace_id=UC_TRACE_ID)
    span.set_inputs({"contents": [{"parts": [part]}]})

    assert span.inputs["contents"][0]["parts"][0] == part


@pytest.mark.usefixtures("small_inline_budget")
def test_uc_trace_charges_bedrock_raw_bytes_document_by_its_inline_size():
    # 150 raw bytes would fit, but their repr is 4 characters per byte.
    span = _make_live_span(trace_id=UC_TRACE_ID)
    span.set_inputs({
        "messages": [{"role": "user", "content": [_bedrock_pdf_block(repr(b"\x00" * 150))]}]
    })

    data = span.inputs["messages"][0]["content"][0]["document"]["source"]["bytes"]
    assert data.startswith("[Attachment not stored: application/pdf")
    assert len(span._attachments) == 0


@pytest.mark.usefixtures("small_inline_budget")
def test_uc_trace_explicit_attachment_warning_mentions_budget():
    span = _make_live_span(trace_id=UC_TRACE_ID)
    with mock.patch("mlflow.entities.span._logger.warning") as mock_warning:
        span.set_outputs({"image": Attachment(content_type="image/png", content_bytes=b"x" * 500)})

    assert span.outputs["image"].startswith("[Attachment not stored: image/png")
    first_message = mock_warning.call_args_list[0][0][0]
    assert "if it fits in the span's 0.4 KiB inline media budget" in first_message
    assert "is kept inline" not in first_message


def test_uc_trace_explicit_attachment_warning_without_extraction(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACE_EXTRACT_ATTACHMENTS", "false")
    span = _make_live_span(trace_id=UC_TRACE_ID)
    with mock.patch("mlflow.entities.span._logger.warning") as mock_warning:
        span.set_outputs({"image": Attachment(content_type="image/png", content_bytes=PNG_BYTES)})

    assert span.outputs["image"] == PNG_DATA_URI
    mock_warning.assert_called_once()
    assert "is kept inline in the span as base64" in mock_warning.call_args[0][0]


@pytest.mark.usefixtures("small_inline_budget")
def test_uc_trace_explicit_attachment_counts_toward_budget():
    span = _make_live_span(trace_id=UC_TRACE_ID)
    span.set_inputs({"image": _data_uri(300)})
    span.set_outputs({"image": Attachment(content_type="image/png", content_bytes=b"x" * 200)})

    assert span.outputs["image"].startswith("[Attachment not stored: image/png")


@pytest.mark.usefixtures("small_inline_budget")
def test_uc_trace_extraction_disabled_leaves_payload_untouched(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACE_EXTRACT_ATTACHMENTS", "false")
    span = _make_live_span(trace_id=UC_TRACE_ID)
    span.set_inputs({"images": [_data_uri(300), _data_uri(300)]})

    assert span.inputs["images"] == [_data_uri(300), _data_uri(300)]


def test_uc_trace_max_attachment_size_applies_to_provider_base64(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACE_MAX_ATTACHMENT_SIZE", "1")
    span = _make_live_span(trace_id=UC_TRACE_ID)
    span.set_inputs({"image": PNG_DATA_URI})

    assert span.inputs["image"].startswith("[Attachment too large:")


@pytest.mark.usefixtures("small_inline_budget")
def test_uc_trace_budget_warning_is_logged_once():
    span = _make_live_span(trace_id=UC_TRACE_ID)
    with mock.patch("mlflow.entities.span._logger.warning") as mock_warning:
        span.set_inputs({"images": [_data_uri(500), _data_uri(500)]})
        span.set_outputs({"image": _data_uri(500)})

    mock_warning.assert_called_once()
    message = mock_warning.call_args[0][0]
    assert "Unity Catalog" in message
    assert "placeholder" in message


@pytest.mark.usefixtures("small_inline_budget")
def test_uc_trace_records_inline_and_dropped_counts_in_trace_metadata(uc_trace):
    uc_trace.set_inputs({"images": [_data_uri(200), _data_uri(300), _data_uri(100)]})
    uc_trace.set_outputs({"text": "no media"})

    metadata = _trace_metadata()
    assert metadata[TraceMetadataKey.INLINE_MEDIA_COUNT] == "2"
    assert metadata[TraceMetadataKey.INLINE_MEDIA_DROPPED_COUNT] == "1"

    uc_trace.set_inputs({"text": "media removed"})

    metadata = _trace_metadata()
    assert TraceMetadataKey.INLINE_MEDIA_COUNT not in metadata
    assert TraceMetadataKey.INLINE_MEDIA_DROPPED_COUNT not in metadata


def test_uc_trace_without_media_records_no_counts(uc_trace):
    uc_trace.set_inputs({"question": "What is MLflow?"})
    uc_trace.set_outputs({"answer": "An open-source platform."})

    metadata = _trace_metadata()
    assert TraceMetadataKey.INLINE_MEDIA_COUNT not in metadata
    assert TraceMetadataKey.INLINE_MEDIA_DROPPED_COUNT not in metadata


def test_uc_trace_records_referenced_volumes_and_leaves_refs_untouched(uc_trace):
    ref = Attachment(content_type="image/png", content_bytes=PNG_BYTES).ref(
        UC_TRACE_ID, volume_path="/Volumes/main/agents/media/tr/photo.png"
    )
    uc_trace.set_inputs({"photo": ref, "image": PNG_DATA_URI})

    assert uc_trace.inputs == {"photo": ref, "image": PNG_DATA_URI}
    metadata = _trace_metadata()
    assert metadata[TraceMetadataKey.REFERENCED_VOLUME_PREFIX + "main.agents.media"] == "1"
    assert metadata[TraceMetadataKey.INLINE_MEDIA_COUNT] == "1"


def test_uc_trace_stores_reference_to_volume_file(uc_trace):
    path = "/Volumes/main/claims/photos/claim_1.png"
    with mock.patch("mlflow.entities.span._logger.warning") as mock_warning:
        uc_trace.set_inputs({"photo": Attachment.from_uc_volume(path)})

    ref = uc_trace.inputs["photo"]
    assert Attachment.parse_ref(ref)["volume_path"] == path
    assert len(uc_trace._attachments) == 0
    mock_warning.assert_not_called()
    metadata = _trace_metadata()
    assert metadata[TraceMetadataKey.REFERENCED_VOLUME_PREFIX + "main.claims.photos"] == "1"
    assert TraceMetadataKey.INLINE_MEDIA_COUNT not in metadata


# --- Unity Catalog traces with an attachment volume ---

VOLUME = "catalog.schema.prefix_attachments"
TRACE_FOLDER = "/Volumes/catalog/schema/prefix_attachments/0123456789abcdef0123456789abcdef"


def _volume_path(content_bytes):
    return f"{TRACE_FOLDER}/{hashlib.sha256(content_bytes).hexdigest()}"


def _register_uc_trace(span, attachment_volume):
    trace_info = create_test_trace_info(UC_TRACE_ID)
    trace_info.trace_location = TraceLocation.from_databricks_uc_table_prefix(
        "catalog", "schema", "prefix"
    )
    trace_info.trace_location.uc_table_prefix.attachment_volume = attachment_volume
    InMemoryTraceManager.get_instance().register_trace(span._span.context.trace_id, trace_info)


@pytest.fixture
def volume_span():
    span = _make_live_span(trace_id=UC_TRACE_ID)
    _register_uc_trace(span, VOLUME)
    yield span
    InMemoryTraceManager.reset()


def _parsed(ref):
    parsed = Attachment.parse_ref(ref)
    assert parsed is not None, ref
    return parsed


def test_volume_trace_references_data_uri_in_the_volume(volume_span):
    volume_span.set_inputs({"image": PNG_DATA_URI})

    ref = volume_span.inputs["image"]
    assert _parsed(ref)["volume_path"] == _volume_path(PNG_BYTES)
    assert _parsed(ref)["content_type"] == "image/png"
    (media,) = volume_span._captured_media.values()
    assert media.ref == ref
    assert media.attachment.content_bytes == PNG_BYTES
    assert media.inline_value == PNG_DATA_URI
    # Not uploaded through the trace's artifact location, which UC traces don't have.
    assert volume_span._attachments == {}
    with InMemoryTraceManager.get_instance().get_trace(UC_TRACE_ID) as trace:
        metadata = trace.info.trace_metadata
    assert metadata[TraceMetadataKey.REFERENCED_VOLUME_PREFIX + VOLUME] == "1"
    assert TraceMetadataKey.INLINE_MEDIA_COUNT not in metadata


def test_volume_trace_keeps_the_provider_block_around_the_reference(volume_span):
    data = base64.b64encode(PNG_BYTES).decode()
    block = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}
    volume_span.set_inputs({"messages": [{"role": "user", "content": [block]}]})

    converted = volume_span.inputs["messages"][0]["content"][0]
    assert converted["source"]["type"] == "base64"
    assert _parsed(converted["source"]["data"])["volume_path"] == _volume_path(PNG_BYTES)
    (media,) = volume_span._captured_media.values()
    assert media.inline_value == data


def test_volume_trace_references_explicit_attachment(volume_span):
    with mock.patch("mlflow.entities.span._logger.warning") as mock_warning:
        volume_span.set_outputs({
            "image": Attachment(content_type="image/png", content_bytes=PNG_BYTES)
        })

    assert _parsed(volume_span.outputs["image"])["volume_path"] == _volume_path(PNG_BYTES)
    (media,) = volume_span._captured_media.values()
    # Explicit attachments go back inline as a data URI, like traces without a volume.
    assert media.inline_value == PNG_DATA_URI
    mock_warning.assert_not_called()


def test_volume_trace_same_bytes_share_one_file(volume_span):
    volume_span.set_inputs({"images": [PNG_DATA_URI, PNG_DATA_URI]})

    first, second = volume_span.inputs["images"]
    assert first != second
    assert _parsed(first)["volume_path"] == _parsed(second)["volume_path"]
    assert len(volume_span._captured_media) == 2


def test_volume_trace_without_extraction_only_captures_explicit_attachments(
    volume_span, monkeypatch
):
    monkeypatch.setenv("MLFLOW_TRACE_EXTRACT_ATTACHMENTS", "false")
    volume_span.set_inputs({
        "data_uri": PNG_DATA_URI,
        "attachment": Attachment(content_type="image/png", content_bytes=PNG_BYTES),
    })

    assert volume_span.inputs["data_uri"] == PNG_DATA_URI
    assert _parsed(volume_span.inputs["attachment"])["volume_path"] == _volume_path(PNG_BYTES)
    assert len(volume_span._captured_media) == 1


def test_volume_trace_still_discards_attachments_over_the_size_limit(volume_span, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACE_MAX_ATTACHMENT_SIZE", "1")
    volume_span.set_inputs({"image": PNG_DATA_URI})

    assert "[Attachment too large:" in volume_span.inputs["image"]
    assert volume_span._captured_media == {}


@pytest.mark.parametrize("volume", [None, "", "not-a-volume", "catalog.schema"])
def test_uc_trace_without_a_usable_volume_keeps_media_inline(volume):
    span = _make_live_span(trace_id=UC_TRACE_ID)
    _register_uc_trace(span, volume)
    try:
        span.set_inputs({"image": PNG_DATA_URI})
        assert span.inputs["image"] == PNG_DATA_URI
        assert span._captured_media == {}
    finally:
        InMemoryTraceManager.reset()


def test_non_uc_trace_ignores_attachment_volume():
    span = _make_live_span()
    span.set_inputs({"image": PNG_DATA_URI})

    assert _parsed(span.inputs["image"])["volume_path"] is None
    assert span._captured_media == {}
    assert len(span._attachments) == 1


def test_captured_media_to_upload_skips_media_no_longer_referenced(volume_span):
    other_bytes = b"other image bytes"
    other_uri = f"data:image/png;base64,{base64.b64encode(other_bytes).decode()}"
    volume_span.set_inputs({"image": other_uri})
    volume_span.set_inputs({"image": PNG_DATA_URI})
    volume_span.set_outputs({"image": Attachment(content_type="image/png", content_bytes=b"out")})

    to_upload = volume_span._captured_media_to_upload()

    assert [media.volume_path for media in to_upload] == [
        _volume_path(PNG_BYTES),
        _volume_path(b"out"),
    ]


def test_store_captured_media_inline_puts_the_original_form_back(volume_span):
    data = base64.b64encode(PNG_BYTES).decode()
    block = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}
    volume_span.set_inputs({
        "messages": [{"role": "user", "content": [block]}],
        "uri": PNG_DATA_URI,
    })
    volume_span.set_outputs({"image": Attachment(content_type="image/png", content_bytes=b"out")})

    volume_span._store_captured_media_inline({_volume_path(PNG_BYTES)})

    assert volume_span.inputs == {
        "messages": [{"role": "user", "content": [block]}],
        "uri": PNG_DATA_URI,
    }
    # Media whose file was accepted keeps its reference.
    assert _parsed(volume_span.outputs["image"])["volume_path"] == _volume_path(b"out")
    with InMemoryTraceManager.get_instance().get_trace(UC_TRACE_ID) as trace:
        metadata = trace.info.trace_metadata
    assert metadata[TraceMetadataKey.INLINE_MEDIA_COUNT] == "2"
    # The volume is still referenced by the outputs.
    assert metadata[TraceMetadataKey.REFERENCED_VOLUME_PREFIX + VOLUME] == "1"


@pytest.mark.usefixtures("small_inline_budget")
def test_store_captured_media_inline_keeps_to_the_span_budget(volume_span):
    first = _data_uri(200)
    second = _data_uri(300)
    third = _data_uri(100)
    volume_span.set_inputs({"images": [first, second]})
    volume_span.set_outputs({"image": third})
    paths = {media.volume_path for media in volume_span._captured_media.values()}

    volume_span._store_captured_media_inline(paths)

    # Inputs, then outputs, keeping each item that fits in what's left of the budget.
    images = volume_span.inputs["images"]
    assert images[0] == first
    assert images[1].startswith("[Attachment not stored: image/png, 0.3 KiB doesn't fit")
    assert volume_span.outputs["image"] == third
    with InMemoryTraceManager.get_instance().get_trace(UC_TRACE_ID) as trace:
        metadata = trace.info.trace_metadata
    assert metadata[TraceMetadataKey.INLINE_MEDIA_COUNT] == "2"
    assert metadata[TraceMetadataKey.INLINE_MEDIA_DROPPED_COUNT] == "1"
    # No reference to the volume is left.
    assert TraceMetadataKey.REFERENCED_VOLUME_PREFIX + VOLUME not in metadata


def test_store_captured_media_inline_ignores_other_paths(volume_span):
    volume_span.set_inputs({"image": PNG_DATA_URI})
    ref = volume_span.inputs["image"]

    volume_span._store_captured_media_inline({f"{TRACE_FOLDER}/other"})

    assert volume_span.inputs["image"] == ref


def test_volume_trace_references_media_inside_framework_objects(volume_span):
    class Message(BaseModel):
        role: str
        image: str

    volume_span.set_inputs({"message": Message(role="user", image=PNG_DATA_URI)})

    image = volume_span.inputs["message"]["image"]
    assert _parsed(image)["volume_path"] == _volume_path(PNG_BYTES)
    assert len(volume_span._captured_media) == 1


# --- OTLP-only export ---


@pytest.fixture
def otlp_only_exporter(monkeypatch):
    # Spans go only to an OTLP endpoint, so no MLflow processor runs to store attachments.
    exporter = InMemorySpanExporter()
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://localhost:4317")
    monkeypatch.delenv(MLFLOW_TRACE_ENABLE_OTLP_DUAL_EXPORT.name, raising=False)
    with mock.patch("mlflow.tracing.provider.get_otlp_exporter", return_value=exporter):
        mlflow.tracing.reset()
        yield exporter
    mlflow.tracing.reset()


def _exported_attribute(exporter, key):
    tracer_provider.get().force_flush()
    (exported,) = exporter.get_finished_spans()
    return json.loads(exported.attributes[key])


@pytest.mark.parametrize(
    "block",
    [
        pytest.param(
            _anthropic_pdf_block(base64.b64encode(PDF_BYTES).decode()), id="anthropic-pdf"
        ),
        pytest.param(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": base64.b64encode(PNG_BYTES).decode(),
                },
            },
            id="anthropic-image",
        ),
        pytest.param(_bedrock_pdf_block(base64.b64encode(PDF_BYTES).decode()), id="bedrock-pdf"),
        pytest.param(_bedrock_pdf_block(repr(PDF_BYTES)), id="bedrock-pdf-raw-bytes"),
        pytest.param({"type": "image_url", "image_url": {"url": PNG_DATA_URI}}, id="openai-image"),
    ],
)
def test_otlp_only_export_keeps_media_inline(otlp_only_exporter, block):
    with mlflow.start_span("llm") as span:
        span.set_inputs({"messages": [{"role": "user", "content": [block]}]})

    inputs = _exported_attribute(otlp_only_exporter, SpanAttributeKey.INPUTS)
    assert inputs["messages"][0]["content"][0] == block


def test_otlp_only_export_inlines_explicit_attachment(otlp_only_exporter):
    with mlflow.start_span("tool") as span:
        span.set_outputs({"chart": Attachment(content_type="image/png", content_bytes=PNG_BYTES)})

    outputs = _exported_attribute(otlp_only_exporter, SpanAttributeKey.OUTPUTS)
    assert outputs["chart"] == PNG_DATA_URI


def test_otlp_only_export_keeps_volume_file_reference(otlp_only_exporter):
    # The file is already in a Volume, so its reference stays a reference.
    path = "/Volumes/main/claims/photos/claim_1.png"
    with mlflow.start_span("tool") as span:
        span.set_inputs({"photo": Attachment.from_uc_volume(path)})

    ref = _exported_attribute(otlp_only_exporter, SpanAttributeKey.INPUTS)["photo"]
    assert Attachment.parse_ref(ref)["volume_path"] == path
