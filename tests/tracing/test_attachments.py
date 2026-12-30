from pathlib import Path

import pytest

from mlflow.exceptions import MlflowException
from mlflow.tracing.attachments import _ATTACHMENT_REF_RE, Attachment, _volume_full_name


def test_attachment_init():
    att = Attachment(content_type="image/png", content_bytes=b"fakepng")
    assert att.id is not None
    assert att.content_type == "image/png"
    assert att.content_bytes == b"fakepng"


def test_attachment_ids_are_unique():
    a = Attachment(content_type="image/png", content_bytes=b"a")
    b = Attachment(content_type="image/png", content_bytes=b"b")
    assert a.id != b.id


def test_attachment_from_file(tmp_path):
    file = tmp_path / "test.png"
    file.write_bytes(b"fakepng")
    att = Attachment.from_file(file)
    assert att.content_type == "image/png"
    assert att.content_bytes == b"fakepng"


def test_attachment_from_file_explicit_content_type(tmp_path):
    file = tmp_path / "test.bin"
    file.write_bytes(b"data")
    att = Attachment.from_file(file, content_type="custom/type")
    assert att.content_type == "custom/type"


@pytest.mark.parametrize(
    ("suffix", "expected"),
    [
        (".png", "image/png"),
        (".jpg", "image/jpeg"),
        (".jpeg", "image/jpeg"),
        (".mp3", "audio/mpeg"),
        (".pdf", "application/pdf"),
        (".xyz_unknown", "application/octet-stream"),
    ],
)
def test_attachment_from_file_mime_inference(suffix, expected, tmp_path):
    file = tmp_path / f"test{suffix}"
    file.write_bytes(b"data")
    att = Attachment.from_file(file)
    assert att.content_type == expected


def test_attachment_ref():
    att = Attachment(content_type="image/png", content_bytes=b"data")
    ref = att.ref("tr-abc123")
    assert ref.startswith("mlflow-attachment://")
    assert att.id in ref
    parsed = Attachment.parse_ref(ref)
    assert parsed["content_type"] == "image/png"
    assert parsed["trace_id"] == "tr-abc123"
    assert parsed["size"] == 4


def test_parse_ref_valid():
    att = Attachment(content_type="audio/wav", content_bytes=b"data")
    ref = att.ref("tr-xyz")
    parsed = Attachment.parse_ref(ref)
    assert parsed is not None
    assert parsed["attachment_id"] == att.id
    assert parsed["content_type"] == "audio/wav"
    assert parsed["trace_id"] == "tr-xyz"
    assert parsed["size"] == 4


def test_parse_ref_invalid():
    assert Attachment.parse_ref("https://example.com") is None
    assert Attachment.parse_ref("not-a-uri") is None
    assert Attachment.parse_ref("mlflow-attachment://") is None


def test_ref_without_volume_path_omits_volume_params():
    ref = Attachment(content_type="image/png", content_bytes=b"data").ref("tr-abc123")

    assert "volume_path" not in ref
    assert Attachment.parse_ref(ref)["volume_path"] is None


def test_ref_with_volume_path_round_trips():
    att = Attachment(content_type="image/png", content_bytes=b"data")
    volume_path = "/Volumes/main/agents/media/tr-abc123/photo 1.png"

    parsed = Attachment.parse_ref(att.ref("tr-abc123", volume_path=volume_path))

    assert parsed == {
        "attachment_id": att.id,
        "content_type": "image/png",
        "trace_id": "tr-abc123",
        "size": 4,
        "volume_path": volume_path,
    }


@pytest.mark.parametrize(
    "volume_path",
    [
        "",
        "/tmp/photo.png",
        "/Volumes/main/agents/media",
        "/Volumes/main//media/photo.png",
        "/Volumes/main/agents/media/../other/photo.png",
    ],
)
def test_ref_rejects_volume_path_outside_a_volume(volume_path):
    att = Attachment(content_type="image/png", content_bytes=b"data")
    with pytest.raises(MlflowException, match="volume_path must be the path of a file"):
        att.ref("tr-abc123", volume_path=volume_path)


@pytest.mark.parametrize(
    "query",
    [
        "volume_path=%2Ftmp%2Fphoto.png",
        "volume_path=%2FVolumes%2Fmain%2Fagents%2Fmedia",
        "volume_path=%2FVolumes%2Fmain%2Fagents%2Fmedia%2F..%2Fother%2Fphoto.png",
    ],
)
def test_parse_ref_rejects_volume_path_outside_a_volume(query):
    ref = f"mlflow-attachment://abc?content_type=image%2Fpng&trace_id=tr-1&size=4&{query}"
    assert Attachment.parse_ref(ref) is None


@pytest.mark.parametrize(
    ("volume_path", "expected"),
    [
        ("/Volumes/main/agents/media/photo.png", "main.agents.media"),
        ("/Volumes/main/agents/media/tr-1/nested/photo.png", "main.agents.media"),
        ("/Volumes/main/agents/media", None),
        ("/Volumes/main/agents/media/", None),
        ("/tmp/main/agents/media/photo.png", None),
        ("/Volumes/main/agents/media/../other/photo.png", None),
        ("/Volumes/main/agents/../../photo.png", None),
        ("/Volumes/main/agents/./photo.png", None),
    ],
)
def test_volume_full_name(volume_path, expected):
    assert _volume_full_name(volume_path) == expected


@pytest.mark.parametrize(
    "text",
    [
        "{ref}",
        '{{"photo": "{ref}"}}',
        "![claim photo]({ref})",
        "See {ref}.",
        "See {ref}, then reply.",
        "Is this the photo: {ref}?",
        "Photo: {ref}: a dented door",
        "[{ref}]",
        "<{ref}>",
        "Photo:\n{ref}\nNext line",
    ],
)
@pytest.mark.parametrize("volume_path", [None, "/Volumes/main/claims/photos/claim 1.png"])
def test_attachment_ref_regex_finds_exactly_the_ref_in_text(text, volume_path):
    # Built here rather than in the parameters: each ref has a random ID, and pytest-xdist workers
    # must collect the same test IDs.
    if volume_path is None:
        attachment = Attachment(content_type="image/png", content_bytes=b"png")
    else:
        attachment = Attachment.from_uc_volume(volume_path)
    ref = attachment.ref("tr-123")
    assert _ATTACHMENT_REF_RE.findall(text.format(ref=ref)) == [ref]


def test_attachment_ref_regex_keeps_unescaped_slashes():
    ref = (
        "mlflow-attachment://abc?content_type=image/png&trace_id=tr-123"
        "&volume_path=/Volumes/main/claims/photos/claim_1.png"
    )
    assert _ATTACHMENT_REF_RE.findall(f"![claim photo]({ref})") == [ref]


def test_from_file_nonexistent_path():
    with pytest.raises(FileNotFoundError, match="nonexistent"):
        Attachment.from_file("/nonexistent/path/image.png")


def test_ref_roundtrips_special_characters_in_content_type():
    att = Attachment(content_type="application/vnd.custom+json", content_bytes=b"data")
    ref = att.ref("tr-123")
    parsed = Attachment.parse_ref(ref)
    assert parsed["content_type"] == "application/vnd.custom+json"
    assert parsed["size"] == 4


def test_parse_ref_without_size():
    uri = "mlflow-attachment://abc-123?content_type=image%2Fpng&trace_id=tr-456"
    parsed = Attachment.parse_ref(uri)
    assert parsed is not None
    assert parsed["attachment_id"] == "abc-123"
    assert parsed["content_type"] == "image/png"
    assert parsed["trace_id"] == "tr-456"
    assert parsed["size"] is None


def test_ref_size_reflects_content_length():
    content = b"x" * 1024
    att = Attachment(content_type="image/png", content_bytes=content)
    ref = att.ref("tr-001")
    parsed = Attachment.parse_ref(ref)
    assert parsed["size"] == 1024


@pytest.mark.parametrize("bad_size", ["abc", "-1", "-100", "0"])
def test_parse_ref_invalid_size(bad_size):
    uri = f"mlflow-attachment://abc-123?content_type=image%2Fpng&trace_id=tr-456&size={bad_size}"
    parsed = Attachment.parse_ref(uri)
    assert parsed is not None
    assert parsed["size"] is None


@pytest.mark.parametrize(
    ("path", "expected_content_type"),
    [
        ("/Volumes/main/claims/photos/claim_1.png", "image/png"),
        ("/Volumes/main/claims/docs/report.pdf", "application/pdf"),
        ("/Volumes/main/claims/raw/blob", "application/octet-stream"),
    ],
)
def test_from_uc_volume_guesses_content_type(path, expected_content_type):
    att = Attachment.from_uc_volume(path)

    assert att.volume_path == path
    assert att.content_type == expected_content_type
    assert att.content_bytes == b""


def test_from_uc_volume_accepts_a_path_object():
    path = "/Volumes/main/claims/photos/claim_1.png"
    att = Attachment.from_uc_volume(Path(path))

    assert att.volume_path == path
    assert att.content_type == "image/png"
    assert Attachment.parse_ref(att.ref("tr-abc123"))["volume_path"] == path


def test_from_uc_volume_with_content_type():
    att = Attachment.from_uc_volume("/Volumes/main/claims/raw/blob", content_type="audio/wav")
    assert att.content_type == "audio/wav"


@pytest.mark.parametrize(
    "path",
    [
        "/tmp/claim_1.png",
        "/Volumes/main/claims/photos",
        "/Volumes/main//photos/claim_1.png",
        "dbfs:/Volumes/main/claims/photos/claim_1.png",
    ],
)
def test_from_uc_volume_rejects_path_outside_a_volume(path):
    with pytest.raises(MlflowException, match="path must be the path of a file"):
        Attachment.from_uc_volume(path)


def test_from_uc_volume_ref_points_at_the_file_without_a_size():
    path = "/Volumes/main/claims/photos/claim_1.png"
    att = Attachment.from_uc_volume(path)

    ref = att.ref("tr-abc123")

    assert "size=" not in ref
    assert Attachment.parse_ref(ref) == {
        "attachment_id": att.id,
        "content_type": "image/png",
        "trace_id": "tr-abc123",
        "size": None,
        "volume_path": path,
    }


def test_attachment_with_bytes_has_no_volume_path():
    assert Attachment(content_type="image/png", content_bytes=b"data").volume_path is None
