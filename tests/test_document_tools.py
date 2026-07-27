from pathlib import Path

import pytest

from complaint_agent.document_tools import (
    build_evidence_message,
    build_document_payload,
    extract_document_text,
    validate_image_bytes,
)


def test_extracts_plain_text(tmp_path: Path) -> None:
    # tmp_path gives each test an isolated temporary directory.
    document = tmp_path / "receipt.txt"
    document.write_text("Order ABC123\nTotal: INR 8500", encoding="utf-8")

    assert "ABC123" in extract_document_text(str(document))


def test_rejects_unsupported_type(tmp_path: Path) -> None:
    # Unsupported evidence formats fail explicitly.
    document = tmp_path / "image.png"
    document.write_bytes(b"not-an-image")

    with pytest.raises(ValueError, match="Unsupported document type"):
        extract_document_text(str(document))


def test_payload_preserves_document_error(tmp_path: Path) -> None:
    # One missing document should become an error item, not crash the batch.
    payload = build_document_payload(
        [
            {
                "id": "missing-1",
                "filename": "missing.pdf",
                "path": str(tmp_path / "missing.pdf"),
            }
        ]
    )

    assert payload[0]["id"] == "missing-1"
    assert "error" in payload[0]


def test_validates_png_signature() -> None:
    assert validate_image_bytes(".png", b"\x89PNG\r\n\x1a\nrest")
    assert not validate_image_bytes(".png", b"not-a-png")


def test_builds_multimodal_screenshot_message(tmp_path: Path) -> None:
    screenshot = tmp_path / "refund.png"
    screenshot.write_bytes(b"\x89PNG\r\n\x1a\nexample")

    content = build_evidence_message(
        [
            {
                "id": "image-1",
                "filename": "refund.png",
                "content_type": "image/png",
                "path": str(screenshot),
            }
        ],
        company="Example",
        issue_type="refund",
    )

    assert content[0]["type"] == "text"
    assert content[1]["type"] == "image"
    assert content[1]["mime_type"] == "image/png"
    assert content[1]["base64"]
