import base64
import json
import mimetypes
from pathlib import Path
from typing import Any

from docx import Document
from pypdf import PdfReader


TEXT_DOCUMENT_SUFFIXES = {".pdf", ".docx", ".txt", ".md", ".csv"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
MAX_SCREENSHOTS_PER_CASE = 3
MAX_SCREENSHOT_BYTES = 5 * 1024 * 1024


def is_supported_image(path_value: str) -> bool:
    """Return whether a path has a screenshot extension supported by Gemini."""

    return Path(path_value).suffix.lower() in IMAGE_SUFFIXES


def validate_image_bytes(suffix: str, content: bytes) -> bool:
    """Verify that uploaded bytes match the declared screenshot extension."""

    suffix = suffix.lower()
    if suffix == ".png":
        return content.startswith(b"\x89PNG\r\n\x1a\n")
    if suffix in {".jpg", ".jpeg"}:
        return content.startswith(b"\xff\xd8\xff")
    if suffix == ".webp":
        return (
            len(content) >= 12
            and content.startswith(b"RIFF")
            and content[8:12] == b"WEBP"
        )
    return False


def extract_document_text(path_value: str) -> str:
    """Extract text locally from a supported uploaded document."""

    # resolve() normalizes the path before it is opened.
    path = Path(path_value).resolve()
    if not path.is_file():
        raise ValueError(f"Uploaded document does not exist: {path.name}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        # Keep page markers so the evidence agent can cite a page number.
        reader = PdfReader(str(path))
        pages = [
            f"[Page {index}]\n{page.extract_text() or ''}"
            for index, page in enumerate(reader.pages, start=1)
        ]
        return "\n\n".join(pages)

    if suffix == ".docx":
        # A DOCX is read paragraph by paragraph; no LLM is needed here.
        document = Document(str(path))
        return "\n".join(paragraph.text for paragraph in document.paragraphs)

    if suffix in {".txt", ".md", ".csv"}:
        return path.read_text(encoding="utf-8", errors="replace")

    raise ValueError(
        f"Unsupported document type '{suffix}'. Upload PDF, DOCX, TXT, MD, or CSV."
    )


def build_document_payload(documents: list[dict]) -> list[dict]:
    """Attach extracted text to document metadata for the evidence agent."""

    payload: list[dict] = []
    for document in documents:
        try:
            text = extract_document_text(document["path"])
            payload.append(
                {
                    "id": document["id"],
                    "filename": document["filename"],
                    # Limit prompt size so one large upload cannot overwhelm
                    # the model context window.
                    "text": text[:80_000],
                }
            )
        except (OSError, ValueError) as exc:
            # Preserve a per-file error instead of failing the whole case.
            payload.append(
                {
                    "id": document["id"],
                    "filename": document["filename"],
                    "error": str(exc),
                }
            )
    return payload


def build_evidence_message(
    documents: list[dict[str, Any]],
    *,
    company: str | None,
    issue_type: str | None,
) -> list[dict[str, Any]]:
    """Create one multimodal LangChain message for the evidence agent.

    Text documents are parsed locally and included in the text block. Up to
    three screenshots are embedded as base64 image blocks in the same message,
    so screenshot support does not require a separate LLM invocation.
    """

    text_documents = [
        document
        for document in documents
        if not is_supported_image(document.get("path", ""))
    ]
    screenshots = [
        document
        for document in documents
        if is_supported_image(document.get("path", ""))
    ]

    payload = {
        "company": company,
        "issue_type": issue_type,
        "documents": build_document_payload(text_documents),
        "screenshots": [
            {
                "id": document["id"],
                "filename": document["filename"],
                "instruction": "Extract visible complaint evidence from the following image.",
            }
            for document in screenshots[:MAX_SCREENSHOTS_PER_CASE]
        ],
    }
    content: list[dict[str, Any]] = [
        {"type": "text", "text": json.dumps(payload)}
    ]

    for document in screenshots[:MAX_SCREENSHOTS_PER_CASE]:
        path = Path(document["path"]).resolve()
        image_bytes = path.read_bytes()
        if len(image_bytes) > MAX_SCREENSHOT_BYTES:
            continue
        mime_type = (
            document.get("content_type")
            or mimetypes.guess_type(path.name)[0]
            or "image/png"
        )
        content.append(
            {
                "type": "image",
                "base64": base64.b64encode(image_bytes).decode("ascii"),
                "mime_type": mime_type,
            }
        )

    return content
