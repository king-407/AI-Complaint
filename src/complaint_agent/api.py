from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from langchain.agents.structured_output import StructuredOutputValidationError
from langchain.messages import HumanMessage

from complaint_agent.config import settings
from complaint_agent.document_tools import (
    IMAGE_SUFFIXES,
    MAX_SCREENSHOT_BYTES,
    TEXT_DOCUMENT_SUFFIXES,
    validate_image_bytes,
)
from complaint_agent.schemas import (
    ChatRequest,
    ChatResponse,
    UploadedDocument,
)
from complaint_agent.workflow import complaint_graph


# FastAPI exposes the workflow to the browser frontend.
app = FastAPI(
    title="Consumer Complaint Assistant",
    version="0.1.0",
)
# During local development Vite serves the frontend from port 5173.
app.add_middleware(
    CORSMiddleware,
    # Browsers treat localhost and 127.0.0.1 as different origins.
    # Permit both addresses used by the local Vite development server.
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Temporary in-process lookup. Restarting the backend clears this registry.
document_registry: dict[str, UploadedDocument] = {}


@app.on_event("startup")
def prepare_upload_directory() -> None:
    settings.upload_dir.mkdir(parents=True, exist_ok=True)


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "model": settings.gemini_model,
    }


@app.post("/api/documents", response_model=UploadedDocument)
async def upload_document(file: UploadFile = File(...)) -> UploadedDocument:
    """Validate, save, and register one evidence document."""

    # Validate by extension before reading or parsing the file.
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in TEXT_DOCUMENT_SUFFIXES | IMAGE_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail="Upload a PDF, DOCX, TXT, MD, CSV, PNG, JPG, JPEG, or WEBP file.",
        )

    document_id = str(uuid4())
    # Store using a generated ID, never the user-supplied filename.
    safe_path = (settings.upload_dir / f"{document_id}{suffix}").resolve()
    upload_root = settings.upload_dir.resolve()
    if upload_root not in safe_path.parents:
        raise HTTPException(status_code=400, detail="Invalid upload path.")

    # Enforce a simple 10 MB upload limit.
    content = await file.read()
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File size exceeds 10 MB.")
    if suffix in IMAGE_SUFFIXES:
        if len(content) > MAX_SCREENSHOT_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Screenshot size exceeds 5 MB.",
            )
        if not validate_image_bytes(suffix, content):
            raise HTTPException(
                status_code=400,
                detail="The uploaded screenshot content does not match its extension.",
            )
    safe_path.write_bytes(content)

    document = UploadedDocument(
        id=document_id,
        filename=file.filename or f"document{suffix}",
        content_type=file.content_type,
        path=str(safe_path),
    )
    document_registry[document_id] = document
    return document


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Continue one checkpointed complaint conversation."""

    # MemorySaver uses thread_id to find this conversation's previous state.
    config = {"configurable": {"thread_id": request.thread_id}}
    current = complaint_graph.get_state(config).values

    # Merge newly referenced uploads with documents already attached to the case.
    documents = list(current.get("uploaded_documents", []))
    known_ids = {item["id"] for item in documents}
    for document_id in request.uploaded_document_ids:
        document = document_registry.get(document_id)
        if document is None:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown uploaded document: {document_id}",
            )
        if document.id not in known_ids:
            documents.append(document.model_dump(mode="json"))

    # Each API call adds one new human message. Existing messages are restored
    # automatically by the graph checkpointer for this thread ID.
    graph_input: dict = {
        "messages": [HumanMessage(content=request.message)],
    }
    if documents:
        graph_input["uploaded_documents"] = documents

    try:
        state = complaint_graph.invoke(graph_input, config=config)
    except StructuredOutputValidationError as exc:
        # Give the frontend an actionable response instead of an opaque 500.
        raise HTTPException(
            status_code=502,
            detail="An AI specialist returned invalid structured data after retrying.",
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    last_message = state["messages"][-1].content
    status = state.get("status", "unknown")
    result = None
    # Intermediate responses contain the next question. The complete package
    # is sent only after the workflow reaches a terminal status.
    if status in {"complete", "needs_human_review"}:
        strategy = state.get("case_strategy") or {}
        result = {
            "case_summary": strategy.get("case_summary"),
            "timeline": state.get("timeline", []),
            "policy_summary": state.get("policy_summary"),
            "missing_evidence": strategy.get("missing_evidence", []),
            "recommended_actions": strategy.get("recommended_actions", []),
            "complaint_draft": state.get("complaint_draft"),
            "review_result": state.get("review_result"),
        }

    return ChatResponse(
        thread_id=request.thread_id,
        status=status,
        message=str(last_message),
        result=result,
    )
