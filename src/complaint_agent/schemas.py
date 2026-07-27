from typing import Literal

from pydantic import BaseModel, Field


# Literal restricts the model to one of these normalized issue categories.
IssueType = Literal[
    "refund",
    "cancellation",
    "delivery",
    "warranty",
    "billing",
    "subscription",
    "other",
]


class ComplaintDetailsInput(BaseModel):
    """Structured OUTPUT of the intake agent for the latest user message.

    Every field is optional because a single message may contain only one new
    fact. The workflow merges non-null fields into ``ComplaintState``.
    """

    company: str | None = Field(None, description="Company involved in the complaint.")
    country: str | None = Field(None, description="Country whose company policy is relevant.")
    issue_type: IssueType | None = Field(None, description="Primary category of the complaint.")
    description: str | None = Field(None, description="Concise description of what went wrong.")
    desired_resolution: str | None = Field(
        None,
        description="Outcome requested by the user, such as a refund or replacement.",
    )
    order_id: str | None = Field(None, description="Order, booking, or transaction identifier.")
    transaction_date: str | None = Field(None, description="Transaction date as YYYY-MM-DD.")
    amount: float | None = Field(None, ge=0, description="Disputed transaction amount.")
    currency: str | None = Field(None, description="ISO currency code such as INR or USD.")


class UploadedDocument(BaseModel):
    """Metadata returned by the upload API and stored in workflow state."""
    id: str
    filename: str
    content_type: str | None = None
    path: str


class EvidenceItem(BaseModel):
    """One factual claim extracted from one uploaded document."""
    id: str
    document_id: str
    document_name: str
    page: int | None = None
    evidence_type: Literal[
        "payment",
        "order",
        "cancellation",
        "refund_promise",
        "support_message",
        "bank_record",
        "delivery",
        "warranty",
        "other",
    ]
    statement: str
    excerpt: str
    date: str | None = None
    amount: float | None = None
    currency: str | None = None


class EvidenceExtractionResult(BaseModel):
    """Validated output contract for the evidence agent."""
    items: list[EvidenceItem] = []
    warnings: list[str] = []


class PolicySource(BaseModel):
    """One web source inspected by the policy research agent."""
    company: str
    policy_type: str
    source_title: str
    source_url: str
    official_source: bool
    relevant_text: str
    retrieved_at: str


class PolicyResearchResult(BaseModel):
    """Validated output contract for policy research."""
    summary: str
    relevant_points: list[str] = []
    sources: list[PolicySource] = []
    limitations: list[str] = []


class TimelineEvent(BaseModel):
    """A normalized event linked to evidence when supporting evidence exists."""
    date: str | None = None
    event: str
    evidence_ids: list[str] = []
    confidence: Literal["confirmed", "user_reported", "uncertain"]


class TimelineResult(BaseModel):
    """Validated output contract for the timeline agent."""
    events: list[TimelineEvent] = []
    conflicts: list[str] = []


class CaseStrategy(BaseModel):
    """Practical case assessment; missing evidence is advisory, not required."""
    case_summary: str
    requested_resolution: str
    strongest_evidence_ids: list[str] = []
    missing_evidence: list[str] = []
    recommended_actions: list[str] = []
    limitations: list[str] = []


class ComplaintDraft(BaseModel):
    """Long-form and short-form versions produced by the writer agent."""
    subject: str
    formal_body: str
    short_message: str
    requested_resolution: str
    attachment_ids: list[str] = []
    policy_links: list[str] = []


class ReviewIssue(BaseModel):
    """One actionable problem identified in a generated draft."""
    severity: Literal["high", "medium", "low"]
    issue: str
    recommendation: str


class ReviewResult(BaseModel):
    """Reviewer decision used to route to either revision or completion."""
    approved: bool
    issues: list[ReviewIssue] = []


class FollowUpResponse(BaseModel):
    """Grounded answer to a question about an already completed case."""

    answer: str


class ChatRequest(BaseModel):
    """JSON body accepted by POST /api/chat."""
    thread_id: str
    message: str
    uploaded_document_ids: list[str] = []


class ChatResponse(BaseModel):
    """Stable API response consumed by the React frontend."""
    thread_id: str
    status: str
    message: str
    result: dict | None = None
