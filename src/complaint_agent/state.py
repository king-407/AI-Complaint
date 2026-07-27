from typing import Any

from langchain.agents import AgentState
from typing_extensions import NotRequired


class ComplaintState(AgentState):
    """Shared workflow memory and single source of truth for one complaint case.

    ``AgentState`` already supplies the ``messages`` field used by LangChain.
    Every LangGraph node receives this state, reads the fields it needs, and
    returns a ``Command(update=...)`` containing only the fields it produced.

    ``NotRequired`` means a field may be absent while the workflow is still
    collecting information. It does not mean the value is unimportant.
    """

    # Facts collected from the user's chat messages by the intake agent.
    company: NotRequired[str | None]
    country: NotRequired[str | None]
    issue_type: NotRequired[str | None]
    description: NotRequired[str | None]
    desired_resolution: NotRequired[str | None]

    order_id: NotRequired[str | None]
    transaction_date: NotRequired[str | None]
    amount: NotRequired[float | None]
    currency: NotRequired[str | None]

    # Uploaded file metadata and evidence extracted from those files.
    uploaded_documents: NotRequired[list[dict[str, Any]]]
    extracted_evidence: NotRequired[list[dict[str, Any]]]

    # Results produced by the specialist agents as the graph progresses.
    policy_sources: NotRequired[list[dict[str, Any]]]
    policy_summary: NotRequired[dict[str, Any] | None]
    timeline: NotRequired[list[dict[str, Any]]]
    timeline_conflicts: NotRequired[list[str]]
    case_strategy: NotRequired[dict[str, Any] | None]
    complaint_draft: NotRequired[dict[str, Any] | None]
    review_result: NotRequired[dict[str, Any] | None]

    # Workflow-control fields used for routing and the writer/reviewer loop.
    revision_count: NotRequired[int]
    status: NotRequired[str]
