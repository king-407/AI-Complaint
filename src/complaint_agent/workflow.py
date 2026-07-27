import json
from functools import lru_cache
from typing import Literal

from langchain.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from complaint_agent.agents import build_agents
from complaint_agent.config import settings
from complaint_agent.document_tools import build_evidence_message
from complaint_agent.schemas import ComplaintDetailsInput
from complaint_agent.state import ComplaintState


REQUIRED_FIELDS = ("company", "issue_type", "description", "desired_resolution")
# A narrative this long is detailed enough to preserve verbatim as the case
# description when the extraction model unexpectedly omits that field.
MIN_DESCRIPTION_WORDS = 8


def _structured(result: dict):
    structured = result.get("structured_response")
    if structured is None:
        raise RuntimeError("Specialist agent did not return its required structured output.")
    return structured


@lru_cache(maxsize=1)
def get_agents() -> dict:
    return build_agents()


def route_at_start(state: ComplaintState) -> Literal["intake", "followup"]:
    """Send questions about a finished case to Q&A instead of rerunning planning."""

    if state.get("status") in {"complete", "needs_human_review"}:
        return "followup"
    return "intake"


def intake_node(state: ComplaintState) -> Command:
    """Extract facts from the latest user message and merge non-null values."""

    latest_message = state["messages"][-1]
    result = get_agents()["intake"].invoke({"messages": [latest_message]})
    details: ComplaintDetailsInput = _structured(result)
    updates = {
        key: value
        for key, value in details.model_dump().items()
        if value is not None
    }

    # Description is allowed to be the user's own narrative. If Gemini extracts
    # the other fields but accidentally leaves description null, preserve a
    # sufficiently detailed message verbatim instead of asking forever.
    raw_message = latest_message.content
    if (
        "description" not in updates
        and isinstance(raw_message, str)
        and len(raw_message.split()) >= MIN_DESCRIPTION_WORDS
    ):
        updates["description"] = raw_message.strip()

    updates["status"] = "checking_readiness"
    return Command(update=updates)


def route_after_intake(
    state: ComplaintState,
) -> Literal["ask_missing"] | list[Literal["evidence", "policy"]]:
    missing = [field for field in REQUIRED_FIELDS if not state.get(field)]
    return "ask_missing" if missing else ["evidence", "policy"]


def ask_missing_node(state: ComplaintState) -> Command:
    missing = [field for field in REQUIRED_FIELDS if not state.get(field)]
    labels = {
        "company": "Which company is involved?",
        "issue_type": "What type of problem is this: refund, cancellation, delivery, warranty, billing, or subscription?",
        "description": "Please briefly describe what went wrong.",
        "desired_resolution": "What outcome do you want: refund, replacement, correction, or something else?",
    }
    question = labels[missing[0]]
    return Command(
        update={
            "messages": [AIMessage(content=question)],
            "status": "awaiting_user",
        }
    )


def evidence_node(state: ComplaintState) -> Command:
    content = build_evidence_message(
        state.get("uploaded_documents", []),
        company=state.get("company"),
        issue_type=state.get("issue_type"),
    )
    result = get_agents()["evidence"].invoke(
        {"messages": [{"role": "user", "content": content}]}
    )
    evidence = _structured(result)
    return Command(
        update={
            "extracted_evidence": [
                item.model_dump(mode="json") for item in evidence.items
            ]
        }
    )


def policy_node(state: ComplaintState) -> Command:
    payload = {
        "company": state["company"],
        "country": state.get("country"),
        "issue_type": state["issue_type"],
        "description": state["description"],
    }
    result = get_agents()["policy"].invoke(
        {"messages": [{"role": "user", "content": json.dumps(payload)}]}
    )
    policy = _structured(result)
    return Command(
        update={
            "policy_sources": [
                source.model_dump(mode="json") for source in policy.sources
            ],
            "policy_summary": policy.model_dump(mode="json"),
        }
    )


def timeline_node(state: ComplaintState) -> Command:
    payload = {
        "description": state["description"],
        "transaction_date": state.get("transaction_date"),
        "amount": state.get("amount"),
        "currency": state.get("currency"),
        "extracted_evidence": state.get("extracted_evidence", []),
    }
    result = get_agents()["timeline"].invoke(
        {"messages": [{"role": "user", "content": json.dumps(payload)}]}
    )
    timeline = _structured(result)
    return Command(
        update={
            "timeline": [event.model_dump(mode="json") for event in timeline.events],
            "timeline_conflicts": timeline.conflicts,
            "status": "timeline_created",
        }
    )


def strategy_node(state: ComplaintState) -> Command:
    payload = {
        "company": state["company"],
        "description": state["description"],
        "desired_resolution": state["desired_resolution"],
        "extracted_evidence": state.get("extracted_evidence", []),
        "timeline": state.get("timeline", []),
        "timeline_conflicts": state.get("timeline_conflicts", []),
        "policy_summary": state.get("policy_summary"),
    }
    result = get_agents()["strategy"].invoke(
        {"messages": [{"role": "user", "content": json.dumps(payload)}]}
    )
    strategy = _structured(result)
    return Command(
        update={
            "case_strategy": strategy.model_dump(mode="json"),
            "status": "strategy_created",
        }
    )


def writer_node(state: ComplaintState) -> Command:
    previous_review = state.get("review_result")
    revision_count = state.get("revision_count", 0)
    if previous_review and not previous_review.get("approved"):
        revision_count += 1

    payload = {
        "company": state["company"],
        "order_id": state.get("order_id"),
        "amount": state.get("amount"),
        "currency": state.get("currency"),
        "timeline": state.get("timeline", []),
        "case_strategy": state["case_strategy"],
        "policy_summary": state.get("policy_summary"),
        "previous_draft": state.get("complaint_draft"),
        "review_feedback": previous_review,
    }
    result = get_agents()["writer"].invoke(
        {"messages": [{"role": "user", "content": json.dumps(payload)}]}
    )
    draft = _structured(result)
    return Command(
        update={
            "complaint_draft": draft.model_dump(mode="json"),
            "revision_count": revision_count,
            "status": "draft_created",
        }
    )


def reviewer_node(state: ComplaintState) -> Command:
    payload = {
        "complaint_draft": state["complaint_draft"],
        "case_details": {
            "company": state["company"],
            "description": state["description"],
            "desired_resolution": state["desired_resolution"],
            "order_id": state.get("order_id"),
            "amount": state.get("amount"),
            "currency": state.get("currency"),
        },
        "timeline": state.get("timeline", []),
        "extracted_evidence": state.get("extracted_evidence", []),
        "policy_sources": state.get("policy_sources", []),
        "case_strategy": state["case_strategy"],
    }
    result = get_agents()["reviewer"].invoke(
        {"messages": [{"role": "user", "content": json.dumps(payload)}]}
    )
    review = _structured(result)
    return Command(
        update={
            "review_result": review.model_dump(mode="json"),
            "status": "complete" if review.approved else "revision_required",
        }
    )


def route_after_review(state: ComplaintState) -> Literal["writer", "finish"]:
    review = state["review_result"]
    if review["approved"] or state.get("revision_count", 0) >= settings.max_revisions:
        return "finish"
    return "writer"


def finish_node(state: ComplaintState) -> Command:
    review = state["review_result"]
    approved = bool(review.get("approved"))
    message = (
        "Your complaint package is ready."
        if approved
        else "The draft is available, but unresolved review issues remain."
    )
    return Command(
        update={
            "messages": [AIMessage(content=message)],
            "status": "complete" if approved else "needs_human_review",
        }
    )


def followup_node(state: ComplaintState) -> Command:
    """Answer from the saved case package without rerunning specialist agents."""

    payload = {
        "user_question": state["messages"][-1].content,
        "case": {
            "company": state.get("company"),
            "description": state.get("description"),
            "desired_resolution": state.get("desired_resolution"),
            "timeline": state.get("timeline", []),
            "policy_summary": state.get("policy_summary"),
            "case_strategy": state.get("case_strategy"),
            "complaint_draft": state.get("complaint_draft"),
            "review_result": state.get("review_result"),
            "status": state.get("status"),
        },
    }
    result = get_agents()["followup"].invoke(
        {"messages": [{"role": "user", "content": json.dumps(payload)}]}
    )
    followup = _structured(result)
    return Command(
        update={
            "messages": [AIMessage(content=followup.answer)],
            # Preserve the terminal state so later questions also use this route.
            "status": state.get("status", "complete"),
        }
    )


def build_workflow():
    graph = StateGraph(ComplaintState)

    graph.add_node("intake", intake_node)
    graph.add_node("ask_missing", ask_missing_node)
    graph.add_node("evidence", evidence_node)
    graph.add_node("policy", policy_node)
    graph.add_node("timeline", timeline_node)
    graph.add_node("strategy", strategy_node)
    graph.add_node("writer", writer_node)
    graph.add_node("reviewer", reviewer_node)
    graph.add_node("finish", finish_node)
    graph.add_node("followup", followup_node)

    graph.add_conditional_edges(
        START,
        route_at_start,
        {
            "intake": "intake",
            "followup": "followup",
        },
    )
    graph.add_conditional_edges(
        "intake",
        route_after_intake,
        {
            "ask_missing": "ask_missing",
            "evidence": "evidence",
            "policy": "policy",
        },
    )
    graph.add_edge("ask_missing", END)
    graph.add_edge(["evidence", "policy"], "timeline")
    graph.add_edge("timeline", "strategy")
    graph.add_edge("strategy", "writer")
    graph.add_edge("writer", "reviewer")
    graph.add_conditional_edges(
        "reviewer",
        route_after_review,
        {
            "writer": "writer",
            "finish": "finish",
        },
    )
    graph.add_edge("finish", END)
    graph.add_edge("followup", END)

    return graph.compile(checkpointer=MemorySaver())


complaint_graph = build_workflow()
