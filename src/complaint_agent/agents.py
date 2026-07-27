from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_google_genai import ChatGoogleGenerativeAI

from complaint_agent.config import settings
from complaint_agent.schemas import (
    CaseStrategy,
    ComplaintDetailsInput,
    ComplaintDraft,
    EvidenceExtractionResult,
    FollowUpResponse,
    PolicyResearchResult,
    ReviewResult,
    TimelineResult,
)
from complaint_agent.web_tools import open_webpage, search_web


def build_model() -> ChatGoogleGenerativeAI:
    """Create the configured Gemini chat model."""

    if not settings.google_api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is missing. Copy .env.example to .env and add your key."
        )

    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.google_api_key,
        # Zero makes extraction/review more consistent and less creative.
        temperature=0,
    )


def build_agents() -> dict:
    """Construct role-specific agents that share one configured Gemini model.

    ``response_format`` validates what an agent returns. The specialist input
    is assembled by its LangGraph node and supplied through ``messages``.
    Tools are granted only to agents that genuinely require them.
    """

    model = build_model()

    return {
        # Natural-language user message -> normalized complaint facts.
        "intake": create_agent(
            model=model,
            tools=[],  # Extraction needs reasoning, not an external action.
            name="complaint_intake_agent",
            # ToolStrategy lets LangChain show validation errors to the model
            # and retry when Gemini returns the wrong fields or field types.
            response_format=ToolStrategy(ComplaintDetailsInput),
            system_prompt=(
                "Extract only complaint facts explicitly provided in the latest user message. "
                "Do not erase known facts, guess identifiers, infer dates, or invent amounts. "
                "Do not infer desired_resolution merely because the user says a refund, delivery, "
                "or replacement is missing; set it only when the user explicitly states the "
                "outcome they want or request. "
                "Use ISO currency codes. Return null for facts not present in the latest message."
            ),
        ),
        # Uploaded document text -> cited EvidenceExtractionResult.
        "evidence": create_agent(
            model=model,
            tools=[],
            name="document_evidence_agent",
            response_format=ToolStrategy(EvidenceExtractionResult),
            system_prompt=(
                "Extract factual evidence from supplied document text. Preserve short exact "
                "excerpts and document IDs. Do not make legal conclusions. Use warnings for "
                "unreadable or unsupported documents and return an empty list when none exist."
            ),
        ),
        # The only specialist allowed to search and open public webpages.
        "policy": create_agent(
            model=model,
            tools=[search_web, open_webpage],
            name="official_policy_researcher",
            response_format=ToolStrategy(PolicyResearchResult),
            system_prompt=(
                "Find the company policy relevant to the supplied complaint. Search narrowly, "
                "prefer the official company domain, open the actual page, and summarize only "
                "content you retrieved. Never treat a search snippet as policy. Include the exact "
                "URL, retrieval timestamp, and limitations. If no official source is verifiable, "
                "return no sources and say so clearly."
            ),
        ),
        # Case facts + evidence -> chronological events and conflicts.
        "timeline": create_agent(
            model=model,
            tools=[],
            name="complaint_timeline_agent",
            response_format=ToolStrategy(TimelineResult),
            system_prompt=(
                "Build a chronological complaint timeline from normalized case facts and evidence. "
                "Link confirmed events to evidence IDs. Label unsupported user claims as "
                "user_reported, preserve uncertainty, and report conflicting dates."
            ),
        ),
        # All researched material -> recommended case approach/evidence gaps.
        "strategy": create_agent(
            model=model,
            tools=[],
            name="case_strategy_agent",
            response_format=ToolStrategy(CaseStrategy),
            system_prompt=(
                "Create a practical, non-legal complaint strategy grounded in the supplied state. "
                "Identify strongest evidence and contextual evidence gaps. Missing evidence is a "
                "recommendation, not a mandatory requirement. Never claim a policy violation or "
                "legal entitlement unless explicitly established by the supplied evidence."
            ),
        ),
        # Approved facts and strategy -> complaint text.
        "writer": create_agent(
            model=model,
            tools=[],
            name="complaint_writer_agent",
            response_format=ToolStrategy(ComplaintDraft),
            system_prompt=(
                "Draft a concise, professional consumer complaint using only supplied facts, "
                "timeline, strategy, and policy sources. Attribute promises to the correct source. "
                "Do not invent dates, amounts, legal claims, recipients, or attachments."
            ),
        ),
        # Draft + source material -> approval decision and correction list.
        "reviewer": create_agent(
            model=model,
            tools=[],
            name="complaint_reviewer_agent",
            response_format=ToolStrategy(ReviewResult),
            system_prompt=(
                "Review the complaint draft against the supplied evidence, timeline, strategy, and "
                "policy sources. Reject factual inconsistencies, unsupported claims, fabricated "
                "policy statements, unnecessary sensitive information, or an unclear resolution. "
                "Return actionable findings; approve only when no material issue remains."
            ),
        ),
        # Completed case package + user question -> grounded conversational answer.
        "followup": create_agent(
            model=model,
            tools=[],
            name="complaint_followup_agent",
            response_format=ToolStrategy(FollowUpResponse),
            system_prompt=(
                "Answer the user's follow-up question using only the supplied completed complaint "
                "case. Explain reviewer concerns directly when asked whether the result is reliable. "
                "Do not rerun research, invent facts, or claim certainty unsupported by the case. "
                "If the case does not contain the answer, clearly say what information is missing."
            ),
        ),
    }
