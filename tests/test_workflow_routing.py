from complaint_agent.workflow import route_after_intake, route_after_review


def test_intake_routes_to_question_when_required_data_missing() -> None:
    # desired_resolution is absent, so research must not begin.
    route = route_after_intake(
        {
            "company": "Example",
            "issue_type": "refund",
            "description": "Refund is missing",
        }
    )
    assert route == "ask_missing"


def test_intake_starts_parallel_research_when_ready() -> None:
    # All four hard requirements are present; both independent branches start.
    route = route_after_intake(
        {
            "company": "Example",
            "issue_type": "refund",
            "description": "Refund is missing",
            "desired_resolution": "Full refund",
        }
    )
    assert route == ["evidence", "policy"]


def test_reviewer_routes_back_to_writer() -> None:
    # A rejected first draft is revised while the revision budget remains.
    route = route_after_review(
        {
            "review_result": {"approved": False},
            "revision_count": 0,
        }
    )
    assert route == "writer"
