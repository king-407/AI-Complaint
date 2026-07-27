import pytest
from pydantic import ValidationError

from complaint_agent.schemas import ComplaintDetailsInput, ReviewResult


def test_complaint_amount_cannot_be_negative() -> None:
    # Pydantic blocks invalid values before they can enter shared state.
    with pytest.raises(ValidationError):
        ComplaintDetailsInput(amount=-1)


def test_review_result_defaults_to_no_issues() -> None:
    # An approved review can omit the optional issue list.
    result = ReviewResult(approved=True)
    assert result.issues == []
