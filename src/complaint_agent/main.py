# Uvicorn imports ``app`` from this small entry point:
# uvicorn complaint_agent.main:app --reload
from complaint_agent.api import app

# Makes the module's intended public export explicit.
__all__ = ["app"]
