# Consumer Complaint Assistant

A stateful, evidence-first complaint assistant built with FastAPI, React,
LangChain `create_agent`, LangGraph, Pydantic, and Gemini 3.1 Flash-Lite.

The application:

1. Collects the minimum complaint information conversationally.
2. Extracts evidence from uploaded PDF, DOCX, TXT, MD, and CSV files.
3. Searches and summarizes relevant official company policy pages.
4. Builds an evidence-linked timeline.
5. Creates a non-legal complaint strategy, including contextual evidence gaps.
6. Drafts a formal email and short support message.
7. Runs a reviewer–writer correction loop before presenting the result.

It does **not** automatically send complaints or provide legal advice.

## Architecture

```text
React → FastAPI → LangGraph
                    ├── Intake agent
                    ├── Document evidence agent ─┐
                    ├── Policy research agent ───┤ (parallel)
                    ├── Timeline agent           │
                    ├── Strategy agent           │
                    ├── Writer agent             │
                    └── Reviewer agent ↔ Writer ─┘
```

Specialists return Pydantic structured outputs. Their LangGraph nodes explicitly
write those results into `ComplaintState`; agents never mutate arbitrary state.

## Model

The default model is the stable Gemini model:

```env
GEMINI_MODEL=gemini-3.1-flash-lite
```

The deprecated preview model is intentionally not used.

## Backend setup

```bash
cd /Users/shivamtiwari/Projects/complaint
cp .env.example .env
```

Add your Google AI Studio API key to `.env`, then:

```bash
uv sync --extra dev
uv run uvicorn complaint_agent.main:app --reload
```

Backend: `http://localhost:8000`

API documentation: `http://localhost:8000/docs`

## Frontend setup

```bash
cd frontend
npm install
npm run dev
```

Frontend: `http://localhost:5173`

## Tests

```bash
uv run pytest
```

The unit tests do not call Gemini or the public web. End-to-end usage requires
`GOOGLE_API_KEY` and internet access.

## Important state flow

```text
Node reads selected ComplaintState fields
→ specialist returns a Pydantic model
→ node calls model_dump()
→ node returns Command(update={...})
→ LangGraph merges the result into ComplaintState
```

`MemorySaver()` retains each active case by `thread_id` while the backend
process is running. It is intentionally not persistent storage.
