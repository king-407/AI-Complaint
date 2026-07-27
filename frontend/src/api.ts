// Frontend view of the final result returned by the FastAPI backend.
export type ComplaintResult = {
  case_summary?: string;
  timeline: Array<{
    date?: string;
    event: string;
    confidence: string;
  }>;
  policy_summary?: {
    summary: string;
    relevant_points: string[];
    sources: Array<{
      source_title: string;
      source_url: string;
    }>;
  };
  missing_evidence: string[];
  recommended_actions: string[];
  complaint_draft?: {
    subject: string;
    formal_body: string;
    short_message: string;
  };
  review_result?: {
    approved: boolean;
    issues: Array<{
      severity: string;
      issue: string;
    }>;
  };
};

// Shape returned after every chat turn, including intake questions.
export type ChatResponse = {
  thread_id: string;
  status: string;
  message: string;
  result?: ComplaintResult;
};

// All browser-to-backend requests are centralized in this module.
const API_BASE = "http://localhost:8000/api";

export async function uploadDocument(file: File) {
  // FormData is required because the endpoint accepts multipart file uploads.
  const form = new FormData();
  form.append("file", file);
  const response = await fetch(`${API_BASE}/documents`, {
    method: "POST",
    body: form,
  });
  if (!response.ok) throw new Error(await response.text());
  return response.json() as Promise<{ id: string; filename: string }>;
}

export async function sendMessage(
  threadId: string,
  message: string,
  documentIds: string[],
) {
  // thread_id lets MemorySaver reconnect this request to earlier turns.
  const response = await fetch(`${API_BASE}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      thread_id: threadId,
      message,
      uploaded_document_ids: documentIds,
    }),
  });
  if (!response.ok) throw new Error(await response.text());
  return response.json() as Promise<ChatResponse>;
}
