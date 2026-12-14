import { demoMode, fbAuth } from "../firebase";
export type RetrievedChunk = {
  score?: number;
  paper_id?: string;
  title?: string;
  section_title?: string;
  chunk_text?: string;
  chunk_index?: number;
  rank?: number;
  authors?: string[];
  publish_date?: string | null;
  categories?: string[];
};

export type RankedPaper = {
  arxiv_id: string;
  title?: string;
  abstract?: string;
  url: string;
  rank: number;
  authors?: string[];
  publish_date?: string | null;
  categories?: string[];
};

export type Citation = {
  paper_id?: string;
  supporting_quote?: string;
};

export type ResearchResponse = {
  answer?: string;
  confidence?: string;
  top_score?: number;
  papers?: RankedPaper[];
  retrieved_chunks?: RetrievedChunk[];
  citations?: Citation[];
  suggested_query?: string;
};

export type ResearchProvider = "ollama" | "gemini" | "openai";

export async function runResearch(
  query: string,
  threadId?: string,
  provider: ResearchProvider = "ollama",
): Promise<ResearchResponse> {
  const user = fbAuth?.currentUser;
  if (!demoMode && !user) throw new Error("You are signed out. Please sign in again.");
  const token = await user?.getIdToken(); // refreshes automatically when expired

  const deadline = AbortSignal.timeout(provider === "ollama" ? 300_000 : 75_000);
  const response = await fetch("/api/research", {
    method: "POST",
    signal: deadline,
    headers: {
      "Content-Type": "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify({
      query,
      thread_id: threadId,
      focus_areas: [],
      provider,
    }),
  }).catch((error) => {
    if (deadline.aborted) {
      throw new Error("The research request timed out. Try again or switch models.");
    }
    throw error;
  });

  if (!response.ok) {
    // Show the backend's message (e.g. "Is Ollama running...") instead of just a status code.
    const detail = await response.json().then((b) => b.detail).catch(() => undefined);
    throw new Error(
      typeof detail === "string" ? detail : `Research request failed with status ${response.status}`,
    );
  }

  return response.json();
}
