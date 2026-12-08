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

export async function runResearch(
  query: string,
  threadId?: string
): Promise<ResearchResponse> {
  const response = await fetch("/api/research", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      query,
      thread_id: threadId,
      focus_areas: [],
    }),
  });

  if (!response.ok) {
    throw new Error(`Research request failed with status ${response.status}`);
  }

  return response.json();
}
