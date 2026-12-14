import { useBookmarks, type Bookmarks } from "./bookmarks/useBookmarks";
import { bookmarkKey, canonicalArxivId } from "./bookmarks/paperId";
import { FormEvent, ReactNode, useEffect, useRef, useState } from "react";
import kpmgBlueLogo from "./assets/kpmg-logo-blue.svg";
import kpmgWhiteLogo from "./assets/kpmg-logo-white.svg";
import Markdown from "react-markdown";
import { runResearch, type ResearchProvider, type ResearchResponse } from "./api/research";
import { signOut } from "firebase/auth";
import { demoMode, fbAuth } from "./firebase";

type View = "home" | "results" | "latest" | "trends" | "focus" | "paper" | "about" | "saved";
type Vote = "up" | "down" | null;

const Icon = ({ name, size = 18 }: { name: string; size?: number }) => {
  const paths: Record<string, ReactNode> = {
    search: (
      <>
        <circle cx="11" cy="11" r="7" />
        <path d="m20 20-4-4" />
      </>
    ),
    spark: (
      <>
        <path d="m12 3 1.3 4.3L18 9l-4.7 1.7L12 15l-1.3-4.3L6 9l4.7-1.7L12 3Z" />
        <path d="m19 16 .7 2.3L22 19l-2.3.7L19 22l-.7-2.3L16 19l2.3-.7L19 16Z" />
      </>
    ),
    clock: (
      <>
        <circle cx="12" cy="12" r="9" />
        <path d="M12 7v5l3 2" />
      </>
    ),
    trend: (
      <>
        <path d="M3 17 9 11l4 4 8-9" />
        <path d="M15 6h6v6" />
      </>
    ),
    target: (
      <>
        <circle cx="12" cy="12" r="9" />
        <circle cx="12" cy="12" r="4" />
        <path d="m15 9 6-6" />
      </>
    ),
    bookmark: <path d="M6 4.5A1.5 1.5 0 0 1 7.5 3h9A1.5 1.5 0 0 1 18 4.5V21l-6-4-6 4V4.5Z" />,
    info: (
      <>
        <circle cx="12" cy="12" r="9" />
        <path d="M12 11v6M12 7h.01" />
      </>
    ),
    plus: <path d="M12 5v14M5 12h14" />,
    sun: (
      <>
        <circle cx="12" cy="12" r="4" />
        <path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
      </>
    ),
    moon: <path d="M20 15.5A8.5 8.5 0 0 1 8.5 4 8.5 8.5 0 1 0 20 15.5Z" />,
    arrow: (
      <>
        <path d="M5 12h14" />
        <path d="m15 8 4 4-4 4" />
      </>
    ),
    back: (
      <>
        <path d="M19 12H5" />
        <path d="m9 8-4 4 4 4" />
      </>
    ),
    chevron: <path d="m9 18 6-6-6-6" />,
    down: <path d="m6 9 6 6 6-6" />,
    file: (
      <>
        <path d="M7 3h7l4 4v14H7V3Z" />
        <path d="M14 3v5h5M10 12h5M10 16h5" />
      </>
    ),
    layers: (
      <>
        <path d="m12 3 9 5-9 5-9-5 9-5Z" />
        <path d="m3 12 9 5 9-5M3 16l9 5 9-5" />
      </>
    ),
    thumbsUp: (
      <path d="M7 10v10H3V10h4Zm0 9h9.3a2 2 0 0 0 2-1.6l1.2-6A2 2 0 0 0 17.5 9H14l.7-3.2A2.3 2.3 0 0 0 12.5 3L7 10" />
    ),
    thumbsDown: (
      <path d="M7 14V4H3v10h4Zm0-9h9.3a2 2 0 0 1 2 1.6l1.2 6a2 2 0 0 1-2 2.4H14l.7 3.2a2.3 2.3 0 0 1-2.2 2.8L7 14" />
    ),
    external: (
      <>
        <path d="M14 4h6v6M20 4l-9 9" />
        <path d="M18 13v6a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h6" />
      </>
    ),
    copy: (
      <>
        <rect x="8" y="8" width="11" height="12" rx="2" />
        <path d="M16 8V5a1 1 0 0 0-1-1H5a1 1 0 0 0-1 1v11a1 1 0 0 0 1 1h3" />
      </>
    ),
    mail: (
      <>
        <rect x="3" y="5" width="18" height="14" rx="2" />
        <path d="m3 7 9 6 9-6" />
      </>
    ),
    note: (
      <>
        <path d="M5 3h14v18H5zM8 8h8M8 12h8M8 16h5" />
      </>
    ),
    share: (
      <>
        <circle cx="18" cy="5" r="2" />
        <circle cx="6" cy="12" r="2" />
        <circle cx="18" cy="19" r="2" />
        <path d="m8 11 8-5M8 13l8 5" />
      </>
    ),
    highlight: (
      <>
        <path d="m8 16-3 3 4-1 10-10-3-3L6 15l2 1Z" />
        <path d="m14 7 3 3" />
      </>
    ),
    grid: (
      <>
        <rect x="4" y="4" width="6" height="6" />
        <rect x="14" y="4" width="6" height="6" />
        <rect x="4" y="14" width="6" height="6" />
        <rect x="14" y="14" width="6" height="6" />
      </>
    ),
    menu: (
      <>
        <path d="M4 7h16M4 12h16M4 17h16" />
      </>
    ),
    close: (
      <>
        <path d="m6 6 12 12M18 6 6 18" />
      </>
    ),
    check: <path d="m5 12 4 4L19 6" />,
  };
  return (
    <svg
      className="icon"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {paths[name]}
    </svg>
  );
};

const papers = [
  {
    title: "Retrieval-Augmented Generation for Knowledge-Intensive Enterprise Tasks",
    authors: "M. Chen, R. Alvarez, S. Patel",
    date: "2025",
    source: "arXiv",
    category: "Enterprise RAG",
    relevance: 92,
    abstract:
      "A comparative evaluation of retrieval architectures for high-stakes enterprise knowledge work, with emphasis on attribution quality, latency, and operational cost.",
    quote:
      "Grounded retrieval reduced unsupported claims most consistently when evidence quality was evaluated before generation.",
  },
  {
    title: "Measuring the Value of AI Agents in Complex Business Workflows",
    authors: "L. Hoffman, A. Okafor, J. Reid",
    date: "2025",
    source: "Journal of Applied AI Systems",
    category: "AI Agents",
    relevance: 86,
    abstract:
      "A field-oriented framework for measuring agent performance across workflow completion, human intervention, error recovery, and business value.",
    quote:
      "Task completion alone overstated value; the strongest deployments combined bounded autonomy with explicit escalation paths.",
  },
  {
    title: "Operational Governance for Foundation Models: Evidence and Evaluation",
    authors: "E. Williams, N. Singh, T. Becker",
    date: "2024",
    source: "arXiv",
    category: "Responsible AI",
    relevance: 78,
    abstract:
      "An evidence-led review of model evaluation practices, governance controls, and post-deployment monitoring for foundation models.",
    quote:
      "Continuous evaluation linked to business context was more effective than static pre-release benchmarks alone.",
  },
];

type Paper = Omit<(typeof papers)[number], "relevance"> & {
  relevance?: number;
  rank?: number;
  // Matches the label the LLM saw in its context: P1, P2, ... for papers, C1, C2, ... for passages.
  label?: string;
  arxivId?: string;
};

function formatAuthors(authors?: string[]): string {
  if (!authors?.length) return "Authors unavailable";
  return authors.length > 3 ? `${authors.slice(0, 3).join(", ")} et al.` : authors.join(", ");
}

// publish_date is a calendar date ("2026-08-20"); UTC keeps it from shifting a day in US time zones.
function formatDate(isoDate?: string | null): string {
  if (!isoDate) return "—";
  return new Date(isoDate).toLocaleDateString("en-US", {
    year: "numeric",
    month: "short",
    day: "numeric",
    timeZone: "UTC",
  });
}

// Papers are ranked by cosine similarity of their title + abstract to the question.
function papersFromResearch(data: ResearchResponse | null): Paper[] {
  if (!data) return papers;
  return (data.papers ?? []).map((paper) => ({
    title: paper.title || "Research source",
    authors: formatAuthors(paper.authors),
    date: formatDate(paper.publish_date),
    source: paper.arxiv_id,
    category: paper.categories?.[0] || "Research paper",
    rank: paper.rank,
    label: `P${paper.rank}`,
    arxivId: paper.arxiv_id,
    abstract: paper.abstract || "",
    quote: "",
  }));
}

// Passages are ranked separately, by dense + keyword search fused with RRF, and a paper can have several.
function passagesFromResearch(data: ResearchResponse | null): Paper[] {
  return (data?.retrieved_chunks ?? []).map((chunk, index) => {
    const rank = chunk.rank ?? index + 1;
    return {
      title: chunk.title || "Research source",
      authors: formatAuthors(chunk.authors),
      date: formatDate(chunk.publish_date),
      source: chunk.paper_id || "Research source",
      category: chunk.section_title || "Passage",
      rank,
      label: `C${rank}`,
      arxivId: chunk.paper_id,
      abstract: chunk.chunk_text || "",
      quote: "",
    };
  });
}

const nav = [
  { view: "home" as View, label: "Research", icon: "search" },
  { view: "about" as View, label: "About", icon: "info" },
];

function Brand({ compact = false }: { compact?: boolean }) {
  return (
    <div className={`brand ${compact ? "brand-compact" : ""}`}>
      <div className="brand-mark">
        <img className="logo-light" src={kpmgBlueLogo} alt="KPMG" />
        <img className="logo-dark" src={kpmgWhiteLogo} alt="KPMG" />
      </div>
      {!compact && (
        <div className="brand-product">
          <strong>Research</strong>
          <small>Intelligence</small>
        </div>
      )}
    </div>
  );
}

function Sidebar({
  view,
  setView,
  open,
  close,
  collapsed,
  toggleCollapsed,
  bookmarkCount,
}: {
  view: View;
  setView: (v: View) => void;
  open: boolean;
  close: () => void;
  collapsed: boolean;
  toggleCollapsed: () => void;
  bookmarkCount?: number;
}) {
  const go = (v: View) => {
    setView(v);
    close();
  };
  return (
    <aside className={`sidebar ${open ? "sidebar-open" : ""} ${collapsed ? "collapsed" : ""}`}>
      <div className="sidebar-head">
        <Brand />
        <button className="icon-button mobile-close" onClick={close}>
          <Icon name="close" />
        </button>
      </div>
      <button
        className="sidebar-collapse"
        onClick={toggleCollapsed}
        aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
        title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
      >
        <Icon name="chevron" size={14} />
      </button>
      <button
        className="new-research side-new"
        onClick={() => go("home")}
        data-tooltip="New Research"
        aria-label="New Research"
      >
        <Icon name="plus" size={16} /> <span className="nav-text">New Research</span>
      </button>
      <div className="nav-label">Discover</div>
      <nav>
        {nav.map((n) => (
          <button
            key={n.view}
            className={view === n.view || (n.view === "home" && view === "results") ? "active" : ""}
            onClick={() => go(n.view)}
            data-tooltip={n.label}
            aria-label={n.label}
          >
            <Icon name={n.icon} size={17} />
            <span className="nav-text">{n.label}</span>
          </button>
        ))}
      </nav>
      {!demoMode && (
        <>
          <div className="nav-label nav-label-spaced">Your workspace</div>
          <nav>
            <button
              className={view === "saved" ? "active" : ""}
              aria-current={view === "saved" ? "page" : undefined}
              onClick={() => go("saved")}
              data-tooltip="Saved Research"
              aria-label={bookmarkCount == null ? "Saved Research" : `Saved Research, ${bookmarkCount} bookmarks`}
            >
              <Icon name="bookmark" size={17} />
              <span className="nav-text">Saved Research</span>
              {bookmarkCount != null && <span className="nav-count">{bookmarkCount}</span>}
            </button>
          </nav>
        </>
      )}
    </aside>
  );
}

function Topbar({
  dark,
  toggleDark,
  openMenu,
  provider,
  setProvider,
}: {
  dark: boolean;
  toggleDark: () => void;
  openMenu: () => void;
  provider: ResearchProvider;
  setProvider: (provider: ResearchProvider) => void;
}) {
  return (
    <header className="topbar">
      <button className="icon-button menu-button" onClick={openMenu}>
        <Icon name="menu" />
      </button>
      <div className="top-product">
        <span>Research Intelligence</span>
      </div>
      <div className="top-actions">
        <label className="model-picker">
          <span>Research model</span>
          <select
            className="model-select"
            value={provider}
            onChange={(event) => setProvider(event.target.value as ResearchProvider)}
          >
            <option value="ollama">Ollama</option>
            <option value="openai">ChatGPT</option>
            <option value="gemini" disabled>Gemini (planned, ~20 s)</option>
            <option value="claude" disabled>Claude (planned, ~15 s)</option>
          </select>
        </label>
        <button
          className="icon-button"
          onClick={toggleDark}
          title={dark ? "Use light mode" : "Use dark mode"}
        >
          <Icon name={dark ? "sun" : "moon"} />
        </button>
        {!demoMode && (
          <button className="model-select" onClick={() => fbAuth && signOut(fbAuth)}>
            Sign out
          </button>
        )}
      </div>
    </header>
  );
}

const suggestions = [
  "How are enterprises reducing AI inference costs?",
  "What evidence exists for AI agents in business workflows?",
  "Which AI governance methods are gaining adoption?",
];

function Home({ research, openPaper }: { research: (q: string) => void; openPaper: () => void }) {
  const [query, setQuery] = useState("");
  const [selectedFocus, setSelectedFocus] = useState<string[]>(["Responsible AI"]);
  const [showMoreFocus, setShowMoreFocus] = useState(false);
  const [showSuggestedQuestions, setShowSuggestedQuestions] = useState(false);
  const [suggestedQuestionsHovered, setSuggestedQuestionsHovered] = useState(false);
  const primaryFocus = [
    "Responsible AI",
    "AI Agents",
    "AI Governance",
    "Cybersecurity",
    "Financial Services AI",
  ];
  const additionalFocus = [
    "Healthcare / Life Sciences AI",
    "Model Efficiency",
    "Workforce Automation",
  ];
  const toggleFocus = (focus: string) => {
    setSelectedFocus((current) =>
      current.includes(focus) ? current.filter((item) => item !== focus) : [...current, focus],
    );
  };
  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (query.trim()) research(query);
  };
  return (
    <main className="page home-page">
      <section className="home-hero">
        <div className="eyebrow">
          <span />
          KPMG AI Research
        </div>
        <h1>What would you like to research?</h1>
        <p>Explore AI research and translate evidence into business insight.</p>
        <form className="composer" onSubmit={submit}>
          <div className="composer-input">
            <Icon name="search" size={21} />
            <textarea
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  if (query.trim()) research(query);
                }
              }}
              placeholder="Ask about AI research, trends, risks, governance, agents, infrastructure, or business implications…"
              rows={2}
            />
            <button className="send-button" disabled={!query.trim()} aria-label="Start research">
              <Icon name="arrow" size={19} />
            </button>
          </div>
          <div className="composer-focus">
            <span
              className="focus-label"
              style={{ fontSize: 10, fontWeight: 600, color: "var(--text)" }}
            >
              Research focus:
            </span>
            <div className="focus-chips">
              {primaryFocus.map((focus) => (
                <button
                  type="button"
                  className={selectedFocus.includes(focus) ? "selected" : ""}
                  aria-pressed={selectedFocus.includes(focus)}
                  onClick={() => toggleFocus(focus)}
                  style={{ fontSize: 9, padding: "5px 10px" }}
                  key={focus}
                >
                  {focus}
                </button>
              ))}
              <button
                type="button"
                className={`more-focus ${showMoreFocus ? "open" : ""}`}
                aria-expanded={showMoreFocus}
                onClick={() => setShowMoreFocus(!showMoreFocus)}
                style={{ fontSize: 9, padding: "5px 10px" }}
              >
                More <Icon name="down" size={12} />
              </button>
              {showMoreFocus &&
                additionalFocus.map((focus) => (
                  <button
                    type="button"
                    className={selectedFocus.includes(focus) ? "selected" : ""}
                    aria-pressed={selectedFocus.includes(focus)}
                    onClick={() => toggleFocus(focus)}
                    style={{ fontSize: 9, padding: "5px 10px" }}
                    key={focus}
                  >
                    {focus}
                  </button>
                ))}
            </div>
          </div>
          <div className="composer-meta">
            <button
              type="button"
              aria-expanded={showSuggestedQuestions}
              onClick={() => setShowSuggestedQuestions((current) => !current)}
              onMouseEnter={() => setSuggestedQuestionsHovered(true)}
              onMouseLeave={() => setSuggestedQuestionsHovered(false)}
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: 4,
                marginLeft: "auto",
                padding: 0,
                color: suggestedQuestionsHovered ? "var(--blue-dark)" : "var(--blue)",
                background: "none",
                border: 0,
                fontSize: 10,
                fontWeight: 600,
                transition: "color 150ms ease",
              }}
            >
              Suggested questions
              <span
                style={{
                  display: "inline-flex",
                  transform: showSuggestedQuestions ? "rotate(180deg)" : "none",
                  transition: "transform 160ms ease",
                }}
              >
                <Icon name="down" size={12} />
              </span>
            </button>
          </div>
          <div
            style={{
              maxHeight: showSuggestedQuestions ? 190 : 0,
              opacity: showSuggestedQuestions ? 1 : 0,
              overflow: "hidden",
              transition: "max-height 180ms ease, opacity 140ms ease",
            }}
          >
            <div className="suggestions">
              {suggestions.map((s, i) => (
                <button key={s} type="button" onClick={() => research(s)}>
                  <span className="suggest-icon">
                    <Icon name={["trend", "layers", "target"][i]} size={17} />
                  </span>
                  <span>{s}</span>
                  <Icon name="arrow" size={17} />
                </button>
              ))}
            </div>
          </div>
        </form>
      </section>
      <div className="home-content">
        <SectionTitle
          title="Trending research"
          subtitle="Research gaining attention across current AI themes."
        />
        <div className="recommended-papers">
          {papers.map((paper) => (
            <RecommendedPaper paper={paper} openPaper={openPaper} key={paper.title} />
          ))}
        </div>
      </div>
    </main>
  );
}

function SectionTitle({
  title,
  subtitle,
  action,
}: {
  title: string;
  subtitle?: string;
  action?: string;
}) {
  return (
    <div className="section-title">
      <div>
        <h2>{title}</h2>
        {subtitle && <p>{subtitle}</p>}
      </div>
      {action && (
        <button>
          {action}
          <Icon name="arrow" size={15} />
        </button>
      )}
    </div>
  );
}

function DemoNotice() {
  return (
    <div className="demo-notice-row">
      <p>Demo research data shown for prototype purposes.</p>
    </div>
  );
}

function PaperThumbnail({ index = 0 }: { index?: number }) {
  return (
    <div className={`paper-thumbnail paper-thumbnail-${index % 3}`} aria-hidden="true">
      <span className="thumbnail-masthead" />
      <strong />
      <strong />
      <i />
      <i />
      <i />
      <div>
        <span />
        <span />
        <span />
      </div>
      <small>{index + 1}</small>
    </div>
  );
}

function RecommendedPaper({
  paper,
  openPaper,
}: {
  paper: (typeof papers)[0];
  openPaper: () => void;
}) {
  const index = papers.indexOf(paper);
  return (
    <article className="recommended-paper">
      <PaperThumbnail index={index} />
      <div>
        <span className="paper-category">{paper.category}</span>
        <h3>{paper.title}</h3>
        <p className="recommended-meta">
          {paper.authors} · {paper.date}
        </p>
        <p>{paper.abstract}</p>
        <button onClick={openPaper}>
          View paper <Icon name="arrow" size={14} />
        </button>
      </div>
    </article>
  );
}

function Progress({ query }: { query: string }) {
  const [step, setStep] = useState(0);
  useEffect(() => {
    // The steps are only a timer, not the agent's real progress; an answer takes about a minute.
    const id = setInterval(() => setStep((s) => Math.min(s + 1, 3)), 12000);
    return () => clearInterval(id);
  }, []);
  const steps = [
    "Understanding question",
    "Searching AI research",
    "Evaluating evidence",
    "Building business insight",
  ];
  return (
    <main className="page progress-page">
      <div className="progress-card">
        <div className="progress-orbit">
          <Icon name="spark" size={24} />
        </div>
        <div className="eyebrow">Research in progress</div>
        <h1>Building an evidence-led answer</h1>
        <p className="progress-query">“{query}”</p>
        <div className="progress-steps">
          {steps.map((s, i) => (
            <div
              className={`progress-step ${i < step ? "done" : i === step ? "current" : ""}`}
              key={s}
            >
              <span>{i < step ? <Icon name="check" size={14} /> : i + 1}</span>
              <div>
                <strong>{s}</strong>
                {i === step && <small>Reviewing relevant research sources…</small>}
              </div>
            </div>
          ))}
        </div>
      </div>
    </main>
  );
}

function VoteButtons() {
  const [vote, setVote] = useState<Vote>(null);
  return (
    <div className="vote-buttons">
      <button
        className={vote === "up" ? "selected" : ""}
        onClick={() => setVote(vote === "up" ? null : "up")}
      >
        <Icon name="thumbsUp" size={15} /> Useful
      </button>
      <button
        className={vote === "down" ? "selected downvote" : ""}
        onClick={() => setVote(vote === "down" ? null : "down")}
      >
        <Icon name="thumbsDown" size={15} /> Not useful
      </button>
    </div>
  );
}

function BookmarkButton({
  paper,
  bookmarks,
  removeLabel = false,
}: {
  paper: Paper;
  bookmarks: Bookmarks;
  removeLabel?: boolean;
}) {
  const arxivId = canonicalArxivId(paper.arxivId);
  const key = bookmarkKey(arxivId);
  if (demoMode || !arxivId || !key) return null;
  const saved = bookmarks.keys.has(key);
  const write = bookmarks.writes[key];
  return (
    <div className="bookmark-control">
      <button
        type="button"
        className={`icon-text-button ${saved ? "saved" : ""}`}
        aria-pressed={removeLabel ? undefined : saved}
        disabled={bookmarks.loading || Boolean(bookmarks.error) || write?.saving !== undefined}
        onClick={() => void bookmarks.change({ ...paper, arxivId }, !removeLabel && !saved)}
      >
        <Icon name="bookmark" size={15} />
        {write?.saving !== undefined
          ? (write.saving ? "Saving…" : "Removing…")
          : removeLabel ? "Remove" : saved ? "Saved" : "Save"}
      </button>
      {write?.error && <span className="bookmark-error" role="alert">{write.error}</span>}
    </div>
  );
}

function PaperCard({
  paper,
  openPaper,
  compact = false,
  bookmarks,
  bookmarkPaper = paper,
  savedPage = false,
}: {
  paper: Paper;
  openPaper: () => void;
  compact?: boolean;
  bookmarks?: Bookmarks;
  bookmarkPaper?: Paper;
  savedPage?: boolean;
}) {
  return (
    <article className={`paper-card ${compact ? "paper-compact" : ""}`}>
      <div className="paper-card-body">
        <PaperThumbnail
          index={(papers as Paper[]).indexOf(paper) < 0 ? 1 : (papers as Paper[]).indexOf(paper)}
        />
        <div className="paper-main">
          <div className="paper-top">
            <span className="category-badge">{paper.category}</span>
            {paper.rank != null && (
              <div className="relevance">
                <span>Rank</span>
                <strong>{paper.label ?? `#${paper.rank}`}</strong>
              </div>
            )}
          </div>
          <h3><button type="button" className="paper-title-button" onClick={openPaper}>{paper.title}</button></h3>
          <p className="paper-meta">
            {paper.authors} <span /> {paper.date} <span /> {paper.source}
          </p>
          <p className="abstract">{paper.abstract}</p>
          {/* Repeats the passage text shown above.
          {!compact && (
            <blockquote>
              <span>Supporting evidence</span>“{paper.quote}”
            </blockquote>
          )}
          */}
        </div>
      </div>
      <footer className="paper-footer">
        <div>{!savedPage && <VoteButtons />}</div>
        <div>
          {bookmarks && <BookmarkButton paper={bookmarkPaper} bookmarks={bookmarks} removeLabel={savedPage} />}
          <button
            className="secondary-button"
            onClick={
              !savedPage && canonicalArxivId(paper.arxivId)
                ? () => window.open(`https://arxiv.org/abs/${paper.arxivId}`, "_blank", "noopener,noreferrer")
                : openPaper
            }
          >
            {compact ? "Preview" : "View paper"}
            {!savedPage && <Icon name="external" size={14} />}
          </button>
        </div>
      </footer>
    </article>
  );
}

function emailFinding(query: string, data: ResearchResponse | null) {
  // Same papers, in the same order, as the source cards on the results page.
  const papers = papersFromResearch(data);

  const subject = `Research Finding: ${query}`;

// email body 
  const body = [
    "Hello,",
    "",
    "I wanted to share this research finding with you.",
    "",
    "Research Question:",
    query,
    "",
    "Executive Insight:",
    data?.answer ?? "No executive insight available.",
    "",
    "Relevant Research Papers:",
    ...papers.map((paper, index) =>
      paper.arxivId
        ? `${index + 1}. ${paper.title} (https://arxiv.org/abs/${paper.arxivId})`
        : `${index + 1}. ${paper.title}`
    ),
    "",
    "Best regards,",
  ].join("\n");

  const mailto = `mailto:?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent(body)}`;

  window.location.href = mailto;
}

function Results({
  query,
  data,
  error,
  back,
  openPaper,
  bookmarks,
}: {
  query: string;
  data: ResearchResponse | null;
  error?: string | null;
  back: () => void;
  openPaper: (paper: Paper) => void;
  bookmarks: Bookmarks;
}) {
  const resultPapers = papersFromResearch(data);
  const resultPassages = passagesFromResearch(data);
  const rankedById = new Map(resultPapers.map((paper) => [canonicalArxivId(paper.arxivId), paper]));
  // Markdown shortcut references link bare [P1] markers and leave inline links intact.
  const paperReferences = (data?.papers ?? [])
    .map((paper) => `[P${paper.rank}]: ${paper.url}`)
    .join("\n");
  const answerMarkdown = paperReferences
    ? `${data?.answer}\n\n${paperReferences}`
    : data?.answer;
  const answerRef = useRef<HTMLDivElement>(null);
  const [copied, setCopied] = useState(false);

  // HTML keeps the formatting and paper links when pasted into email or docs; plain text is the fallback.
  const copyAnswer = async () => {
    const answer = answerRef.current;
    if (!answer) return;
    const html = answer.innerHTML;
    const text = answer.innerText;
    try {
      await navigator.clipboard.write([
        new ClipboardItem({
          "text/html": new Blob([html], { type: "text/html" }),
          "text/plain": new Blob([text], { type: "text/plain" }),
        }),
      ]);
    } catch {
      await navigator.clipboard.writeText(text);
    }
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <main className="page results-page">
      <div className="page-header">
        <button className="back-link" onClick={back}>
          <Icon name="back" size={16} />
          Back to Research
        </button>
        <div className="question-label">Research question</div>
        <h1>{query}</h1>
        <div className="header-actions">
          <button onClick={copyAnswer} disabled={!data?.answer}>
            <Icon name={copied ? "check" : "copy"} size={15} />
            {copied ? "Copied" : "Copy"}
          </button>
          <button onClick={() => emailFinding(query, data)} disabled={!data?.answer}>
            <Icon name="mail" size={15} />
            Email finding
          </button>
          {/* Not connected to anything yet: no export.
          <button>
            <Icon name="share" size={15} />
            Export
          </button>
          */}
        </div>
      </div>
      <div className="results-layout">
        <div className="results-main">
          <section className="insight-card">
            <div className="insight-heading">
              <span>
                <Icon name="spark" size={18} />
              </span>
              <div>
                <small>Executive insight</small>
                <h2>{data?.answer ? "Executive insight" : "Research insight"}</h2>
              </div>
            </div>
            {data?.answer ? (
              <div className="insight-answer" ref={answerRef}>
                <Markdown
                  components={{
                    a: ({ href, children }) => (
                      <a href={href} target="_blank" rel="noreferrer">
                        {children}
                      </a>
                    ),
                  }}
                >
                  {answerMarkdown}
                </Markdown>
              </div>
            ) : (
              <p>{error ?? "No research answer was returned."}</p>
            )}
            <div className="takeaways">
              <h3>Key takeaways <span>· General guidance</span></h3>
              <ul>
                <li>
                  Prioritize workflows where quality, cost, and intervention rates can be measured
                  together.
                </li>
                <li>
                  Ground AI outputs in governed enterprise knowledge and evaluate the evidence
                  chain.
                </li>
                <li>
                  Use bounded autonomy and escalation paths before expanding agent responsibility.
                </li>
              </ul>
            </div>
            <div className="insight-sources">
              Based on {resultPapers.length} papers and {resultPassages.length} passages
            </div>
          </section>
          <div className="evidence-heading">
            <div>
              <h2>Papers</h2>
              <p>Ranked by how closely each paper's title and abstract match your question</p>
            </div>
          </div>
          {!demoMode && bookmarks.error && (
            <div className="bookmark-error" role="alert">
              {bookmarks.error} <button className="secondary-button" onClick={bookmarks.retry}>Try again</button>
            </div>
          )}
          <div className="papers">
            {resultPapers.map((p, index) => (
              <PaperCard key={p.label ?? index} paper={p} openPaper={() => openPaper(p)} bookmarks={bookmarks} />
            ))}
          </div>
          {resultPassages.length > 0 && (
            <>
              <div className="evidence-heading">
                <div>
                  <h2>Passages</h2>
                  <p>Excerpts ranked by meaning and keyword match to your question</p>
                </div>
              </div>
              <div className="papers">
                {resultPassages.map((passage, index) => {
                  const id = canonicalArxivId(passage.arxivId);
                  const paper = (id && rankedById.get(id)) || {
                    ...passage,
                    category: "Research paper",
                    abstract: "",
                  };
                  return (
                    <PaperCard
                      key={passage.label ?? index}
                      paper={passage}
                      bookmarkPaper={paper}
                      openPaper={() => openPaper(paper)}
                      bookmarks={bookmarks}
                    />
                  );
                })}
              </div>
            </>
          )}
          <section className="more-explore">
            <SectionTitle title="More to explore" subtitle="Continue building your understanding" />
            <div>
              {[
                "Explore the business implications",
                "Compare evidence across industries",
                "Ask a follow-up question",
              ].map((x, i) => (
                <button key={x}>
                  <span>
                    <Icon name={["target", "layers", "spark"][i]} size={18} />
                  </span>
                  {x}
                  <Icon name="arrow" size={16} />
                </button>
              ))}
            </div>
          </section>
        </div>
        <aside className="results-aside">
          <div className="aside-card">
            <h3>Research summary</h3>
            <dl>
              <div>
                <dt>Sources reviewed</dt>
                <dd>18</dd>
              </div>
              <div>
                <dt>Evidence selected</dt>
                <dd>{resultPapers.length + resultPassages.length}</dd>
              </div>
              <div>
                <dt>Year range</dt>
                <dd>2024–25</dd>
              </div>
            </dl>
          </div>
        </aside>
      </div>
    </main>
  );
}

function Latest({ openPaper }: { openPaper: () => void }) {
  const [filter, setFilter] = useState("All research");
  const filters = [
    "All research",
    "Agents",
    "Responsible AI",
    "LLMs",
    "Model Efficiency",
    "Cybersecurity",
    "Enterprise AI",
  ];
  return (
    <main className="page content-page">
      <PageIntro
        eyebrow="Research feed"
        title="Latest AI"
        text="Recent research selected for enterprise relevance."
      />
      <DemoNotice />
      <div className="filter-row">
        {filters.map((f) => (
          <button className={filter === f ? "active" : ""} onClick={() => setFilter(f)} key={f}>
            {f}
          </button>
        ))}
      </div>
      <div className="feed-layout">
        <div>
          <SectionTitle title="Recent research" subtitle="Curated papers and applied research" />
          <div className="papers">
            {papers
              .concat([
                {
                  ...papers[0],
                  title: "Efficient Language Model Serving Under Variable Enterprise Demand",
                  category: "Model Efficiency",
                  relevance: 83,
                },
              ])
              .map((p, i) => (
                <PaperCard key={i} paper={p} openPaper={openPaper} compact />
              ))}
          </div>
        </div>
        <aside className="feed-aside">
          <div className="aside-card">
            <h3>Research brief</h3>
            <strong>Enterprise agents move toward measurable outcomes</strong>
            <p>
              New evaluation approaches are connecting agent reliability with process-level business
              measures.
            </p>
            <button className="text-link">
              View topic brief <Icon name="arrow" size={14} />
            </button>
          </div>
          <div className="aside-card">
            <h3>Watching this week</h3>
            {["Agent evaluation", "Inference economics", "Model controls"].map((x, i) => (
              <div className="watch-item" key={x}>
                <span>0{i + 1}</span>
                <strong>{x}</strong>
                <Icon name="trend" size={15} />
              </div>
            ))}
          </div>
        </aside>
      </div>
    </main>
  );
}

function PageIntro({ eyebrow, title, text }: { eyebrow: string; title: string; text: string }) {
  return (
    <div className="content-header">
      <div className="eyebrow">
        <span />
        {eyebrow}
      </div>
      <h1>{title}</h1>
      <p>{text}</p>
    </div>
  );
}

const pipeline = [
  {
    title: "Validate",
    text: "A small model checks the question is about AI and clear. Rejected questions stop here.",
    tags: ["qwen2.5:1.5b", "structured output"],
  },
  {
    title: "Retrieve",
    text: "Two parallel searches: top 10 papers by title and abstract, top 20 passages by meaning and keywords.",
    tags: ["Nomic embed v1.5", "BM25", "RRF", "Qdrant"],
  },
  {
    title: "Assemble",
    text: "The best-ranked evidence is trimmed to a fixed token budget and labelled P# and C#.",
    tags: ["6,000 tokens"],
  },
  {
    title: "Generate",
    text: "A larger model answers from that evidence only, citing each paper on arXiv.",
    tags: ["qwen2.5:7b", "temperature 0"],
  },
];

const team = [
  "Neha Ashwin",
  "Amina El Guenuni",
  "Marvi Garg",
  "Jenvi Patel",
  "Shakila Jafari",
  "Dayanara Hernandez",
  "Linh Dang",
];

function About({ startResearch }: { startResearch: () => void }) {
  return (
    <main className="page content-page about-page">
      <PageIntro
        eyebrow="About"
        title="AI research, translated for business"
        text="Ask a question about AI research in plain language. The agent finds the most relevant recent arXiv papers, answers from what they say, and shows every source it used."
      />

      <SectionTitle
        title="How the agent works"
        subtitle="A LangGraph pipeline behind a FastAPI backend, with models served locally by Ollama"
      />
      <ol className="about-pipeline">
        {pipeline.map((stage, index) => (
          <li key={stage.title}>
            <span className="about-stage-number">{index + 1}</span>
            <h3>{stage.title}</h3>
            <p>{stage.text}</p>
            <div className="about-tags">
              {stage.tags.map((tag) => (
                <code key={tag}>{tag}</code>
              ))}
            </div>
          </li>
        ))}
      </ol>

      <section className="about-card about-credits">
        <h3>Who built it</h3>
        <p>
          Built by Break Through Tech AI Studio fellows (Fall 2026) for KPMG, with guidance from Abhinav
          Raghunathan (KPMG business owner), Kevin Koss (KPMG Challenge Advisor) and Jenna Hunte (AI Studio
          Coach).
        </p>
        <div className="about-team">
          {team.map((name) => (
            <span key={name}>{name}</span>
          ))}
        </div>
      </section>

      <button className="about-cta" onClick={startResearch}>
        Ask a research question
        <Icon name="arrow" size={16} />
      </button>
    </main>
  );
}

const trends = [
  {
    title: "Agentic AI",
    volume: "1,284",
    change: "+38%",
    value: 94,
    text: "Research is shifting from capability demos to reliability, orchestration, and measurable workflow outcomes.",
  },
  {
    title: "AI Governance",
    volume: "968",
    change: "+24%",
    value: 78,
    text: "Operational controls and continuous model evaluation are becoming central to scaled adoption.",
  },
  {
    title: "Model Efficiency",
    volume: "746",
    change: "+19%",
    value: 69,
    text: "Inference optimization and smaller specialist models are gaining enterprise attention.",
  },
  {
    title: "Multimodal AI",
    volume: "691",
    change: "+17%",
    value: 62,
    text: "Document, audio, and visual understanding are converging in applied business workflows.",
  },
  {
    title: "Enterprise RAG",
    volume: "633",
    change: "+12%",
    value: 56,
    text: "Evidence quality and retrieval evaluation now matter more than architecture choice alone.",
  },
];

function Trends() {
  return (
    <main className="page content-page">
      <PageIntro
        eyebrow="AI intelligence"
        title="Research trends"
        text="Track emerging themes, evidence momentum, and potential business significance."
      />
      <DemoNotice />
      <div className="trend-summary">
        <div>
          <small>Research signals monitored</small>
          <strong>4,322</strong>
          <span>Research publications</span>
        </div>
        <div>
          <small>Fastest rising topic</small>
          <strong>Agentic AI</strong>
          <span className="positive">+38% momentum</span>
        </div>
        <div>
          <small>Business relevance</small>
          <strong>High</strong>
          <span>Across 4 of 5 themes</span>
        </div>
      </div>
      <SectionTitle
        title="Trending AI topics"
        subtitle="Momentum across selected research signals"
        action="Methodology"
      />
      <div className="trends-list">
        {trends.map((t, i) => (
          <article className="trend-card" key={t.title}>
            <span className="trend-rank">0{i + 1}</span>
            <div className="trend-info">
              <div>
                <h3>{t.title}</h3>
                <span className="momentum">
                  <Icon name="trend" size={14} />
                  {t.change}
                </span>
              </div>
              <p>{t.text}</p>
              <div className="momentum-bar">
                <i style={{ width: `${t.value}%` }} />
              </div>
            </div>
            <div className="trend-volume">
              <small>Research volume</small>
              <strong>{t.volume}</strong>
              <span>papers / signals</span>
            </div>
            <button className="icon-button">
              <Icon name="chevron" />
            </button>
          </article>
        ))}
      </div>
      <div className="interpretation">
        <span>
          <Icon name="spark" />
        </span>
        <div>
          <small>Business interpretation</small>
          <h3>Reliability is becoming the defining enterprise AI research theme</h3>
          <p>
            Across agents, governance, and RAG, research attention is moving from general capability
            toward measurable reliability, controls, and sustainable operating economics.
          </p>
        </div>
        <button>
          Explore evidence <Icon name="arrow" size={15} />
        </button>
      </div>
    </main>
  );
}

const focusAreas = [
  [
    "Responsible AI",
    "Governance approaches are moving toward continuous, context-specific evaluation.",
    "24 sources",
  ],
  [
    "Financial Services AI",
    "Explainability, model risk, and bounded automation remain high-priority themes.",
    "18 sources",
  ],
  [
    "Cybersecurity",
    "AI-enabled defense is accelerating alongside research into novel model attack surfaces.",
    "21 sources",
  ],
  [
    "Healthcare / Life Sciences AI",
    "Multimodal evidence and clinical validation are shaping responsible deployment.",
    "16 sources",
  ],
  [
    "Workforce Automation",
    "Research increasingly emphasizes task redesign over simple role replacement.",
    "14 sources",
  ],
  [
    "Enterprise AI",
    "Knowledge grounding and workflow integration lead current applied research.",
    "27 sources",
  ],
];

function Focus({ research }: { research: (q: string) => void }) {
  return (
    <main className="page content-page">
      <PageIntro
        eyebrow="KPMG perspective"
        title="KPMG focus"
        text="Research intelligence aligned with priority industries, services, and emerging client questions."
      />
      <DemoNotice />
      <div className="focus-feature">
        <div>
          <span className="category-badge">THIS MONTH</span>
          <h2>From AI experimentation to controlled enterprise value</h2>
          <p>
            Research signals suggest that leading organizations are concentrating investment on
            measurable workflows, governance by design, and scalable model economics.
          </p>
          <button
            onClick={() =>
              research("How are enterprises moving from AI experimentation to controlled value?")
            }
          >
            Research this theme <Icon name="arrow" size={15} />
          </button>
        </div>
        <div className="signal-visual">
          <span className="signal-label">Research signal</span>
          <strong>82</strong>
          <small>High relevance</small>
          <div>
            <i />
            <i />
            <i />
            <i />
            <i />
          </div>
        </div>
      </div>
      <SectionTitle
        title="Priority focus areas"
        subtitle="Research themes aligned to KPMG business priorities"
      />
      <div className="focus-grid">
        {focusAreas.map((a, i) => (
          <article key={a[0]}>
            <div className={`focus-icon focus-${i}`}>
              <Icon name={["target", "trend", "layers", "spark", "grid", "file"][i]} />
            </div>
            <div>
              <h3>{a[0]}</h3>
              <p>{a[1]}</p>
              <span>{a[2]}</span>
            </div>
            <button onClick={() => research(`What does current research say about ${a[0]}?`)}>
              <Icon name="chevron" size={18} />
            </button>
          </article>
        ))}
      </div>
    </main>
  );
}

function PaperWorkspace({ back }: { back: () => void }) {
  const [selected, setSelected] = useState(true);
  const [selectedPage, setSelectedPage] = useState(1);
  const [assistantText, setAssistantText] = useState("");
  const [messages, setMessages] = useState<string[]>([]);
  const [notice, setNotice] = useState("");
  const selectedQuote =
    "Our evaluation indicates that task completion alone can overstate the operational value of AI agents. The strongest deployments combined bounded autonomy with explicit escalation paths, allowing human experts to intervene when uncertainty or business risk exceeded predefined thresholds.";
  const action = (text: string) => {
    setNotice(text);
    setTimeout(() => setNotice(""), 1800);
  };
  const ask = (q: string) => {
    setMessages((m) => [...m, q]);
    setAssistantText("");
  };
  return (
    <main className="paper-workspace">
      {notice && (
        <div className="toast">
          <Icon name="check" size={16} />
          {notice}
        </div>
      )}
      <div className="workspace-toolbar">
        <button className="back-link" onClick={back}>
          <Icon name="back" size={16} />
          Back to evidence
        </button>
        <div className="workspace-actions">
          <button onClick={() => action("Citation copied")}>
            <Icon name="copy" size={15} />
            Copy citation
          </button>
          <button onClick={() => action("Finding ready to share")}>
            <Icon name="mail" size={15} />
            Email finding
          </button>
          <button onClick={() => action("Paper attached to draft")}>
            <Icon name="file" size={15} />
            Attach paper
          </button>
        </div>
      </div>
      <div className="workspace-grid">
        <section className="document-area">
          <aside className="thumbnails">
            <small>PAGES</small>
            {[1, 2, 3, 4].map((n) => (
              <button
                className={n === selectedPage ? "active" : ""}
                onClick={() => setSelectedPage(n)}
                aria-label={`View page ${n}`}
                key={n}
              >
                <span>
                  <i />
                  <i />
                  <i />
                  <i />
                </span>
                <small>{n}</small>
              </button>
            ))}
          </aside>
          <div className="document-scroll">
            <article className="paper-document">
              <div className="doc-journal">JOURNAL OF APPLIED AI SYSTEMS · VOLUME 12, ISSUE 4</div>
              <h1>{papers[1].title}</h1>
              <div className="doc-authors">{papers[1].authors}</div>
              <div className="doc-meta">
                <span>Research article · 2025 · Volume 12, Issue 4</span>
                <span className="demo-paper">Demo paper</span>
              </div>
              <h2>Abstract</h2>
              <p>
                {papers[1].abstract} This study examines operational conditions associated with
                reliable deployment and offers a framework for evidence-led evaluation.
              </p>
              <div className="doc-keywords">
                <strong>Keywords:</strong> AI agents, enterprise workflows, evaluation, human
                oversight
              </div>
              <h2>1. Introduction</h2>
              <p>
                Autonomous language-model agents have demonstrated the ability to plan and execute
                multi-step tasks. Yet enterprise value depends on more than isolated task
                completion. It requires consistent performance within operating constraints,
                transparent escalation, and meaningful measures of business impact.
              </p>
              <div
                className={`selected-passage ${selected ? "selected" : ""}`}
                onClick={() => setSelected(!selected)}
              >
                <p>{selectedQuote}</p>
                {selected && (
                  <div className="selection-tools">
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        action("Passage highlighted");
                      }}
                    >
                      Highlight
                    </button>
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        action("Note added");
                      }}
                    >
                      Note
                    </button>
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        ask("Explain this selected passage in the context of enterprise AI.");
                      }}
                    >
                      Ask AI
                    </button>
                  </div>
                )}
              </div>
              <h2>2. Evaluation framework</h2>
              <p>
                We evaluate outcomes across four dimensions: completion quality, intervention
                frequency, recovery from error, and realized process value. These measures are
                intended to be considered together rather than as independent performance
                indicators.
              </p>
              <div className="doc-table">
                <div>
                  <strong>Evaluation dimension</strong>
                  <strong>Enterprise measure</strong>
                </div>
                <div>
                  <span>Completion quality</span>
                  <span>Outcome accepted without correction</span>
                </div>
                <div>
                  <span>Human intervention</span>
                  <span>Escalations per workflow</span>
                </div>
                <div>
                  <span>Process value</span>
                  <span>Time, quality, and risk impact</span>
                </div>
              </div>
            </article>
          </div>
        </section>
        <aside className="assistant-panel">
          <div className="assistant-head">
            <div>
              <div>
                <strong>Research Assistant</strong>
                <small>Answers grounded in this paper</small>
              </div>
            </div>
          </div>
          <div className="assistant-body">
            {selected && (
              <div className="selection-context">
                <div>Selected passage</div>
                <blockquote>“{selectedQuote}”</blockquote>
              </div>
            )}
            <div className="assistant-welcome">
              <h3>{selected ? "Ask about this passage" : "Explore this paper"}</h3>
              <p>
                {selected
                  ? "Explore the meaning, evidence, and business implications of the selected text."
                  : "Ask for an explanation, evidence summary, or enterprise interpretation."}
              </p>
            </div>
            {messages.map((m, i) => (
              <div className="research-exchange" key={i}>
                <div className="research-question">
                  <span>Question</span>
                  <p>{m}</p>
                </div>
                <div className="research-answer">
                  <span>Research Assistant</span>
                  <p>
                    This matters because bounded autonomy connects technical capability with
                    operational accountability. It lets organizations gain efficiency while
                    retaining human judgment for uncertain or high-risk decisions.
                  </p>
                  <small>Source: Evaluation framework, page 1</small>
                </div>
              </div>
            ))}
            <div className="assistant-section-label">Suggested questions</div>
            <div className="prompt-list">
              {[
                "Explain this in plain language",
                "Why does this matter for enterprise AI?",
                "Summarize the evidence",
              ].map((q) => (
                <button onClick={() => ask(q)} key={q}>
                  {q}
                  <Icon name="arrow" size={14} />
                </button>
              ))}
            </div>
          </div>
          <form
            className="assistant-composer"
            onSubmit={(e) => {
              e.preventDefault();
              if (assistantText.trim()) ask(assistantText);
            }}
          >
            <textarea
              rows={2}
              value={assistantText}
              onChange={(e) => setAssistantText(e.target.value)}
              placeholder="Ask about this paper…"
            />
            <button disabled={!assistantText.trim()}>
              <Icon name="arrow" size={17} />
            </button>
          </form>
        </aside>
      </div>
    </main>
  );
}

function SavedResearch({
  bookmarks,
  openPaper,
  explore,
}: {
  bookmarks: Bookmarks;
  openPaper: (paper: Paper) => void;
  explore: () => void;
}) {
  return (
    <main className="paper-workspace saved-research">
      <div className="evidence-heading"><h1>Saved Research</h1></div>
      {bookmarks.loading ? (
        <p role="status">Loading saved research…</p>
      ) : bookmarks.error ? (
        <div role="alert">
          <p>{bookmarks.error}</p>
          <button className="secondary-button" onClick={bookmarks.retry}>Try again</button>
        </div>
      ) : bookmarks.papers.length ? (
        <div className="papers">
          {bookmarks.papers.map((saved) => {
            const paper: Paper = { ...saved, source: saved.arxivId, quote: "" };
            return (
              <PaperCard
                key={saved.arxivId}
                paper={paper}
                openPaper={() => openPaper(paper)}
                bookmarks={bookmarks}
                savedPage
              />
            );
          })}
        </div>
      ) : (
        <div>
          <p>You haven’t saved any papers yet.</p>
          <button className="secondary-button" onClick={explore}>Explore research</button>
        </div>
      )}
    </main>
  );
}

function LivePaperWorkspace({
  paper, back, fromSaved, bookmarks,
}: {
  paper: Paper;
  back: () => void;
  fromSaved: boolean;
  bookmarks: Bookmarks;
}) {
  return (
    <main className="paper-workspace live-paper-workspace">
      <div className="workspace-toolbar">
        <button className="back-link" onClick={back}>
          <Icon name="back" size={16} />
          {fromSaved ? "Back to Saved Research" : "Back to evidence"}
        </button>
        <div className="workspace-actions">
          <BookmarkButton paper={paper} bookmarks={bookmarks} />
          <a className="secondary-button" href={`https://arxiv.org/abs/${paper.arxivId}`} target="_blank" rel="noopener noreferrer">
            View on arXiv <Icon name="external" size={14} />
          </a>
        </div>
      </div>
      {!demoMode && bookmarks.error && (
        <div className="bookmark-error" role="alert">
          {bookmarks.error} <button className="secondary-button" onClick={bookmarks.retry}>Try again</button>
        </div>
      )}
      <article className="paper-card live-paper-details">
        <span className="category-badge">{paper.category}</span>
        <h1>{paper.title}</h1>
        <p className="paper-meta">{paper.authors} <span /> {paper.date}</p>
        {paper.abstract && <><h2>Abstract</h2><p>{paper.abstract}</p></>}
      </article>
    </main>
  );
}

export default function App({ uid }: { uid: string }) {
  const bookmarks = useBookmarks(uid);
  const [activePaper, setActivePaper] = useState<Paper>();
  const [view, setView] = useState<View>("home");
  const [dark, setDark] = useState(false);
  const [menu, setMenu] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(
    () => window.localStorage.getItem("research-sidebar-collapsed") === "true",
  );
  const [query, setQuery] = useState(suggestions[1]);
  const [progress, setProgress] = useState(false);
  const [provider, setProvider] = useState<ResearchProvider>(demoMode ? "openai" : "ollama");
  const [researchData, setResearchData] = useState<ResearchResponse | null>(null);
  const [researchError, setResearchError] = useState<string | null>(null);
  const [previousView, setPreviousView] = useState<View>("results");
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
  }, [dark]);
  useEffect(() => {
    window.localStorage.setItem("research-sidebar-collapsed", String(sidebarCollapsed));
  }, [sidebarCollapsed]);
const research = async (q: string) => {
  setQuery(q);
  setProgress(true);
  setResearchData(null);
  setResearchError(null);
  setView("results");

  try {
    // Each question starts a new thread while the UI has no follow-up input.
    const data = await runResearch(q, undefined, provider);
    setResearchData(data);
    if (data.suggested_query) setView("home");
  } catch (error) {
    console.error("Research request failed:", error);
    setResearchError(error instanceof Error ? error.message : "Research request failed.");
  } finally {
    setProgress(false);
  }
};
  const openPaper = (paper?: Paper) => {
    setActivePaper(paper);
    setPreviousView(view);
    setView("paper");
  };
  return (
    <div
      className={`app-shell ${sidebarCollapsed ? "sidebar-collapsed" : ""} ${menu ? "nav-open" : ""}`}
    >
      <Sidebar
        view={view === "paper" && previousView === "saved" ? "saved" : view}
        bookmarkCount={bookmarks.loading || bookmarks.error ? undefined : bookmarks.papers.length}
        setView={(v) => {
          setProgress(false);
          setView(v);
        }}
        open={menu}
        close={() => setMenu(false)}
        collapsed={sidebarCollapsed}
        toggleCollapsed={() => setSidebarCollapsed((current) => !current)}
      />
      {menu && <div className="sidebar-overlay" onClick={() => setMenu(false)} />}
      <div className="app-main">
        {researchData?.suggested_query && !progress && (
          <div className="suggest-popup" role="dialog" aria-label="Suggested question">
            <p>Did you mean:</p>
            <p>{researchData.suggested_query}</p>
            <div className="suggest-actions">
              <button type="button" onClick={() => research(researchData.suggested_query!)}>
                Use this question
              </button>
              <button
                type="button"
                className="suggest-dismiss"
                onClick={() => setResearchData({ ...researchData, suggested_query: "" })}
              >
                Dismiss
              </button>
            </div>
          </div>
        )}
        <Topbar
          dark={dark}
          toggleDark={() => setDark(!dark)}
          openMenu={() => setMenu(true)}
          provider={provider}
          setProvider={setProvider}
        />
        {view === "home" && <Home research={research} openPaper={() => openPaper()} />}
        {view === "results" &&
          (progress ? (
            <Progress query={query} />
          ) : (
            <Results 
            query={query}
            data={researchData} 
            error={researchError}
            back={() => setView("home")} 
            openPaper={openPaper}
            bookmarks={bookmarks} />
          ))}
        {view === "latest" && <Latest openPaper={() => openPaper()} />}
        {view === "trends" && <Trends />}
        {view === "focus" && <Focus research={research} />}
        {view === "about" && <About startResearch={() => setView("home")} />}
        {view === "saved" && <SavedResearch bookmarks={bookmarks} openPaper={openPaper} explore={() => setView("home")} />}
        {view === "paper" && (activePaper && canonicalArxivId(activePaper.arxivId) ? (
          <LivePaperWorkspace paper={activePaper} back={() => setView(previousView)} fromSaved={previousView === "saved"} bookmarks={bookmarks} />
        ) : (
          <PaperWorkspace back={() => setView(previousView)} />
        ))}
      </div>
    </div>
  );
}
