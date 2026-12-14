# Running the Project

By default, papers live in local Qdrant, embeddings run in Python, and generation runs in Ollama.
ChatGPT is available as a hosted alternative. Sign-in and Saved Research use Firebase or local emulators.
Run all commands from the repository root.

## Requirements

- **Python 3.10+** (developed on 3.12)
- **Node.js 20.19+ or 22.12+** (for the Vite frontend)
- **[Ollama](https://ollama.com)** for local generation, or an OpenAI API key for hosted generation
- About **8 GB of free disk** (the LLM is 4.7 GB, the embedding models about 650 MB) and **16 GB of RAM**
  recommended if running the optional 7B Ollama model.

## 1. Set up

```bash
# Python environment: must be called venv, since the Makefile runs ./venv/bin/python
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Frontend
cd frontend && npm install && cd ..

# LLM
ollama pull qwen2.5:1.5b   # default for answers and question validation
```

### Switch to ChatGPT in the web app

Fill in `OPENAI_API_KEY=` in the repository-root `.env` file or set it in the backend environment.
Restart the API and select **ChatGPT** in the **Research model** menu.
The default model is GPT-6 Luna. Set `OPENAI_MODEL` to override it.

Gemini and Claude appear as disabled menu placeholders with target response times of 20 seconds and 15 seconds, respectively.
The Gemini backend can be used directly with `provider: "gemini"` and a server-side `GEMINI_API_KEY`.

## 2. Load the papers

```bash
make ingest
```

This downloads the 100 papers listed in `data/corpus_ids.txt` from arXiv, splits them into chunks, embeds them and
stores them in `qdrant_data/`. Expect:

- **About an hour.** The first run also downloads the two embedding models (about 550 MB) to `~/.cache/fastembed`,
  or to `FASTEMBED_CACHE_PATH` if set in `.env`. On a Mac, `caffeinate -i make ingest`
  stops the laptop from sleeping partway.
- **A few papers skipped** with "No HTML version on arXiv": arXiv hasn't converted them yet. Today 96 of the 100
  get stored.

It's safe to stop and rerun: papers already stored are skipped, and a paper that failed halfway is redone.
`make ingest-force` re-ingests everything; deleting `qdrant_data/` starts from scratch.

Check what got stored:

```bash
./venv/bin/python -c "from qdrant_client import QdrantClient; c = QdrantClient(path='./qdrant_data'); print({x.name: c.count(x.name).count for x in c.get_collections().collections}); c.close()"
```

You should see about 96 points in `papers_high_level` and about 3,600 in `paper_chunks`.

## 3. Run the app

For a local recording, run `make demo` and open `http://127.0.0.1:5173/`. This launch opens the research page directly and preselects ChatGPT. Put your OpenAI API key in `.env` for live answers. Stop any existing dev servers first so the demo can use ports 5173 and 8000.

### Standard sign-in flow

Start Ollama for the default local setup, or configure ChatGPT above. Then run:

```bash
make dev
```

Open **http://localhost:5173** and ask a question. An answer takes about a minute. `make dev` starts the API on
port 8000 and the frontend on port 5173; Ctrl+C stops both.

What works: asking a question (the search box, suggested questions or the KPMG Focus buttons), the executive
insight with citation links, the Copy button, the evidence cards with each passage's paper, section, authors
and date, and View paper (opens the arXiv page in a new tab). Asking again in the same browser tab reuses the
same conversation thread on the backend (follow-ups about shown papers can skip a new search). Latest AI,
Trends, the research summary numbers and the other prototype panels are still placeholders.

To run the two servers in separate terminals instead:

```bash
./venv/bin/python -m uvicorn api.main:app --reload --port 8000   # terminal 1: API
cd frontend && npm run dev -- --port 5173                        # terminal 2: frontend
```

## 4. Use it from the command line

```bash
make agent Q="How does quantization affect the inference speed and accuracy of large language models?"
make search Q="How should operators plan memory capacity for the KV cache when serving LLMs?"
```

- `make agent` prints the answer, the papers and passages the LLM was given, and the context size. Without `Q`,
  type questions one after another; `1`–`3` picks a suggested follow-up; `/new` starts a new thread.
- `make search` shows the raw search results (top 10 papers, top 20 passages) without calling the LLM.
  `make search-explain` also shows each passage's rank in the meaning-based and keyword-based searches.
- Leave out `Q` to type one question after another; a blank line quits.

### Follow-up questions

With the same `thread_id`, the agent remembers the last 3 turns in local `chat_memory.sqlite`:

- **About papers already shown** ("What are the limitations of paper 2?", "Explain that more simply"): reuses that
  evidence — no new search.
- **Needs different papers** ("What about in healthcare?", "Are there other papers?"): searches again. Asking for
  *other* papers excludes ones already shown.

The configured provider checks unclear or off-topic questions before search ("Did you mean…?"). The default Ollama validator uses `qwen2.5:1.5b`.

```python
from src.agent import run_agent

first = run_agent("How can hallucination in LLMs be reduced?", thread_id="demo")
second = run_agent("What are the limitations of paper 2?", thread_id="demo")
```

## 5. Run the tests

```bash
make test
```

The tests run offline (arXiv, Ollama and Qdrant are faked or in memory), but a few load the real embedding
models, so run `make ingest` once first.

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| `Storage folder ./qdrant_data is already accessed by another instance of Qdrant client` | Only one process can open `qdrant_data/` at a time. Stop `make dev`, `make agent` or `make search` before running `make ingest`, and the other way round. |
| The page shows no answer and the API returns **503** | The search failed: `make ingest` hasn't been run, or another process has `qdrant_data/` open. |
| The API returns **502** | The LLM failed: Ollama isn't running, or `qwen2.5:7b` isn't pulled. |
| The first answer is slow | The first question loads the embedding models and the LLM, and downloads the Qwen tokenizer from Hugging Face. Later questions take about a minute. |
| A question pauses a few seconds before answering | Ollama unloaded the model while idle. It stays loaded for 30 minutes after each question; set `OLLAMA_KEEP_ALIVE` in `.env` (e.g. `2h`) for longer. |
| `make dev` says a port is in use | Something is already on port 8000 or 5173, often an earlier `make dev`. Stop it and retry. If `lsof -ti :8000 \| xargs kill` doesn't free it, use `kill -9`. |
| `make: ./venv/bin/python: No such file or directory` | The virtual environment isn't at `./venv`. Create it as in section 1, or run with `make PYTHON=python ...`. |

## Reference

### Make targets

| Target | What it does |
|---|---|
| `make ingest` / `make ingest-force` | Store the corpus papers that aren't stored yet / re-store all of them |
| `make dev` | API (port 8000) and frontend (port 5173) together |
| `make agent Q="..."` | Answer a question from the command line |
| `make search Q="..."` / `make search-explain Q="..."` | Show search results without the LLM |
| `make test` | All tests |
| `make ui` | Old Streamlit UI; currently broken, use `make dev` |

### Research API

`POST /api/research` with `{"query": "...", "thread_id": "..."}` returns:

- `answer`: Markdown, citing papers as `[Paper Title](https://arxiv.org/abs/<arxiv_id>)`.
- `papers`: the papers the LLM was given (`arxiv_id`, `title`, `abstract`, `url`, `rank`, `authors`,
  `publish_date`, `categories`).
- `retrieved_chunks`: the passages the LLM was given (`paper_id`, `title`, `section_title`, `chunk_text`,
  `chunk_index`, `score`, `url`, `authors`, `publish_date`, `categories`).

Questions are answered one at a time. The same `thread_id` keeps conversation history for follow-ups.
`GET /api/health` returns `{"status": "ok"}`.

### Data files

- `data/corpus_ids.txt`: the papers `make ingest` loads. Add arXiv IDs here and rerun `make ingest` to grow the
  corpus.
- `data/seen_papers.json`: every paper the scheduled scraper has found. `./venv/bin/python -m
  scripts.backfill_papers --all` ingests these instead of the corpus.
- `qdrant_data/`: the local vector database, generated by `make ingest` and ignored by Git.
- `chat_memory.sqlite`: local conversation memory per `thread_id`, generated at runtime and ignored by Git.

### Scheduled scraper

A GitHub Action (Mon/Wed/Fri) runs `python -m scripts.scrape_papers --record-only`, which only adds new arXiv IDs to
`data/seen_papers.json`; it doesn't touch any vector store. Without `--record-only`, the scraper also ingests the
new papers the same way `make ingest` does.

### Hosted Qdrant

Leave `QDRANT_URL` unset to use the local `qdrant_data/`. Set `QDRANT_URL` (and `QDRANT_API_KEY` for Qdrant
Cloud) to use a Qdrant server instead; every command picks it up.

## Saved Research and Firestore

Bookmarks use the existing Firebase web app and verified email sign-in. The frontend settings must
be available to Vite in the repository-root environment. The backend uses the matching
`FIREBASE_PROJECT_ID` and may need local Google Application Default Credentials to initialize the
Firebase Admin Auth client for live token verification. Bookmark reads and writes go directly from
the browser to Firestore and require no Admin credentials in the browser.

### Local emulator

With the Firebase CLI and Java 21 or newer available, run these in separate terminals from the repo root.

```bash
firebase emulators:start --only auth,firestore --project demo-research
VITE_USE_FIREBASE_EMULATORS=true npm --prefix frontend run dev -- --port 5173
```

The flag applies only to the dev server. It switches both SDKs to loopback emulators under a demo
project ID. Use `127.0.0.1:5173`, make two email/password accounts, and open each verification link
printed by the Auth emulator before selecting **I've verified, continue**. To use the real local
research backend with emulator sign-in, start it with the matching demo project and Auth emulator.

```bash
FIREBASE_PROJECT_ID=demo-research FIREBASE_AUTH_EMULATOR_HOST=127.0.0.1:9099 \
  ./venv/bin/python -m uvicorn api.main:app --port 8000
```

Save a paper from results, open its workspace via the result title, and check that Saved Research
and the sidebar count agree. Reload or sign out and sign back in, then confirm the paper persists.
Use a second account to confirm an independent list, then remove the paper in the first account
and reload. Emulator data lasts for the emulator session unless explicitly exported.

### Before enabling bookmarks in the shared Firebase project

A project maintainer must confirm that the default Firestore database exists in Native mode and
review the currently deployed rules. The checked-in `firestore.rules` is a standalone ruleset for
local testing. If the shared database already has rules, integrate the bookmark match into the
existing ruleset and review overlapping grants before publishing. Publishing requires Firebase
Security Rules deployment permission. Provisioning, if needed, requires Firestore database creation
permission. Once approved, verify with two real verified accounts that create, list, and delete
work for each owner and that cross-account access is rejected.
