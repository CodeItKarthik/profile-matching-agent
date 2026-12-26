# Agentic Profile Matching System

A local recruiter assistant that matches a job description against a folder of resumes, then stays in the conversation so you can ask why someone ranked where they did, compare candidates, generate interview questions, or tighten the requirements and re-screen.

Everything runs on your machine: **Ollama** for the language model and embeddings, **Chroma** for resume search, and **LangGraph** for the screening workflow. A Streamlit chat UI and a terminal runner share the same graph.

## What it does

1. You paste a job description, point at a file (for example `./data/job_description.txt`), or describe the role in plain language.
2. The agent extracts structured requirements: role title, must-have skills, nice-to-have skills, minimum years, and domain constraints.
3. It runs a three-round funnel over the indexed resume pool (up to 100 retrieved candidates, narrowed to a top 10).
4. It writes a markdown report with a **HIRE**, **BORDERLINE**, or **NO-HIRE** verdict, strengths, gaps, and improvement suggestions for borderline candidates.
5. The graph pauses for follow-up. Questions are answered from the shortlist and conversation history. Requirement changes re-run the funnel and show rank/score deltas against the previous shortlist.

The sample pool in `data/resumes/` is a set of synthetic frontend resumes. The bundled job description looks for a Senior Frontend Engineer with React, TypeScript, and 3+ years, plus nice-to-haves of Next.js, GraphQL, and AWS.

## Architecture

```mermaid
stateDiagram-v2
    [*] --> parse_jd : Start (JD File / Text / Query)
    parse_jd --> extract_requirements : Raw JD Text
    extract_requirements --> round1_initial_screen : JobRequirements (Must/Nice-to-Have)
    round1_initial_screen --> round2_deep_analysis : Top 10 Candidates (Chroma RAG + Triage)
    round2_deep_analysis --> round3_final_decision : Deep Audit (Strengths & Gaps)
    round3_final_decision --> generate_report : HIRE / BORDERLINE / NO-HIRE + Tips
    generate_report --> human_feedback : Multi-Round Report (interrupt)

    state human_feedback {
        [*] --> classify_intent
        classify_intent --> refine_route : Criteria Changed
        classify_intent --> qa_route : Question / Compare / Interview Qs
        classify_intent --> exit_route : "exit" / "quit"
    }

    refine_route --> refine_requirements
    refine_requirements --> round1_initial_screen : Updated Requirements (Re-Screen & Delta)

    qa_route --> conversational_qa
    conversational_qa --> human_feedback : Tool Output / Exact History / Q&A

    exit_route --> [*] : Session Complete
```

`human_feedback` uses LangGraph `interrupt()`. The CLI and Streamlit app resume it with `Command(resume=...)`. Each session has its own `thread_id` and an in-memory checkpointer (`MemorySaver`), so two chats do not share history.

### Round 1 — retrieval and triage

`query_candidates_fast` embeds the requirement string with `nomic-embed-text` and searches the `resumes_collection` Chroma store. Chunks are grouped by candidate (up to three snippets each). The chat model then scores batches of 15 snippets from 0–100 (`Round1Score`). The top 10 by that score have their full resume text loaded. Full files are read only for those ten.

### Round 2 — deep analysis

Each of the top 10 is scored again against the full resume (truncated to 3,500 characters). The structured result (`DeepCandidateAnalysis`) records matched and missing must-haves, matched nice-to-haves, estimated years, evidence-backed strengths, critical gaps, and a written justification. Candidates are re-ranked by this deep score.

### Round 3 — hiring verdict

A final structured call (`FinalDecision`) assigns:

| Verdict | Typical band | Meaning |
| --- | --- | --- |
| `HIRE` | score ≥ 80 | Strong match on must-haves and experience |
| `BORDERLINE` | 60–79 | Core fit with one or two fixable gaps; the model is asked for 2–4 concrete improvement suggestions |
| `NO-HIRE` | below 60, or a critical blocker | Missing core requirements |

The report uses the deep score as the displayed score and keeps the round-1 score beside it. On a refinement pass, each candidate also shows the previous rank and score, or is marked as new to the top 10. A short “What Changed & Why” section is generated from the old and new shortlists.

### Follow-up routing

After the report, the next message is classified:

- Exact exit words (`exit`, `quit`, `done`, `q`) end the session.
- Messages that start like a question (`why`, `how`, `compare`, `generate interview`, and similar) go straight to Q&A.
- Everything else is classified by the model as `chat_qa`, `refine_requirements`, or `exit`.

Refinement updates the `JobRequirements` object in place (unchanged fields stay) and sets `is_refinement`, then jumps back to round 1.

Q&A builds a transcript of earlier turns and a compact shortlist. Phrases such as “what was my previous question?” are answered from stored user messages without another model call. Tool use is turned on only when the message mentions compare, interview, search, file, save, write, read, list, or extract. The model may call tools up to three rounds.

## Project layout

| Path | Role |
| --- | --- |
| `matching_agent.py` | Schemas, graph nodes, tools that call the model, CLI entry point |
| `rag_pipeline.py` | Resume chunking, Chroma indexing, fast retrieval, `search_resumes_rag` tool |
| `fs_tools.py` | Sandboxed read, list, write, and keyword search over project files; PDF text extraction |
| `app.py` | Streamlit chat UI, resume upload, live requirements and shortlist sidebar |
| `data/job_description.txt` | Sample job description |
| `data/resumes/` | Sample `.txt` resumes (also accepts `.md` and `.pdf`) |
| `chroma_db/` | Persisted Chroma collection (created on index) |
| `tests/test_conversation_flows.py` | End-to-end flows against a running Ollama server |
| `test_flows_transcript.md` | Saved transcript from running the test file as a script |

## Requirements

- Python 3.11 or newer (developed against 3.14)
- [Ollama](https://ollama.com) running locally
- Two models pulled before the first run:

```bash
ollama pull qwen3:8b
ollama pull nomic-embed-text
```

`qwen3:8b` is the chat model (`OLLAMA_MODEL` in `matching_agent.py`). `nomic-embed-text` is the embedding model (`EMBED_MODEL` in `rag_pipeline.py`). Chat calls set `reasoning=False` so structured output stays on the answer text.

Python packages used by this project (versions from the local environment):

```text
langchain==1.7.1
langchain-core==1.9.6
langchain-ollama==1.2.0
langchain-chroma==1.2.0
langchain-text-splitters==1.2.0
langgraph==1.3.6
chromadb==1.5.9
ollama==0.6.5
pydantic==2.14.4
pypdf==7.4.2
streamlit==1.69.0
```

There is no committed `requirements.txt`. Install into a virtual environment with:

```bash
python -m venv .venv
source .venv/bin/activate
pip install \
  "langchain==1.7.1" \
  "langchain-ollama==1.2.0" \
  "langchain-chroma==1.2.0" \
  "langchain-text-splitters==1.2.0" \
  "langgraph==1.3.6" \
  "chromadb==1.5.9" \
  "pypdf==7.4.2" \
  "streamlit==1.69.0"
```

## Run the Streamlit app

From the project root, with Ollama already serving:

```bash
source .venv/bin/activate
streamlit run app.py
```

On startup the app indexes `./data/resumes` into `./chroma_db`. The sidebar shows the indexed count, the active requirements, and the current shortlist (green HIRE, yellow BORDERLINE, red NO-HIRE). You can upload more `.txt`, `.md`, or `.pdf` resumes, re-index the folder, or reset the conversation (that mints a new thread id and clears chat history; it does not delete Chroma).

The first chat message starts the three-round pipeline. Later messages resume the graph. After a report exists, three shortcuts appear: compare the top 3, ask why #1 beat #2, and generate interview questions for #1.

A full screen of the top 10 is many local model calls (round-1 batches, then one deep analysis and one verdict per finalist, plus the report). Expect this to take several minutes on an 8B model.

## Run the CLI

```bash
source .venv/bin/activate
python matching_agent.py
```

The script indexes resumes, then asks for a job-description path or pasted text. An empty line defaults to `./data/job_description.txt`. Progress lines print as each round finishes, then the markdown report. The prompt stays open for questions, requirement changes, or `exit`.

You can also import the graph:

```python
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from matching_agent import build_matching_graph
from rag_pipeline import index_resumes

index_resumes("./data/resumes")
graph = build_matching_graph()
config = {"configurable": {"thread_id": "recruiter-session-1"}}

for event in graph.stream(
    {
        "raw_jd": "./data/job_description.txt",
        "messages": [HumanMessage(content="./data/job_description.txt")],
    },
    config=config,
    stream_mode="updates",
):
    ...

# later turns
graph.stream(Command(resume="Why is the top candidate ranked first?"), config=config)
```

## Resume and job-description files

Supported types are `.txt`, `.md`, and `.pdf`. A path ending in one of those suffixes is read from disk; any other first message is treated as the job description text itself.

Indexing (`index_resumes`):

- Walks the folder (non-recursive) and skips empty files and read errors.
- Candidate id is the filename stem, lowercased, with spaces turned into underscores (`aarav_sharma.txt` → `aarav_sharma`).
- Display name is the first non-empty line when that line has 2–4 words; otherwise the filename is title-cased.
- Text is split into chunks of 800 characters with 120 characters of overlap.
- Re-indexing deletes every id already in the collection, then adds the new chunks, so stale duplicates are not left behind.

Put new resumes in `data/resumes/` and re-index (the CLI does this on startup; the UI has an upload control and a re-index button).

File tools refuse paths that resolve outside the project directory.

## Tools available during Q&A

| Tool | Module | When it is used |
| --- | --- | --- |
| `search_resumes_rag` | `rag_pipeline.py` | Semantic search over indexed resumes; returns id, name, source file, and a short snippet |
| `extract_requirements` | `matching_agent.py` | Parse free text into `JobRequirements` |
| `compare_candidates` | `matching_agent.py` | Head-to-head markdown comparison from stored resume text |
| `generate_interview_questions` | `matching_agent.py` | Five questions: two verifying claims, two probing gaps, one scenario, plus what a strong answer looks like |
| `read_file` | `fs_tools.py` | Full text of a `.txt`, `.md`, or `.pdf` inside the project |
| `list_files` | `fs_tools.py` | List files in a directory (default `./data/resumes`) |
| `write_file` | `fs_tools.py` | Save a report or note under the project tree |
| `search_in_file` | `fs_tools.py` | Case-insensitive keyword lines in one file |

`compare_candidates` and `generate_interview_questions` look the candidate up with `query_candidates_fast` and prefer an exact `candidate_id` match.

## Graph state

`MatchingAgentState` carries:

- `messages` — full LangGraph message list (human, assistant, tool)
- `raw_jd` / `parsed_jd_text` — original input and extracted document text
- `requirements` — `JobRequirements` as a dict
- `round1_pool` — top 10 after triage, including full resume text
- `top10_deep_analysis` — round-2 records with rank
- `shortlist` — round-3 records (deep analysis merged with the verdict). `score` is an alias of `deep_score` for Q&A and delta checks
- `previous_shortlist` — shortlist from before the latest refinement
- `report` — markdown report
- `is_refinement` — set while a refinement report is being built, then cleared

## Tests

The tests call Ollama and Chroma. Start Ollama, pull both models, and index resumes once (running the CLI or the Streamlit app does that) before you run them.

```bash
source .venv/bin/activate
python -m pytest tests/test_conversation_flows.py -q
```

The six flows cover:

1. A non-empty shortlist of at most 10, with a verdict, strengths, and gaps, plus improvement suggestions on every `BORDERLINE` candidate.
2. A ranking question, then exact recall of that question.
3. A requirement change (6+ years, GraphQL and AWS as must-haves) that re-runs the funnel and updates `min_years_experience`.
4. A side-by-side comparison of the top two.
5. Interview questions for the top candidate, then recall of that request.
6. Two thread ids that do not leak each other’s questions, and `exit` leaving the graph with no pending node.

Running the file directly writes a readable transcript:

```bash
python tests/test_conversation_flows.py
```

That overwrites `test_flows_transcript.md` and reuses one thread across the scripted flows, so later sections continue the same session. The pytest functions each use a fresh thread.

## Configuration knobs

| Constant | File | Default | Effect |
| --- | --- | --- | --- |
| `OLLAMA_MODEL` | `matching_agent.py` | `qwen3:8b` | Chat and structured-output model |
| `EMBED_MODEL` | `rag_pipeline.py` | `nomic-embed-text` | Resume embeddings |
| `CHROMA_DIR` | `rag_pipeline.py` | `./chroma_db` | Persisted vector store |
| `RESUMES_DIR` | `rag_pipeline.py` | `./data/resumes` | Folder that gets indexed |
| Round-1 `top_k` | `round1_initial_screen_node` | `100` | Maximum candidates retrieved before triage |
| Round-1 batch size | same node | `15` | Candidates per triage model call |
| Deep-analysis resume cap | `round2_deep_analysis_node` | `3500` chars | Resume text sent into round 2 |

Checkpointing is in-process memory. Restarting the CLI or the Streamlit server drops conversation state. The Chroma index on disk remains.

## Limitations

- Screening quality tracks the local 8B model. Scores and verdicts are model judgments, not a calibrated ranking metric.
- Round 2 only sees the first 3,500 characters of each resume. Comparison and interview tools similarly truncate the resume they send to the model.
- Retrieval is flat similarity over chunks, then a top-10 cutoff. A strong resume that never surfaces in the vector search is never scored.
- `index_resumes` only reads files directly inside the resumes folder.
- The checkpointer is not durable, and there is no authentication on the Streamlit app. `write_file` can create files anywhere inside the project directory when the model decides a Q&A turn needs that tool.
