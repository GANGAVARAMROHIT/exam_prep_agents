## 1. Project Overview (Interview-Safe Narrative)

In this project I built an **AI-powered study assistant for PDF slide decks**.  
The goal is: *“Upload a slide deck → get an end‑to‑end study pack: topic roadmap, enriched research notes, structured summary, flashcards, and MCQs.”*

Under the hood it’s not just a single LLM call. I use:

- **A small graph of agents** (topic extractor, internet research, summarizer, flashcard generator, MCQ generator)
- **LangGraph** to orchestrate them as nodes in a stateful workflow
- **A custom Gemini LLM wrapper** for fast inference
- **SerpAPI** as an external research “tool”
- **Streamlit** as the UI.

It’s closer to an **agentic multi-step pipeline** than a monolithic prompt.  
Also note: this project does **not** implement traditional “vector‑DB RAG”; instead it uses **tool‑augmented generation with web search**. During interviews I explicitly call this out to show I understand the difference.

---

## 2. High-Level Architecture

### Simple view (for the interviewer)

- **Frontend (`app.py`)**: Streamlit app where the user uploads a PDF and browses/downloads results.
- **Ingestion (`pdf_utils.py`)**: Extracts text per slide using PyMuPDF.
- **LLM wrapper (`gemini_llm.py`)**: Wraps Google Gemini 2.0 Flash as a LangChain `LLM`.
- **Agents**:
  - `topic_agent.py`: extract roadmap (topics + subtopics).
  - `internet_research_agent.py`: fetch web snippets via SerpAPI.
  - `slide_summarizer_agent.py`: build structured summary.
  - `flashcard_agent.py`: generate Q&A flashcards.
  - `mcq_agent.py`: generate MCQs.
- **Orchestrator (`slide_summary_graph.py`)**: LangGraph `StateGraph(dict)` that wires these agents into a linear workflow.
- **CLI runner (`run_graph.py`)**: Command‑line entry point for running the graph on `examples.pdf`.

Data flows as:

`PDF → slides → LangGraph pipeline (topics → web info → summary → flashcards → MCQs) → Streamlit UI / console`

### Why an “agentic” workflow instead of one LLM call?

- The task is **multi‑objective**:
  - topic roadmap,
  - external research,
  - summary,
  - flashcards,
  - MCQs.
- Each objective has **different prompting styles** and output formats; trying to do it in one shot:
  - makes prompts huge and brittle,
  - mixes responsibilities,
  - makes errors harder to debug.
- By treating each step as a **node/agent**:
  - I can tune prompts per task,
  - I can log/inspect intermediate states,
  - I can change/replace one agent without touching the others.

### Why LangGraph?

I could have chained functions manually, but LangGraph gives me:

- **Explicit state model**: my state is a `dict` holding `slides`, `topics`, `enriched_info`, `summary`, `flashcards`, `mcqs`.
- **Node-level composition**: each node is just a Python function that transforms the state.
- **Scalability**: It’s trivial to:
  - add parallel branches,
  - add conditional routing,
  - persist/checkpoint state,
  - add observability later using LangSmith.

In this version I use a **simple linear graph**, but I chose LangGraph because it keeps the door open to more complex agentic behaviours without rewriting the core.

---

## 3. Entry Point & Execution Flow

### 3.1 Streamlit entry point (`app.py`)

For the web app, the entry is `app.py`. Streamlit executes this top‑to‑bottom on each request:

- Imports:
  - `extract_text_from_pdf` from `pdf_utils.py`.
  - `GeminiFlashLLM` from `gemini_llm.py`.
  - All `build_*_agent` functions.
  - `build_slide_summary_graph` from `slide_summary_graph.py`.
- UI setup:
  - `st.set_page_config(...)`, page title/description.
  - Sidebar “How it works”.
- Main control flow when a user uploads a PDF:

1. **File upload**  
   `uploaded_file = st.file_uploader("Upload a PDF slide deck", type=["pdf"])`

2. **Session state reset on new file**  
   On file name change, reset:
   - `st.session_state.llm_results`,
   - `flashcard_idx`, `mcq_idx`.

3. **Pipeline execution (only once per file)**  
   If `llm_results` is `None`:
   - Save upload to a temp file.
   - `slides = extract_text_from_pdf(pdf_path)` – returns `list[str]` (one per slide).
   - Load env with `load_dotenv()`.
   - Instantiate `llm = GeminiFlashLLM()`.
   - Build agents:
     - `topic_agent = build_topic_extractor_agent(llm)`
     - `internet_agent = build_internet_research_agent(os.getenv("SERPAPI_KEY"))`
     - `summary_agent = build_slide_summarizer_agent(llm)`
     - `flashcard_agent = build_flashcard_agent(llm)`
     - `mcq_agent = build_mcq_agent(llm)`
   - Build graph:
     - `graph = build_slide_summary_graph(...)`
   - Run graph:
     - `final_state = graph.invoke({"slides": slides})`
   - Cache `final_state` into `st.session_state.llm_results`.
   - Delete temp PDF.

4. **Rendering outputs** (from `final_state`):
   - Topic roadmap:
     - `final_state["topics"]` is parsed into a tree and rendered.
   - Enriched info:
     - Show raw markdown.
   - Summary:
     - Highlight section headings via regex and render with `unsafe_allow_html=True`.
   - Flashcards:
     - Parse into list of Q/A blocks with `parse_flashcards`.
     - Provide previous/next navigation and download.
   - MCQs:
     - Parse into question/option/answer dicts.
     - Radio button for answers, custom correctness logic, navigation, download.
   - ZIP:
     - `make_zip_file(...)` builds a download of all artefacts.

Textual flow:

`User uploads PDF → app.py → temp file → extract_text_from_pdf → slides → build agents → build graph → graph.invoke({"slides"}) → final_state → Streamlit display + downloads`

### 3.2 CLI entry point (`run_graph.py`)

`run_graph.py` is the non‑UI runner. Its flow is:

1. Load environment.
2. `slides = extract_text_from_pdf("examples.pdf")`.
3. Create `GeminiFlashLLM` instance.
4. Build all agents.
5. Build LangGraph via `build_slide_summary_graph`.
6. Initialize `state = {"slides": slides}`.
7. Run `final_state = graph.invoke(state)`.
8. Print each field from `final_state`.

This is useful for:
- debugging,
- benchmarking latency,
- running without Streamlit.

---

## 4. LangGraph Deep Dive

### 4.1 State definition

In `slide_summary_graph.py`:

- The state type is declared as `dict`:  
  `builder = StateGraph(dict)`

In practice, the state evolves to hold:

- `slides: list[str]` – input slides, one string per slide.
- `topics: str` – markdown-ish roadmap (numbered topics + bullet subtopics).
- `enriched_info: str` – “Topic: X\nSummary: snippet…” blocks from web search.
- `summary: str` – multi-section textual summary.
- `flashcards: str` – multiple `Q:` / `A:` blocks separated by blank lines.
- `mcqs: str` – blocks of MCQs with options and `Answer:` lines.

I intentionally kept the state as a **plain Python dict** to:

- keep the learning curve low,
- make it easy to log / serialize,
- allow incremental evolution into a stricter TypedDict or Pydantic model later.

### 4.2 Nodes and responsibilities

Still in `slide_summary_graph.py`:

- **Node 1 – `run_topic_agent` (“extract_topics”)**
  - Input: `state["slides"]`.
  - Action: `state["topics"] = topic_agent.invoke(state["slides"])`.
  - Responsibility: compress raw slides into a high-level roadmap.

- **Node 2 – `run_internet_agent` (“research”)**
  - Input: `state["topics"]`.
  - Action: `state["enriched_info"] = internet_agent.invoke(state["topics"])`.
  - Responsibility: enrich roadmap topics with external web snippets (SerpAPI).

- **Node 3 – `run_summary_agent` (“summarize”)**
  - Inputs:
    - `roadmap = state["topics"]`,
    - `internet_info = state["enriched_info"]`,
    - `slides = state["slides"]`.
  - Action:
    - `state["summary"] = summary_agent.invoke({"slides", "roadmap", "internet"})`.
  - Responsibility: synthesize a structured summary driven by the roadmap and internet info.

- **Node 4 – `run_flashcard_agent` (“flashcards”)**
  - Input:
    - `slides = state["slides"]`,
    - `roadmap = state["topics"]`.
  - Action: `state["flashcards"] = flashcard_agent.invoke({...})`.
  - Responsibility: generate 5–10 high‑quality Q/A flashcards on key topics.

- **Node 5 – `run_mcq_agent` (“mcqs”)**
  - Input:
    - `slides = state["slides"]`,
    - `roadmap = state["topics"]`.
  - Action: `state["mcqs"] = mcq_agent.invoke({...})`.
  - Responsibility: generate 5 conceptual MCQs.

### 4.3 Edges and routing

The graph edges:

- `set_entry_point("extract_topics")`
- `add_edge("extract_topics", "research")`
- `add_edge("research", "summarize")`
- `add_edge("summarize", "flashcards")`
- `add_edge("flashcards", "mcqs")`
- `add_edge("mcqs", END)`

So execution is **strictly linear**:

`extract_topics → research → summarize → flashcards → mcqs → END`

There is no conditional routing in this version, but LangGraph would allow e.g.:

- skipping `research` if offline,
- branching different summarizers,
- adding evaluation/correction loops.

### 4.4 Execution loop and termination

When I call:

- `graph = builder.compile()`
- `graph.invoke({"slides": slides})`

LangGraph:

1. Initializes state with the input dict.
2. Executes the `extract_topics` node.
3. Applies edges to determine next node (`research`).
4. Repeats until reaching `END`.
5. Returns the final state dict.

**Termination condition** = reaching the `END` pseudo-node.  
Because I statically define edges, there is no risk of infinite loops in this design.

---

## 5. “Agentic RAG” vs What This Project Actually Does

The interviewer might ask about “Agentic RAG.” I clarify:

- **Classic RAG**:
  - Local documents → chunking → embeddings → vector store → similarity search → LLM.
  - Retrieval is usually from a **vector DB over internal docs**.
- **My project**:
  - Slides are ingested and summarized.
  - External retrieval is via **SerpAPI web search**, not a vector DB.
  - There is **no embedding model** and **no vector store** in this repo.

So what I have is closer to:

- **Tool-augmented, agentic workflow**:
  - Topic agent: purely generative on slides.
  - Internet agent: deterministic SerpAPI tool call using topic text as query.
  - Summarizer: generative, but guided by roadmap + web snippets.

Where does “reasoning” happen?

- Inside the **LLM‑powered agents**, primarily:
  - Topic extraction,
  - Summary,
  - Flashcards,
  - MCQs.
- The internet agent has almost no “LLM reasoning”; it’s a procedural tool that:
  - reads topics,
  - makes search calls,
  - returns snippets.

How does the system “decide” retrieve vs generate?

- In this version, it’s a **fixed policy** encoded in the graph:
  - Always: `generate_topics → retrieve_web_info → generate_summary → generate_study_aids`.
- A more advanced version could:
  - check whether the slides themselves are enough,
  - or skip retrieval when network fails,
  - or loop back to re‑query specific topics.

Difference from standard RAG (example explanation):

- In RAG, for “Explain transformers”:
  - The system finds top‑k chunks from a local ML textbook vector DB.
  - It then passes those chunks + question into LLM.
- In my system, for the same slides:
  - I first extract “Transformers” as a topic from the slides.
  - Then I call SerpAPI with that topic to fetch web snippets.
  - The LLM summary is conditioned on both slides and web snippets.

---

## 6. Tools and External Integrations

In LangChain/LangGraph terminology “tools” are external functions an agent can call. Here the main “tool” is the **internet research agent**, though it’s wired as a node rather than dynamic tool-calling:

- **SerpAPI / `internet_research_agent.py`**
  - Uses `serpapi.GoogleSearch`.
  - For each topic line:
    - Construct search params (`q`, `api_key`, etc.).
    - With simple retry loop on errors.
    - Extract the top organic result’s `snippet`.
  - Returns concatenated `"Topic: X\nSummary: snippet\n"` blocks.
  - Reason:
    - Offloads “factual grounding” to high‑quality search.
    - Reduces hallucination risk in summary by giving the LLM concrete snippets.

Other “tools” are infrastructure:

- **PyMuPDF (`pdf_utils.py`)**
  - `extract_text_from_pdf(pdf_path) → list[str]`.
  - It’s effectively the ingestion tool.

- **GeminiFlashLLM (`gemini_llm.py`)**
  - Wraps the Gemini HTTP API as a LangChain `LLM`.
  - Hides HTTP details behind `.invoke(prompt)`.
  - The agents themselves are built as `RunnableLambda` wrappers around this LLM.

---

## 7. Retrieval Pipeline (What Exists vs Classic RAG)

There is **no vector DB pipeline** here, but there is still a retrieval step:

- **Document loading**
  - `extract_text_from_pdf` opens PDF via `fitz.open(pdf_path)`.
  - Iterates over each page, does `page.get_text().strip()`.
  - Stores each page as a “slide string”; empty slides get a placeholder.

- **Chunking strategy**
  - I use “one slide per chunk”.
  - For LLM prompts, I limit to `slides[:15]` for performance:
    - In `topic_agent`, `slide_summarizer_agent`, `flashcard_agent`, `mcq_agent`.
  - Reasoning:
    - Slide decks are already semantically chunked.
    - 15 slides is a pragmatic trade‑off between context length and speed.

- **Embedding model & vector store**
  - Not present in this codebase.
  - If I were to add RAG, I’d likely:
    - Use an open-source embedding model (e.g., `text-embedding-3-small` or similar),
    - Store embeddings in a local vector DB (FAISS, Chroma, or a managed store),
    - Do similarity search over slides or external documents.

- **Retrieval logic & scoring**
  - Current retrieval is “keyword search via SerpAPI on each topic string”.
  - Scoring is fully delegated to Google Search ranking; I simply take first snippet.

In interviews I explicitly state: **“This project uses web search–based retrieval, not vector‑DB RAG. However, the orchestration and prompt design would adapt easily to a true RAG backend.”**

---

## 8. Prompt Engineering

All LLM prompts are **task‑specific, single-shot prompts** wrapped in `RunnableLambda` functions.

### 8.1 Topic extractor (`topic_agent.py`)

- Intent:
  - Identify **top 3 main topics**, each with 2–3 subtopics.
- Key design choices:
  - Limit to 15 slides for speed.
  - Very explicit output format (numbered list + bullets).
  - Guidance to avoid overlapping topics and prioritize coverage.
- This makes downstream parsing easier and roadmap structuring more predictable.

### 8.2 Summary (`slide_summarizer_agent.py`)

- Inputs combined into the prompt:
  - Roadmap (`topics`),
  - Internet info (`enriched_info`),
  - Original slides (first 15).
- Instructions:
  - Use roadmap as the structure backbone.
  - Enrich with internet info.
  - Organize by main topic and subtopic.
- This is effectively **manual context injection**:
  - “Here’s what we think the structure is” (roadmap),
  - “Here’s extra knowledge” (web snippets),
  - “Here’s the raw data” (slides).

### 8.3 Flashcards (`flashcard_agent.py`)

- Prompt:
  - Role: “flashcard generator AI”.
  - Use roadmap to guide which concepts to cover.
  - Format: `Q:` / `A:` lines, 5–10 cards.
- Simple parsing: split on double newlines.

### 8.4 MCQs (`mcq_agent.py`)

- Prompt:
  - Role: “expert quiz maker”.
  - Content: roadmap + slides.
  - Format:
    - `Q: ...`
    - `A)`, `B)`, `C)`, `D)`
    - `Answer: [Correct Option Letter]`
- UI then parses and also tolerates answers such as “A” vs “A) Option A”.

### 8.5 Guardrails against hallucination

- The main guardrail is **conditioning** on:
  - the original slides,
  - and the web snippets.
- I avoid open‑ended prompts like “Explain X” with no context.
- Systematically:
  - tasks that should be **factual** (summary, questions) always receive grounding context.
  - tasks that are more **pedagogical** (flashcards) still receive roadmap and slides.

Further improvements (future work):
- Add explicit instructions:
  - “If you’re not sure, say you’re not sure.”
  - “Do not invent equations or APIs that are not in the slides/web context.”
- Add downstream automatic evaluation (not present yet).

---

## 9. Error Handling & Edge Cases

### 9.1 PDF extraction failures

- `extract_text_from_pdf`:
  - If a slide has no text, I insert `[Slide N] No text found.`.
  - This avoids empty strings and keeps slide indexing stable.
- If PyMuPDF fails to open the file:
  - There’s no explicit try/except here; it would throw, and Streamlit would surface the error.
  - A production version would:
    - catch this,
    - show a user‑friendly error,
    - log the traceback.

### 9.2 Internet research failures

- In `internet_research_agent.py`:
  - Has a simple retry loop (`max_retries`, `retry_delay`).
  - On error:
    - Prints a warning (CLI).
    - Waits briefly then retries.
  - If all retries fail:
    - `snippet` remains `""` (empty),
    - The topic still ends up in `enriched_info` but with an empty summary.
- There is no explicit fallback to “LLM‑only summarization” conditional logic; summarizer will just see less/bad internet info.

### 9.3 LLM failures

- In `gemini_llm.py`:
  - If API key missing: raise `ValueError`.
  - If HTTP status not 200: raise `Exception("Gemini API failed: ...")`.
- Streamlit side:
  - Errors are not caught explicitly; Streamlit will show a red traceback.
- CLI side:
  - `run_graph.py` will exit with exception.

### 9.4 Tool failures (SerpAPI)

- If SerpAPI quota issues/network errors occur:
  - Handled only by retries; no circuit breaker.
  - No feature flag to run “offline mode” without web search.

### 9.5 Bad or unexpected LLM output

- Parsing logic in Streamlit is relatively robust:
  - `parse_flashcards`:
    - splits on double newlines; ignores empty chunks.
  - `parse_mcqs`:
    - splits by double newlines into blocks,
    - first line is `question`,
    - options = lines that aren’t `Answer`,
    - `answer` = line that starts with “answer”.
  - In UI correctness check:
    - Compares full strings ignoring case,
    - Or compares just the leading letter (`A–D`).
- If the LLM deviates heavily from the format:
  - The UI might still render something,
  - But correctness logic may fail or MCQs may be missing.

---

## 10. Design Decisions & Trade-offs

### 10.1 Multi-agent graph vs single prompt

- **Pros**:
  - Modularity: I can adjust only the MCQ agent without touching the summary.
  - Debuggability: I can inspect `topics`, `enriched_info`, etc. individually.
  - Extensibility: easy to add new nodes (e.g., “cheat sheet”, “mind map”).
- **Cons**:
  - Slight overhead of orchestrating multiple LLM calls.
  - More code, more moving pieces.

### 10.2 Using LangGraph

- Alternatives considered:
  - Manual function composition (`summary = summarize(slides, research(topics(slides)))`).
  - LangChain `SequentialChain`.
- Reasons for LangGraph:
  - Gives an explicit graph structure and state, which matches the mental model of “agents”.
  - scales better when adding:
    - branching,
    - loops,
    - conditional edges,
    - async parallel branches.

### 10.3 No vector DB / classic RAG

- Reasons:
  - Scope of this project is relatively small (one slide deck at a time).
  - Slide decks usually fit into the context window after light trimming.
  - Web search already provides external context.
- Cons:
  - Cannot do semantic search over large corpora of documents.
  - No reuse of embeddings across sessions.

### 10.4 Choosing Gemini 2.0 Flash

- Pros:
  - Fast inference → better user experience in Streamlit.
  - Good enough quality for summarization and QA.
- Cons:
  - Tied to a specific vendor.
  - Would need abstraction if I wanted to plug in OpenAI/Anthropic.

---

## 11. Why LangGraph over Simpler Alternatives

### Over simple function chains

- Function chains are fine initially, but:
  - No standardized view on “state”.
  - Harder to visualize/inspect intermediate nodes.
  - Extending to branching/loops becomes messy.

### Over “vanilla agents” with dynamic tools

- General-purpose agent frameworks:
  - Introduce tool selection logic + extra overhead.
  - Sometimes overkill when your workflow is deterministic.
- In this project:
  - The workflow is **known and linear**,
  - So an explicit static graph is simpler and easier to reason about.

### Over pure function-calling APIs

- Using e.g. OpenAI function calling directly:
  - Good for single-agent tool use.
  - But orchestration logic (multi-step, multi-output) still has to be built by hand.
- LangGraph:
  - Encapsulates the orchestration.
  - Gives me a declarative graph and a runtime to execute it.

---

## 12. Scalability & Extensions

### 12.1 Adding new agents or tools

- To add a new artefact (e.g., “summary slides” or “cheat sheets”):
  - Create `build_cheatsheet_agent(llm)` returning a `RunnableLambda`.
  - Add a node in `slide_summary_graph.py`:
    - `builder.add_node("cheatsheet", run_cheatsheet_agent)`.
  - Wire edges where it should run in the flow.
  - Render `final_state["cheatsheet"]` in `app.py`.

### 12.2 Scaling to production / many users

- Concerns:
  - **LLM cost & rate limits**: multiple calls per user upload.
  - **Cold starts** of the Streamlit process.
  - **External API limits** (SerpAPI + Gemini).
- Approaches:
  - Introduce caching:
    - Cache by file hash for repeated uploads.
    - Cache SerpAPI results by topic string (already partially done in `internet_research_agent.py` with an in‑memory dict).
  - Move orchestration to a backend service:
    - Expose `/process-pdf` API,
    - Frontend polls for result.
  - Background jobs / queues for long-running pipelines.

### 12.3 Observability and logging

- Next steps:
  - Integrate LangSmith to:
    - Trace each node’s inputs/outputs,
    - Track latencies and errors.
  - Structured logging around:
    - PDF ingestion,
    - SerpAPI errors,
    - Gemini failures.

### 12.4 Security considerations

- Secrets:
  - API keys loaded via `.env` (`GEMINI_API_KEY`, `SERPAPI_KEY`).
  - In production, move these to a secret manager (AWS Secrets Manager, GCP Secret Manager).
- Data:
  - PDFs may be private; ensure:
    - HTTPS on the frontend,
    - No persistent storage unless necessary,
    - Proper data retention policy if logs include snippets.
- External calls:
  - Be aware that sending slide content to external LLMs/web search may violate certain data policies; document this explicitly.

---

## 13. How I’d Verbally Explain This in an Interview

**30–60 second pitch**

> I built a multi‑agent study assistant for slide decks. You upload a PDF, and the system extracts the text, identifies the main topics, enriches them with web research, summarizes the content, and then generates flashcards and MCQs. Under the hood I use LangGraph to orchestrate a set of task‑specific agents — topic extraction, internet research, summarization, flashcards, and MCQs — all backed by a fast Gemini 2.0 Flash model and SerpAPI for web search. The UI is a Streamlit app that lets you explore and download the full study pack.

**Then I drill down depending on what the interviewer asks:**

- Architecture:
  - Talk through `app.py` → `pdf_utils` → `GeminiFlashLLM` → `slide_summary_graph` → agents.
- LangGraph:
  - Explain the state dict and each node.
- Retrieval:
  - Clarify it’s SerpAPI-based, not classic vector RAG, and discuss how I’d extend it.
- Design decisions:
  - Why multi-agent, why Gemini Flash, why Streamlit for rapid prototyping.

You can tailor the depth depending on whether they are more backend/ML/LLM focused, but this guide should let you handle both high-level and deep technical questions confidently.

