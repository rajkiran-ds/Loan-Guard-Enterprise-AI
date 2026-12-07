# 🏦 LoanGuard Enterprise AI

**An Intelligent Personal Loan Origination System using RAG, LLMs, OCR, APIs, Machine Learning, Agentic AI, and Enterprise Guardrails.**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.38-FF4B4B)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C)
![LangGraph](https://img.shields.io/badge/LangGraph-1.2.11-orange)
![Docker](https://img.shields.io/badge/Docker-Enabled-2496ED)

---

## Overview

LoanGuard Enterprise AI is not a chatbot — it's a full personal-loan underwriting pipeline. A customer talks to an AI assistant grounded in the bank's actual policy document, gets interviewed conversationally instead of filling out a form, uploads ID documents for OCR verification, has their CIBIL score pulled through an API abstraction, gets scored by a trained PyTorch ML model, and is routed through an agentic workflow that includes a deterministic, auditable business rule engine and a human-in-the-loop review step for borderline cases.

Every assistant request passes through input and output guardrails and a semantic cache, and every system event is logged to a telemetry stream that powers a live System Health page. LLM calls are traced with LangSmith.

## Business Problem

A bank wants to automate personal loan underwriting without losing transparency, explainability, or compliance. LoanGuard solves that by separating three concerns that are usually tangled together:

- **Knowledge** (what does policy say?) → RAG over `bank_policy.pdf`
- **Risk signal** (how likely is default?) → PyTorch MLP, probability only
- **Decision** (approve / reject / review?) → LangGraph agent orchestrating a deterministic rule engine

> The ML model never approves a loan. It only ever returns a number.

## Architecture

See [docs/architecture.md](docs/architecture.md) for the full diagrams and the reasoning behind the ML/policy separation.

```text
Underwriting path:
Customer → Conversational Interview → OCR Verification → Mock CIBIL API →
PyTorch Risk Model → LangGraph Agent (Rule Engine → Human-in-the-Loop) →
Loan Amount + Rate → Database → Executive PDF Report

Assistant path:
Customer → Voice/Language Layer → Input Guardrails → Semantic Cache →
RAG Assistant → Output Guardrails → Customer

Observability:
Assistant events → Telemetry (JSONL) → System Health page
LLM calls → LangSmith traces
```

## Features

| # | Feature | Module |
|---|---------|--------|
| 1 | RAG Knowledge Assistant (answers only from policy text, refuses otherwise) | `src/rag/` |
| 2 | Conversational AI customer interview | `app_pages/2_Apply_for_Loan.py` |
| 3 | OCR document verification (PAN, Aadhaar, salary slip) | `src/ocr/` |
| 4 | Mock CIBIL bureau API (swappable for a real bureau) | `src/api/` |
| 5 | PyTorch MLP default-risk model (selected via 6-model experimentation) | `src/ml/` |
| 6 | Agentic Workflow with Human-in-the-Loop (LangGraph) | `src/agent/` |
| 7 | Deterministic, explainable business rule engine | `src/decision/rule_engine.py` |
| 8 | Input and output guardrails (prompt-injection blocking, PII masking) | `src/safety/guardrails.py` |
| 9 | Semantic cache (FAISS + Hugging Face embeddings) | `src/safety/semantic_cache.py` |
| 10 | Telemetry logging (cache hits, guardrail blocks, latency) | `src/safety/telemetry.py` |
| 11 | System Health dashboard | `app_pages/6_System_Health.py` |
| 12 | LLM tracing with LangSmith | environment variables |
| 13 | Executive KPI dashboard (Plotly) | `app_pages/4_Risk_Dashboard.py` |
| 14 | Full application persistence | `src/database/` |
| 15 | Executive PDF approval report | `src/decision/report_generator.py` |
| 16 | Grouped sidebar navigation with a light theme | `app.py` |
| 17 | Containerized deployment | `Dockerfile`, `docker-compose.yml` |

## Tech Stack

- **Frontend:** Streamlit (`st.navigation`, custom light theme)
- **LLM:** Groq API (Llama 3)
- **Agentic AI:** LangGraph, LangChain
- **RAG:** FAISS, HuggingFace embeddings
- **Safety & Performance:** regex guardrails, FAISS semantic cache
- **Observability:** JSONL telemetry, LangSmith
- **ML:** PyTorch, TensorFlow, scikit-learn
- **OCR:** PaddleOCR (degrades gracefully to manual entry if unavailable)
- **Database:** SQLite via SQLAlchemy
- **Visualization:** Plotly
- **Reporting:** ReportLab
- **Deployment:** Docker , Docker Compose

## Folder Structure

```text
loan-guard-enterprise-ai/
├── app.py                      # Streamlit entry point (st.navigation grouped sidebar)
├── config.py                   # single source of truth for constants
├── requirements.txt
├── Dockerfile                  # Docker image definition 
├── docker-compose.yml          # Container orchestration + persistent volumes
├── .env.example
├── data/
│   ├── loan_dataset.csv        # Kaggle loan dataset (4,000 rows, 9 columns)
│   └── bank_policy.pdf         # RAG source document
├── app_pages/
│   ├── 1_Upload_Documents.py
│   ├── 2_Apply_for_Loan.py
│   ├── 3_AI_Assistant.py
│   ├── 4_Risk_Dashboard.py
│   ├── 5_Approval_Report.py
│   └── 6_System_Health.py
├── src/
│   ├── rag/                    # loader, FAISS vectorstore, QA chain, policy PDF builder
│   ├── ocr/                    # PaddleOCR extractor
│   ├── api/                    # mock CIBIL bureau client + optional FastAPI wrapper
│   ├── agent/                  # LangGraph state machine for underwriting orchestration
│   ├── ml/                     # dataset generator, experimentation, training, inference
│   ├── safety/                 # guardrails, semantic cache, telemetry
│   ├── voice/                  # speech-to-text and text-to-speech
│   ├── decision/               # rule engine, explainer, PDF report generator
│   ├── database/               # SQLAlchemy models + repository layer
│   └── utils/                  # logger, validators, language detection, UI theme
└── docs/architecture.md
```

## ML Pipeline & Experimentation

Trained on a 4,000-row, 9-column loan dataset downloaded from Kaggle (`data/loan_dataset.csv`). Because Kaggle requires an authenticated download, `src/ml/generate_sample_dataset.py` also ships a schema-compatible synthetic dataset so the pipeline runs out of the box. To use a different dataset, place the CSV at `data/loan_dataset.csv`, rename its columns to match `config.ML_FEATURE_COLUMNS` and `config.ML_TARGET_COLUMN`, then re-run `python -m src.ml.train_model`.


**Model Experimentation:** `src/ml/experimentation.py` benchmarks six algorithms — Logistic Regression, Random Forest, Gradient Boosting, XGBoost, a PyTorch MLP, and a TensorFlow MLP — using stratified 5-fold cross-validation.

The PyTorch MLP achieved the highest recall (0.7961) and ROC AUC (0.9375) on the approved class and was selected for production.

**Production Metrics** (`src/ml/artifacts/metrics.json`):

| Model | ROC AUC | Precision | Recall | F1 |
|-------|---------|-----------|--------|-----|
| **PyTorch MLP (Production)** | 0.9375 | 0.7838 | 0.7961 | 0.7899 |
| XGBoost (Baseline) | 0.9297 | 0.7918 | 0.7439 | 0.7667 |

## Agentic Workflow (LangGraph)

The underwriting decision process is orchestrated by a LangGraph `StateGraph` in `src/agent/graph.py`. This separates ML inference from deterministic rules while allowing for human intervention:

1. **`score_ml`**: The PyTorch MLP evaluates the application and outputs a default probability and risk tier.
2. **`evaluate_rules`**: The deterministic rule engine evaluates the applicant against policy rules (Prime, Standard, Conditional, Reject).
3. **Conditional Edge**: If the application triggers a manual review rule (e.g., Rule 3 — Conditional), the graph routes to `human_review`.
4. **`human_review`**: The graph is compiled with `interrupt_before=["human_review"]` and the `MemorySaver` checkpointer, so it pauses before this node and persists its state. The application is routed to an underwriter for Human-in-the-Loop review.
5. **`finalize`**: Once the underwriter approves or rejects (or immediately if no review is needed), the graph resumes and finalizes the decision.

## RAG Pipeline

- `src/rag/build_policy_pdf.py` — generates `data/bank_policy.pdf` (replace with your own anytime)
- `src/rag/loader.py` — loads + chunks the PDF (`RecursiveCharacterTextSplitter`)
- `src/rag/vectorstore.py` — embeds chunks with a HuggingFace sentence-transformer, indexes in FAISS, caches to disk
- `src/rag/qa_chain.py` — retrieves top-k chunks, forces Groq/Llama 3 to answer only from that context, returns a fixed refusal message otherwise

## Enterprise Safety & Guardrails

`src/safety/guardrails.py` wraps the assistant with two layers of protection:

- **Input guardrails:** regex-based checks block prompt-injection attempts and off-topic queries before they reach the retrieval chain or the LLM.
- **Output guardrails:** PII patterns (PAN and Aadhaar numbers) are masked before the final answer is returned to the user.

Every block is recorded in the telemetry stream.

## Semantic Caching

`src/safety/semantic_cache.py` embeds each query with a Hugging Face sentence-transformer and stores it in a FAISS index. When a user asks a semantically similar question, the cached answer is returned instantly, which saves LLM API calls and reduces latency. Cache hits are recorded in the telemetry stream.

## Observability & Telemetry

- **Telemetry:** `src/safety/telemetry.py` logs system events — cache hits, guardrail blocks and latency — to a JSONL file.
- **System Health page:** `app_pages/6_System_Health.py` reads the telemetry log and displays Total Queries, Cache Hits, Blocked Guardrails and Average Latency.
- **LangSmith:** LLM calls are traced through LangSmith by setting `LANGCHAIN_TRACING_V2` and `LANGCHAIN_API_KEY` (see [Environment Variables](#environment-variables)).

## User Interface

`app.py` builds the app with Streamlit's `st.navigation`, which groups the sidebar into three sections: **Customer Portal**, **Underwriter Portal** and **System Admin**. A clean light theme is applied with CSS. Page files live in `app_pages/` (not `pages/`) so that Streamlit's automatic page routing does not conflict with `st.navigation`.

## Multilingual Voice AI

The **Apply for Loan** and **AI Assistant** pages are voice-first and multilingual. A customer can complete the entire interview and ask policy questions by speaking or typing in English, Telugu, Hindi, Tamil, or Kannada — the AI detects the language automatically and always replies in that same language, with the answer also read aloud.

The bank policy document itself is **not** translated. `bank_policy.pdf` stays English-only in FAISS; only the answer-generation step changes, instructing the LLM to reason over the retrieved English chunks but respond in the customer's language. Retrieval (LangChain + FAISS) is completely unchanged. See `src/rag/multilingual_chat.py`.

| Module | Purpose |
|--------|---------|
| `src/utils/language.py` | Detects the customer's language → ISO 639-1 code (en/te/hi/ta/kn). Unicode script check first, `langdetect` second, LLM fallback last — never raises, defaults to `en`. |
| `src/voice/stt.py` | Speech-to-text via `faster-whisper` (falls back to `openai-whisper`). Degrades to `engine_available=False` if neither is installed, so the UI falls back to typed text. |
| `src/voice/tts.py` | Text-to-speech via `gTTS`. Returns `None` on failure (offline, unsupported language) instead of raising — the calling page just skips the audio player. |
| `src/rag/multilingual_chat.py` | Wraps the existing `PolicyAssistant` (unmodified) with a language-aware prompt, plus a `translate_text()` helper used to render the final loan decision in the customer's language. |

### Voice Workflow

**Apply for Loan** — toggle "🎙️ Speak my answers"; each interview field has its own mic input. The transcribed text is shown for confirmation, pre-fills the form field below (spoken answers take priority over OCR pre-fill; both are just defaults the customer can still edit), and the detected language becomes the interview's active language.

"🔊 Hear questions" reads the interview questions aloud in the active language.

On submission, the ML pipeline, business rule engine, and database record are completely unchanged — voice input only ever produces the same normalized text/number values a typed answer would.

If the interview's active language wasn't English, the approval explanation is additionally translated and read aloud via TTS (the English explanation and the DB record stay as-is).

**AI Assistant** — toggle "🎙️ Voice" to ask a policy question by mic; language is auto-detected per message (or pinned via the sidebar language selector), and every answer includes an audio player.

### Supported Languages

| Language | ISO Code |
|----------|----------|
| English | `en` |
| Telugu | `te` |
| Hindi | `hi` |
| Tamil | `ta` |
| Kannada | `kn` |

### Installation of Whisper

Voice input needs one Whisper backend — `faster-whisper` (recommended, CPU-friendly CTranslate2 build) is tried first, `openai-whisper` second. `faster-whisper` is in `requirements.txt`; `openai-whisper` is an optional fallback you can install yourself:

```bash
pip install faster-whisper      # recommended — faster on CPU
# or
pip install openai-whisper      # requires ffmpeg on PATH
```

If neither is installed (or the model download fails), voice input is disabled automatically and the interview/assistant fall back to typed text — nothing else breaks.

### Microphone Permissions

Voice input uses Streamlit's native `st.audio_input`, which records through the browser's microphone API:

- **Browser:** grant microphone access when prompted (usually a padlock/camera icon in the address bar). If denied, re-enable it in the site's browser permissions and reload the page.
- **Streamlit Cloud / remote deployments:** the browser requires HTTPS (or `localhost`) to allow microphone access — plain HTTP on a remote host will silently block the mic prompt.

If the mic is unavailable or blocked, every voice-enabled page still works fully in typed-text mode.

## OCR Workflow

Upload PAN / Aadhaar / salary slip images on the **Upload Documents** page → PaddleOCR extracts raw text → regex parsers pull out PAN, Aadhaar, and income → fields pre-fill the **Apply for Loan** interview, editable by hand.

## API Integration

`src/api/cibil_api.py` exposes `CibilBureauClient.fetch_score(pan, dob)`. Today it's backed by a deterministic mock (`MockCibilProvider`); swapping to a real bureau means writing one new class satisfying the same `BureauProvider` interface. A thin FastAPI wrapper is included so the same logic can also be served as a literal `POST /cibil` HTTP endpoint:

```bash
uvicorn src.api.cibil_api:api_app --reload --port 8000
```

## Business Rule Engine

Four rules, evaluated in priority order, fully documented in `config.LENDING_RULES` and `src/decision/rule_engine.py`:

| Rule | CIBIL | Risk | Max DTI | Outcome | Max Loan | Rate |
|------|-------|------|---------|---------|----------|------|
| 1 — Prime | ≥ 780 | Low | < 30% | Approved | 10× salary | 9.5% |
| 2 — Standard | 720–779 | Low/Medium | < 40% | Approved | 8× salary | 11% |
| 3 — Conditional | 650–719 | Medium, 2y+ employment | — | Approved with Review | 5× salary | 13.5% |
| 4 — Reject | < 650, or High risk, or > 3 late payments | — | — | Rejected | — | — |

Interest rate = 9% base + risk adjustment (0/2/4%) + 1% if DTI > 40% + 1.5% if CIBIL < 700, clamped to 9%–18%.

## Installation (Local)

```bash
git clone https://github.com/rajkiran-ds/loan-guard-enterprise-ai.git
cd loan-guard-enterprise-ai
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env      # then add your GROQ_API_KEY

python -m src.rag.build_policy_pdf       # generate the policy PDF (or supply your own)
python -m src.ml.generate_sample_dataset # generate the synthetic dataset (or supply the Kaggle CSV)
python -m src.ml.train_model             # train and save the PyTorch MLP risk model

streamlit run app.py
```

## Docker Deployment

The entire application is containerized for reliable deployment across environments. The `Dockerfile` installs CPU-only PyTorch to keep the image small.

```bash
docker compose up --build -d
```

The app will be accessible at <http://localhost:8501>. The `docker-compose.yml` mounts two volumes:

- `./data` — persists the SQLite database and FAISS indexes
- the Hugging Face cache — persists downloaded embedding models

Both survive container restarts, so indexes and models are not rebuilt or re-downloaded each time.

## Environment Variables

See `.env.example`.

| Variable | Required | Description |
|----------|----------|-------------|
| `GROQ_API_KEY` | For the AI Assistant page | Groq API key for Llama 3 |
| `LANGCHAIN_TRACING_V2` | For LangSmith tracing | Set to `true` to trace LLM calls |
| `LANGCHAIN_API_KEY` | For LangSmith tracing | LangSmith API key |

```env
GROQ_API_KEY=your_key_here
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_key_here
```

Every other feature works without any external API key.

## Streamlit Deployment

1. Push this repo to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), point a new app at `app.py`.
3. Add `GROQ_API_KEY` under **App settings → Secrets** as:

```toml
GROQ_API_KEY = "your_key_here"
```

PaddleOCR's model weights download on first use — if Streamlit Cloud's environment blocks that, the OCR page degrades gracefully to manual entry.

## Limitations

While LoanGuard demonstrates a production-style architecture, the current implementation has the following scope boundaries:

- **Mock Bureau Integration:** CIBIL data is fetched via a deterministic mock provider. A production system would require secure, authenticated integration with a live bureau (Experian/Equifax/CIBIL).
- **Public Dataset:** The PyTorch MLP is trained on a public 4,000-row Kaggle dataset. Real-world banking data requires far more rigorous feature engineering and bias mitigation.
- **Authentication:** The Streamlit application does not currently implement user authentication. The Customer, Underwriter and System Admin navigation groups organize the pages but do not enforce access. A production system requires RBAC (Role-Based Access Control) to separate customer access from underwriter access.
- **Pattern-Based Guardrails:** Input guardrails use regex matching, so they catch known prompt-injection and off-topic patterns but are not a substitute for a model-based classifier.
- **Local Queue for Human Review:** The LangGraph human-in-the-loop workflow uses an in-memory `MemorySaver` checkpointer. If the Streamlit server restarts, pending reviews are lost. A production system would use a persistent database checkpointer (e.g., Postgres) and a proper ticketing queue.
- **Monolithic Deployment:** The app is deployed as a single container. At enterprise scale, the OCR extraction, RAG pipeline, and ML inference would be decoupled into microservices to scale independently.

## Future Improvements

- Real bureau integration (Experian/Equifax/CIBIL live API) via a new `BureauProvider`
- Model monitoring + drift detection on the PyTorch MLP risk model
- Role-based auth for underwriters reviewing "Approved with Review" cases
- Multi-document RAG (add loan agreement templates, FAQ docs)
- Async document verification queue for high application volume

---

**Author:** Pendyala Raj Kiran Reddy
[LinkedIn](https://www.linkedin.com/in/raj-kiran-reddy-b248173a6) · [GitHub](https://github.com/rajkiran-ds)