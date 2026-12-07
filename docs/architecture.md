# LoanGuard Enterprise AI — Architecture

## System Overview

```mermaid
flowchart TD
    A([Customer]) <--> VL

    subgraph VL["Voice and Language Layer"]
        STT["Speech-to-Text<br/>faster-whisper / openai-whisper"]
        LD["Language Detection<br/>en / te / hi / ta / kn"]
        TTS["Text-to-Speech<br/>gTTS"]
    end

    VL --> SG

    subgraph SG["Safety and Performance Layer"]
        G1["Input Guardrails<br/>prompt injection + off-topic regex"]
        SC["Semantic Cache<br/>FAISS + Hugging Face embeddings"]
        G2["Output Guardrails<br/>PII masking: PAN, Aadhaar"]
    end

    SG --> B["RAG Knowledge Assistant<br/>LangChain + FAISS + Groq Llama 3<br/>English policy PDF, reply in customer language"]
    VL --> C["Conversational Interview<br/>Streamlit + validators"]
    C <--> D["OCR Verification<br/>PaddleOCR"]
    C --> E["Mock CIBIL API<br/>BureauProvider abstraction"]
    E --> AG

    subgraph AG["LangGraph Underwriting Agent"]
        N1["score_ml<br/>PyTorch MLP: probability + risk tier"]
        N2["evaluate_rules<br/>deterministic rule engine"]
        N3["human_review<br/>interrupt + MemorySaver"]
        N4["finalize<br/>loan amount + rate"]
        N1 --> N2
        N2 -->|"Rule 3 Conditional"| N3
        N2 -->|"Rules 1, 2, 4"| N4
        N3 -->|"underwriter approves or rejects"| N4
    end

    AG --> H[("SQLite via SQLAlchemy")]
    N4 --> I["Executive PDF Report<br/>ReportLab"]
    H --> J["Risk Dashboard<br/>Plotly"]

    SG -.->|"cache hits, blocks, latency"| T["Telemetry<br/>JSONL event log"]
    T --> SH["System Health Page<br/>Streamlit"]
    B -.->|"LLM traces"| LS["LangSmith"]

    style N1 fill:#14294D,stroke:#C9A648,color:#fff
    style N2 fill:#0B1F3A,stroke:#C9A648,color:#fff
    style N3 fill:#3A1F0B,stroke:#C9A648,color:#fff
    style G1 fill:#3A0B0B,stroke:#C9A648,color:#fff
    style G2 fill:#3A0B0B,stroke:#C9A648,color:#fff
```

## Layers

| Layer | Responsibility | Module |
|-------|----------------|--------|
| Interface | Grouped sidebar navigation (Customer Portal, Underwriter Portal, System Admin), light theme | `app.py`, `app_pages/`, `src/utils/` |
| Voice and language | Transcribe speech, detect language, read answers aloud | `src/voice/`, `src/utils/language.py` |
| Safety | Block prompt injection and off-topic queries, mask PII in answers | `src/safety/guardrails.py` |
| Performance | Return cached answers for semantically similar questions | `src/safety/semantic_cache.py` |
| Knowledge | Answer policy questions grounded in `bank_policy.pdf` | `src/rag/` |
| Intake | Conversational interview, validation, OCR pre-fill | `app_pages/2_Apply_for_Loan.py`, `src/ocr/`, `src/utils/validators.py` |
| Bureau | Fetch CIBIL score behind a swappable interface | `src/api/` |
| Risk signal | Default probability and risk tier only | `src/ml/` |
| Decision | Deterministic rules, explanation, loan amount and rate | `src/decision/` |
| Orchestration | State machine wiring ML, rules and human review | `src/agent/graph.py` |
| Observability | Event logging, health metrics, LLM tracing | `src/safety/telemetry.py`, `app_pages/6_System_Health.py`, LangSmith |
| Persistence and reporting | Application records, dashboard, PDF report | `src/database/`, `app_pages/4_Risk_Dashboard.py`, `src/decision/report_generator.py` |

## Assistant Request Path

Every policy question passes through the same guarded path, and every outcome is logged to telemetry.

```mermaid
flowchart TD
    Q["Customer question"] --> IG{"Input Guardrails<br/>regex"}
    IG -->|"blocked"| BL["Refusal message"]
    IG -->|"allowed"| SC{"Semantic Cache<br/>FAISS + Hugging Face embeddings"}
    SC -->|"hit"| CA["Return cached answer"]
    SC -->|"miss"| RT["Retrieve top-k chunks<br/>FAISS over bank_policy.pdf"]
    RT -->|"no chunks"| BL2["Fixed refusal message"]
    RT --> LLM["Groq Llama 3<br/>answer only from context,<br/>fixed refusal otherwise"]
    LLM --> OG["Output Guardrails<br/>mask PAN + Aadhaar"]
    OG --> ST["Store in cache<br/>grounded answers only"]
    ST --> ANS["Answer to customer"]
    BL2 --> TEL
    BL --> TEL["Telemetry<br/>JSONL event log"]
    CA --> TEL
    ANS --> TEL
    LLM -.->|"trace"| LS["LangSmith"]
```

1. **Input guardrails** — regex checks block prompt-injection attempts and off-topic queries. A blocked query never reaches retrieval or the LLM.
2. **Semantic cache** — the query is embedded and compared against previously answered queries in FAISS. A semantically similar match returns the cached answer instantly, saving an LLM call.
3. **Retrieval and generation** — on a cache miss, the top-k policy chunks are retrieved and the LLM is forced to answer only from that context, returning a fixed refusal message otherwise.
4. **Output guardrails** — PAN and Aadhaar patterns are masked before the answer is returned.
5. **Cache write** — a grounded answer is stored in the cache after masking, so cached answers are already masked.
6. **Telemetry** — cache hits, guardrail blocks and latency are appended to a JSONL log.


## Underwriting Agent (LangGraph)

The `StateGraph` in `src/agent/graph.py` is the single entry point for every underwriting decision.

1. `score_ml` — the PyTorch MLP returns a default probability and a risk tier (`Low` / `Medium` / `High`).
2. `evaluate_rules` — the rule engine applies the four lending rules in priority order.
3. Conditional edge — only an outcome of **Approved with Review** (Rule 3) routes to `human_review`. Approved (Rules 1, 2) and Rejected (Rule 4) go straight to `finalize`.
4. `human_review` — calls `interrupt()`, which pauses the graph and persists state through the `MemorySaver` checkpointer. The application is routed to an underwriter for Human-in-the-Loop review.
5. `finalize` — runs after the underwriter approves or rejects, or immediately when no review is needed. It writes the final amount, rate and explanation to the database.

## Why the ML model, the rule engine and the agent are separate

- `src/ml/` returns **only** a default probability and a risk category. It has no concept of "approve" or "reject".
- `src/decision/rule_engine.py` is the **only automated component** that produces a decision. A regulator or auditor can read `LENDING_RULES` in `config.py` line by line without needing to understand neural networks.
- `src/agent/graph.py` contains **no lending logic**. It only sequences the steps and decides when a human must step in.
- Borderline cases are resolved by a person, not by the model. The model is a signal, the policy engine is the decision-maker, the underwriter is the escalation path.

## Model Selection

`src/ml/experimentation.py` benchmarks six algorithms using stratified 5-fold cross-validation: Logistic Regression, Random Forest, Gradient Boosting, XGBoost, a PyTorch MLP and a TensorFlow MLP.

| Model | ROC AUC | Precision | Recall | F1 |
|-------|---------|-----------|--------|-----|
| **PyTorch MLP (production)** | 0.9375 | 0.7838 | 0.7961 | 0.7899 |
| XGBoost (baseline) | 0.9297 | 0.7918 | 0.7439 | 0.7667 |

The PyTorch MLP achieved the highest recall (0.7961) and ROC AUC (0.9375) on the approved class and was selected for production. Metrics are stored in `src/ml/artifacts/metrics.json`.

## Enterprise Safety and Guardrails

- **Input guardrails** run before any retrieval or LLM call. They use regex patterns to block prompt-injection attacks and off-topic queries.
- **Output guardrails** run on the generated answer. They mask PII, specifically PAN and Aadhaar numbers, before the answer is returned to the user.
- Guardrails live in `src/safety/guardrails.py`, separate from the RAG chain, so the retrieval and generation code stays unchanged.
- Every block is logged to telemetry, so blocked attempts are visible on the System Health page.

## Semantic Caching

`src/safety/semantic_cache.py` embeds each query with a Hugging Face sentence-transformer and indexes it in FAISS alongside its answer. A semantically similar question returns the cached answer without calling the LLM, which reduces LLM API cost and latency. Only grounded answers are cached, and they are stored after output masking. Cache hits are logged to telemetry. 

## Observability

- **Telemetry** (`src/safety/telemetry.py`) logs system events — cache hits, guardrail blocks and latency — to `telemetry_logs.jsonl` in the data directory.

- **System Health page** (`app_pages/6_System_Health.py`) reads that log and displays Total Queries, Cache Hits, Blocked Guardrails and Average Latency.
- **LangSmith** provides deep LLM tracing. It is enabled through the `LANGCHAIN_TRACING_V2` and `LANGCHAIN_API_KEY` environment variables, with no code changes in the RAG chain.

## Interface and Navigation

- `app.py` uses Streamlit's `st.navigation` to group the sidebar into **Customer Portal** (Apply for Loan, Upload Documents, AI Policy Assistant), **Underwriter Portal** (Risk Dashboard, Approval Reports) and **System Admin** (Observability & Health).
- A clean light theme is applied with CSS.
- Page files live in `app_pages/` rather than `pages/`, which avoids conflicts with Streamlit's automatic page routing.

## Multilingual Voice Design

- The policy PDF stays **English-only** in FAISS. Retrieval is unchanged.
- Only answer generation changes: the LLM reasons over the retrieved English chunks and replies in the customer's language (`src/rag/multilingual_chat.py`).
- Language detection order: Unicode script check, then `langdetect`, then LLM fallback. It never raises and defaults to `en`.
- Voice input only produces the same normalized text and number values a typed answer would, so the ML pipeline, rule engine and database record are unaffected.
- When the interview language is not English, the approval explanation is additionally translated and read aloud. The English explanation and the database record stay as they are.

## Graceful Degradation

| Component | If unavailable | Behavior |
|-----------|----------------|----------|
| PaddleOCR | Weights blocked or not installed | OCR page falls back to manual entry |
| Whisper | Neither backend installed | Voice input disabled, typed text used |
| gTTS | Offline or unsupported language | Audio player skipped, text still shown |
| Microphone | Permission denied or no HTTPS | Typed-text mode |
| `GROQ_API_KEY` | Not set | Only the AI Assistant page is affected |
| LangSmith variables | Not set | LLM tracing is off, the application is unaffected |

## Deployment

```mermaid
flowchart LR
    DEV[Developer] -->|git push| GH[GitHub]
    GH --> SC["Streamlit Cloud<br/>app.py + Secrets"]
    DEV -->|docker compose up --build -d| DC["Docker Compose<br/>Streamlit on port 8501"]
    DC --- V1[("./data volume<br/>SQLite + FAISS indexes")]
    DC --- V2[("Hugging Face cache volume<br/>embedding models")]
```

- The `Dockerfile` builds the application image with CPU-only PyTorch to keep the image small.
- `docker-compose.yml` mounts `./data` so the SQLite database and FAISS indexes survive restarts, and mounts a named `hf_cache` volume mounted at `/root/.cache/huggingface`  so embedding models are not re-downloaded.
- On Streamlit Cloud, `GROQ_API_KEY` is supplied through App settings → Secrets, and remote microphone access requires HTTPS.

## Swapping in the real bureau, dataset or checkpointer later

- **CIBIL**: implement a new class satisfying `BureauProvider` in `src/api/cibil_api.py` (e.g. `ExperianProvider`) and set `CIBIL_API_MODE=live` in `.env`. Nothing else changes.
- **Dataset**: replace `data/loan_dataset.csv` with the real Kaggle CSV (columns renamed to match `config.ML_FEATURE_COLUMNS` + `ML_TARGET_COLUMN`), then re-run `python -m src.ml.train_model`.
- **Review queue**: replace `MemorySaver` in `src/agent/graph.py` with a persistent database checkpointer so pending reviews survive a server restart. See the Limitations section of the README.