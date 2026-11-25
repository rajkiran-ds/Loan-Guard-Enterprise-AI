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

    VL --> B["RAG Knowledge Assistant<br/>LangChain + FAISS + Groq Llama 3<br/>English policy PDF, reply in customer language"]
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

    style N1 fill:#14294D,stroke:#C9A648,color:#fff
    style N2 fill:#0B1F3A,stroke:#C9A648,color:#fff
    style N3 fill:#3A1F0B,stroke:#C9A648,color:#fff
```

## Layers

| Layer | Responsibility | Module |
|-------|----------------|--------|
| Voice and language | Transcribe speech, detect language, read answers aloud | `src/voice/`, `src/utils/language.py` |
| Knowledge | Answer policy questions grounded in `bank_policy.pdf` | `src/rag/` |
| Intake | Conversational interview, validation, OCR pre-fill | `pages/2_Apply_for_Loan.py`, `src/ocr/`, `src/utils/validators.py` |
| Bureau | Fetch CIBIL score behind a swappable interface | `src/api/` |
| Risk signal | Default probability and risk tier only | `src/ml/` |
| Decision | Deterministic rules, explanation, loan amount and rate | `src/decision/` |
| Orchestration | State machine wiring ML, rules and human review | `src/agent/graph.py` |
| Persistence and reporting | Application records, dashboard, PDF report | `src/database/`, `pages/4_Risk_Dashboard.py`, `src/decision/report_generator.py` |

## Underwriting Agent (LangGraph)

The `StateGraph` in `src/agent/graph.py` is the single entry point for every underwriting decision.

1. `score_ml` — the PyTorch MLP returns a default probability and a risk tier (`Low` / `Medium` / `High`).
2. `evaluate_rules` — the rule engine applies the four lending rules in priority order.
3. Conditional edge — only an outcome of **Approved with Review** (Rule 3) routes to `human_review`. Approved (Rules 1, 2) and Rejected (Rule 4) go straight to `finalize`.
4. `human_review` — calls `interrupt()`, which pauses the graph and persists state through the `MemorySaver` checkpointer. The application is flagged for an underwriter.
5. `finalize` — runs after the underwriter approves or rejects, or immediately when no review is needed. It writes the final amount, rate and explanation to the database.

## Why the ML model, the rule engine and the agent are separate

- `src/ml/` returns **only** a default probability and a risk category. It has no concept of "approve" or "reject".
- `src/decision/rule_engine.py` is the **only automated component** that produces a decision. A regulator or auditor can read `LENDING_RULES` in `config.py` line by line without needing to understand neural networks.
- `src/agent/graph.py` contains **no lending logic**. It only sequences the steps and decides when a human must step in.
- Borderline cases are resolved by a person, not by the model. The model is a signal, the policy engine is the decision-maker, the underwriter is the escalation path.

## Model Selection

`src/ml/experimentation.py` runs stratified 5-fold cross-validation over six algorithms: Logistic Regression, Random Forest, Gradient Boosting, XGBoost, a PyTorch MLP and a TensorFlow MLP.

| Model | ROC AUC | Precision | Recall | F1 |
|-------|---------|-----------|--------|-----|
| **PyTorch MLP (production)** | 0.9375 | 0.7838 | 0.7961 | 0.7899 |
| XGBoost (baseline) | 0.9297 | 0.7918 | 0.7439 | 0.7667 |

The PyTorch MLP was selected on ROC AUC and recall for the approved class. Metrics are stored in `src/ml/artifacts/metrics.json`.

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

## Deployment

```mermaid
flowchart LR
    DEV[Developer] -->|git push| GH[GitHub]
    GH --> SC["Streamlit Cloud<br/>app.py + Secrets"]
    DEV -->|docker compose up --build -d| DC["Docker Compose<br/>Streamlit on port 8501"]
    DC --- VOL[("data/ volume<br/>SQLite + FAISS index")]
```

- `Dockerfile` builds the application image, and `docker-compose.yml` mounts `data/` so the SQLite database and FAISS indexes survive container restarts.
- On Streamlit Cloud, `GROQ_API_KEY` is supplied through App settings → Secrets, and remote microphone access requires HTTPS.

## Swapping in the real bureau, dataset or checkpointer later

- **CIBIL**: implement a new class satisfying `BureauProvider` in `src/api/cibil_api.py` (e.g. `ExperianProvider`) and set `CIBIL_API_MODE=live` in `.env`. Nothing else changes.
- **Dataset**: replace `data/loan_dataset.csv` with the real Kaggle CSV (columns renamed to match `config.ML_FEATURE_COLUMNS` + `ML_TARGET_COLUMN`), then re-run `python -m src.ml.train_model`.
- **Review queue**: replace `MemorySaver` in `src/agent/graph.py` with a persistent database checkpointer so pending reviews survive a server restart. See the Limitations section of the README.