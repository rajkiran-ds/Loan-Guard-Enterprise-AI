"""
src/rag/qa_chain.py
----------------------
FEATURE 1 — RAG Knowledge Assistant.

Wires the FAISS retriever (vectorstore.py) to a Groq-hosted Llama 3 model
through a system prompt that hard-forbids answering from anything except
the retrieved bank_policy.pdf chunks. If retrieval comes back empty or the
LLM can't ground an answer in the provided context, we return
RAG_NOT_FOUND_MESSAGE instead of letting the model guess — this is what
"never hallucinates" means operationally, not just as a prompt request.

UPDATED: Integrated Enterprise AI safety features including Semantic Cache,
Input/Output Guardrails, and Telemetry observability.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_groq import ChatGroq

from config import GROQ_API_KEY, GROQ_MODEL, RAG_NOT_FOUND_MESSAGE, RAG_TOP_K
from src.rag.vectorstore import build_vectorstore
from src.utils.logger import get_logger

# Enterprise Safety & Observability modules
from src.safety.guardrails import Guardrails
from src.safety.semantic_cache import get_semantic_cache
from src.safety.telemetry import Telemetry

logger = get_logger(__name__)

# Initialize the semantic cache globally so it persists across Streamlit reruns
semantic_cache = get_semantic_cache()

_SYSTEM_PROMPT = """You are the LoanGuard Enterprise AI policy assistant.

RULES (never break these):
1. Answer ONLY using the "POLICY CONTEXT" provided below. Do not use outside
   knowledge about banking, loans, or anything else, even if you believe you
   know the answer.
2. If the POLICY CONTEXT does not contain enough information to answer the
   question, respond with EXACTLY this sentence and nothing else:
   "{not_found}"
3. Never invent numbers, fees, dates, or policy terms that are not literally
   present in the POLICY CONTEXT.
4. Keep answers concise and cite the general topic (e.g. "Per the EMI
   policy section...") without fabricating a page number if one isn't
   given.

POLICY CONTEXT:
{context}
"""


@dataclass
class RAGAnswer:
    answer: str
    source_chunks: list[str] = field(default_factory=list)
    grounded: bool = True
    cached: bool = False  # NEW: Tracks if the answer came from the semantic cache


class PolicyAssistant:
    """Lazy-loading singleton so Streamlit reruns reuse the same FAISS
    index and LLM client instead of rebuilding them on every interaction."""

    _vectorstore = None
    _llm = None

    @classmethod
    def _get_vectorstore(cls):
        if cls._vectorstore is None:
            cls._vectorstore = build_vectorstore()
        return cls._vectorstore

    @classmethod
    def _get_llm(cls) -> ChatGroq:
        if cls._llm is None:
            if not GROQ_API_KEY:
                raise RuntimeError(
                    "GROQ_API_KEY is not set. Add it to your .env file "
                    "(see .env.example)."
                )
            cls._llm = ChatGroq(api_key=GROQ_API_KEY, model=GROQ_MODEL, temperature=0)
        return cls._llm

    @classmethod
    def ask(cls, question: str, top_k: int = RAG_TOP_K) -> RAGAnswer:
        start_time = time.time()

        if not question or not question.strip():
            return RAGAnswer(answer=RAG_NOT_FOUND_MESSAGE, grounded=False, cached=False)

        # ---------------------------------------------------------
        # 1. INPUT GUARDRAIL (Block injections / off-topic queries)
        # ---------------------------------------------------------
        is_safe, block_msg = Guardrails.check_input(question)
        if not is_safe:
            latency = (time.time() - start_time) * 1000
            Telemetry.log_event("query", question, latency, guardrail_triggered=True)
            logger.warning("Guardrail blocked query: %s", question)
            return RAGAnswer(answer=block_msg, grounded=False, cached=False)

        # ---------------------------------------------------------
        # 2. SEMANTIC CACHE (Return instant answer if similar query exists)
        # ---------------------------------------------------------
        cached_answer = semantic_cache.get(question)
        if cached_answer:
            latency = (time.time() - start_time) * 1000
            Telemetry.log_event("query", question, latency, cache_hit=True)
            logger.info("Semantic cache hit for question: %r", question)
            return RAGAnswer(answer=cached_answer, grounded=True, cached=True)

        # ---------------------------------------------------------
        # 3. CORE RAG PIPELINE (Retrieval + LLM Generation)
        # ---------------------------------------------------------
        vectorstore = cls._get_vectorstore()
        docs: list[Document] = vectorstore.similarity_search(question, k=top_k)

        if not docs:
            logger.info("No chunks retrieved for question: %s", question)
            latency = (time.time() - start_time) * 1000
            Telemetry.log_event("query", question, latency)
            return RAGAnswer(answer=RAG_NOT_FOUND_MESSAGE, grounded=False, cached=False)

        context = "\n\n---\n\n".join(d.page_content for d in docs)
        system_message = _SYSTEM_PROMPT.format(not_found=RAG_NOT_FOUND_MESSAGE, context=context)

        llm = cls._get_llm()
        response = llm.invoke(
            [
                {"role": "system", "content": system_message},
                {"role": "user", "content": question},
            ]
        )
        
        answer_text = response.content.strip()
        grounded = RAG_NOT_FOUND_MESSAGE not in answer_text

        # ---------------------------------------------------------
        # 4. OUTPUT GUARDRAIL (Mask PII in the final response)
        # ---------------------------------------------------------
        safe_answer = Guardrails.check_output(answer_text)

        # ---------------------------------------------------------
        # 5. SAVE TO CACHE & LOG TELEMETRY
        # ---------------------------------------------------------
        # We only cache answers that are actually grounded in the policy
        if grounded:
            semantic_cache.put(question, safe_answer)

        latency = (time.time() - start_time) * 1000
        Telemetry.log_event("query", question, latency)

        logger.info("RAG answer grounded=%s for question=%r", grounded, question)
        return RAGAnswer(
            answer=safe_answer,
            source_chunks=[d.page_content for d in docs],
            grounded=grounded,
            cached=False
        )