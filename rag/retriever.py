from __future__ import annotations

from pathlib import Path
import os
from threading import Lock
from typing import Dict, List

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_gigachat.embeddings import GigaChatEmbeddings


_RAG_LOCK = Lock()
_RAG_STORE: FAISS | None = None

KNOWLEDGE_DIR = Path(__file__).resolve().parent / "knowledge"


def _load_documents() -> List:
    docs = []
    if not KNOWLEDGE_DIR.exists():
        return docs
    for p in sorted(KNOWLEDGE_DIR.glob("*.md")):
        loader = TextLoader(str(p), encoding="utf-8")
        docs.extend(loader.load())
    return docs


def _build_store() -> FAISS:
    docs = _load_documents()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=140,
        separators=["\n## ", "\n### ", "\n- ", "\n", " "],
    )
    chunks = splitter.split_documents(docs)
    embeddings = _build_embeddings()
    return FAISS.from_documents(chunks, embeddings)


def _build_embeddings():
    """
    Нативные embeddings через langchain-gigachat.
    """
    credentials = os.getenv("GIGACHAT_CREDENTIALS", "").strip()
    if not credentials:
        raise RuntimeError(
            "Для RAG обязателен GIGACHAT_CREDENTIALS (используется только GigaChatEmbeddings)."
        )
    verify_ssl = os.getenv("GIGACHAT_VERIFY_SSL", "true").lower() in {"1", "true", "yes"}
    scope = os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")
    base_url = os.getenv("GIGACHAT_BASE_URL", "https://gigachat.devices.sberbank.ru/api/v1")
    return GigaChatEmbeddings(
        credentials=credentials,
        verify_ssl_certs=verify_ssl,
        scope=scope,
        base_url=base_url,
    )


def get_store() -> FAISS | None:
    global _RAG_STORE
    if _RAG_STORE is not None:
        return _RAG_STORE
    with _RAG_LOCK:
        if _RAG_STORE is None:
            _RAG_STORE = _build_store()
    return _RAG_STORE


def build_rag_query(context: Dict) -> str:
    probs = context.get("probabilities", {})
    top_risk = sorted(probs.items(), key=lambda x: x[1], reverse=True)
    top_risk_name = top_risk[0][0] if top_risk else "risk_unknown"
    top_risk_value = top_risk[0][1] if top_risk else 0.0
    stage = context.get("stage", "unknown")
    top_feature = context.get("top_feature", "unknown")
    return (
        f"Стадия {stage}. Наибольший риск: {top_risk_name}={top_risk_value:.3f}. "
        f"Главный фактор SHAP: {top_feature}. "
        "Нужны правила интерпретации метрик, причинно-следственный анализ и формат ответа."
    )


def retrieve_knowledge(context: Dict, k: int = 6) -> str:
    store = get_store()
    if store is None:
        return ""
    query = build_rag_query(context)
    docs = store.similarity_search(query, k=k)
    formatted = []
    for i, d in enumerate(docs, 1):
        src = d.metadata.get("source", "knowledge")
        formatted.append(f"[Doc {i} | {Path(src).name}]\n{d.page_content}")
    return "\n\n".join(formatted)
