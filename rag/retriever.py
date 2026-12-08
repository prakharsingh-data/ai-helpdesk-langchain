from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterable

from langchain_core.documents import Document

from rag.chunker import PROJECT_ROOT, load_pdf_chunks
from rag.embedding import get_embeddings
from rag.loader import load_helpdesk_documents


LOGGER = logging.getLogger(__name__)
DEFAULT_INDEX_PATH = PROJECT_ROOT / "rag" / "rag_index.db"
PDF_ROOT = PROJECT_ROOT / "knowledge"
_embedding_warning_logged = False
_embedding_probe_cache: tuple[str, bool, float] | None = None
_EMBEDDING_PROBE_TTL_SECONDS = 30
_RAG_INDEX_VERSION = "2"
_STOP_WORDS = {
    "a", "about", "after", "again", "all", "also", "am", "an", "and", "any",
    "are", "as", "at", "be", "because", "been", "before", "being", "but", "by",
    "can", "could", "did", "do", "does", "during", "for", "from", "get", "got",
    "had", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its",
    "just", "me", "my", "of", "on", "or", "our", "out", "please", "should",
    "so", "still", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "to", "trying", "up", "us", "was", "we", "were", "when",
    "where", "which", "while", "who", "why", "will", "with", "would", "you",
    "your",
}


def _as_documents(items: Iterable[Document | dict[str, Any]]) -> list[Document]:
    documents: list[Document] = []
    for item in items:
        if isinstance(item, Document):
            documents.append(item)
        elif isinstance(item, dict):
            content = str(item.get("content") or item.get("page_content") or "").strip()
            if content:
                documents.append(
                    Document(page_content=content, metadata=dict(item.get("metadata") or item))
                )
    return documents


def _ensure_index_tables(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS rag_documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            category TEXT,
            source TEXT,
            tags TEXT,
            content TEXT NOT NULL,
            metadata TEXT,
            embedding TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS rag_index_state (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_rag_documents_category ON rag_documents(category)"
    )


def _index_source_fingerprint() -> str:
    from tools import ensure_ready, list_kb_documents

    ensure_ready()
    source_parts = [
        json.dumps(
            [
                {
                    "id": document.get("id"),
                    "title": document.get("title"),
                    "category": document.get("category"),
                    "tags": document.get("tags"),
                    "content": document.get("content"),
                    "updated_at": document.get("updated_at"),
                }
                for document in list_kb_documents()
            ],
            sort_keys=True,
            ensure_ascii=False,
        )
    ]

    for pdf_path in sorted(PDF_ROOT.rglob("*.pdf")) if PDF_ROOT.exists() else []:
        stat = pdf_path.stat()
        source_parts.append(
            f"{pdf_path.relative_to(PROJECT_ROOT)}:{stat.st_mtime_ns}:{stat.st_size}"
        )

    source_parts.append(f"embedding:{os.getenv('OLLAMA_EMBEDDING_MODEL', 'nomic-embed-text')}")
    source_parts.append(f"ollama_base_url:{os.getenv('OLLAMA_BASE_URL', '')}")
    source_parts.append(f"rag_index_version:{_RAG_INDEX_VERSION}")
    return hashlib.sha256("\n".join(source_parts).encode("utf-8")).hexdigest()


def _document_fields(document: Document) -> tuple[str, str, str, str, str, dict[str, Any]]:
    metadata = dict(document.metadata or {})
    title = str(metadata.get("title") or "Knowledge document")
    category = str(metadata.get("category") or "General")
    source = str(metadata.get("source") or metadata.get("article_id") or "Helpdesk knowledge base")
    raw_tags = metadata.get("tags", [])
    if isinstance(raw_tags, str):
        tags = [tag.strip() for tag in raw_tags.split(",") if tag.strip()]
    elif isinstance(raw_tags, (list, tuple)):
        tags = [str(tag) for tag in raw_tags if str(tag).strip()]
    else:
        tags = []
    content = document.page_content.strip()
    metadata["title"] = title
    metadata["category"] = category
    metadata["source"] = source
    metadata["tags"] = tags
    return title, category, source, ",".join(tags), content, metadata


def _vector_norm(vector: list[float]) -> float:
    return math.sqrt(sum(value * value for value in vector))


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not left or not right:
        return 0.0
    norm_left = _vector_norm(left)
    norm_right = _vector_norm(right)
    if norm_left == 0 or norm_right == 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (norm_left * norm_right)


def _tokens(text: str) -> list[str]:
    raw_tokens = re.findall(r"[a-z0-9]+", text.lower())
    normalized_tokens: list[str] = []
    for token in raw_tokens:
        if token.endswith("ing") and len(token) > 5:
            token = token[:-3]
            if len(token) > 2 and token[-1] == token[-2]:
                token = token[:-1]
        elif token.endswith("ied") and len(token) > 5:
            token = token[:-3] + "y"
        elif token.endswith("ed") and len(token) > 4:
            token = token[:-2]
        elif token.endswith("ly") and len(token) > 5:
            token = token[:-2]
        elif token.endswith("s") and len(token) > 4:
            token = token[:-1]
        if len(token) > 2 and token not in _STOP_WORDS:
            normalized_tokens.append(token)
    return normalized_tokens


def _keyword_score(query: str, document: dict[str, Any]) -> float:
    query_tokens = set(_tokens(query))
    if not query_tokens:
        return 0.0

    title = str(document.get("title") or "").lower()
    tags = " ".join(str(tag) for tag in document.get("tags", [])).lower()
    category = str(document.get("category") or "").lower()
    content = str(document.get("content") or "").lower()
    haystack = f"{title} {tags} {category} {content}"

    matched_tokens = 0
    score = 0.0
    for token in query_tokens:
        occurrences = haystack.count(token)
        if not occurrences:
            continue
        matched_tokens += 1
        score += min(occurrences, 3) * 0.5
        if token in title:
            score += 3.0
        if token in tags:
            score += 2.5
        if token in category:
            score += 0.75

    coverage = matched_tokens / len(query_tokens)
    return score * coverage**1.5


def _embed_documents(documents: list[Document]) -> list[list[float]]:
    global _embedding_warning_logged

    vectors: list[list[float]] = [[] for _ in documents]
    embedder = get_embeddings()
    batch_size = 32
    for start in range(0, len(documents), batch_size):
        batch = documents[start : start + batch_size]
        try:
            batch_vectors = embedder.embed_documents([doc.page_content for doc in batch])
        except Exception as exc:
            _cache_embedding_availability(False)
            if not _embedding_warning_logged:
                LOGGER.warning(
                    "Ollama document embeddings are unavailable; using lexical RAG retrieval: %s",
                    exc,
                )
                _embedding_warning_logged = True
            return vectors
        for offset, vector in enumerate(batch_vectors):
            if offset < len(batch):
                vectors[start + offset] = [float(value) for value in vector]
    return vectors


def _embedding_model_key() -> str:
    return "|".join(
        (
            os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
            os.getenv("OLLAMA_BASE_URL", ""),
        )
    )


def _cache_embedding_availability(available: bool) -> None:
    global _embedding_probe_cache
    _embedding_probe_cache = (_embedding_model_key(), available, time.monotonic())


def _embedding_model_available() -> bool:
    global _embedding_probe_cache, _embedding_warning_logged
    model_key = _embedding_model_key()
    now = time.monotonic()
    if _embedding_probe_cache:
        cached_model, cached_available, checked_at = _embedding_probe_cache
        if cached_model == model_key and (
            cached_available or now - checked_at < _EMBEDDING_PROBE_TTL_SECONDS
        ):
            return cached_available

    try:
        available = bool(get_embeddings().embed_query("helpdesk retrieval readiness"))
    except Exception as exc:
        _cache_embedding_availability(False)
        if not _embedding_warning_logged:
            LOGGER.warning(
                "Ollama embedding model is unavailable; RAG will use keyword retrieval: %s",
                exc,
            )
            _embedding_warning_logged = True
        return False

    _cache_embedding_availability(available)
    return available


def build_rag_index(
    documents: Iterable[Document | dict[str, Any]] | None = None,
    db_path: str | Path | None = None,
    include_pdf_chunks: bool = True,
) -> list[dict[str, Any]]:
    index_path = Path(db_path) if db_path else DEFAULT_INDEX_PATH
    index_path.parent.mkdir(parents=True, exist_ok=True)

    doc_list = _as_documents(documents) if documents is not None else load_helpdesk_documents()
    if include_pdf_chunks:
        doc_list.extend(load_pdf_chunks(PDF_ROOT))
    doc_list = [doc for doc in doc_list if doc.page_content.strip()]
    if not doc_list:
        return []

    vectors = _embed_documents(doc_list)
    source_fingerprint = _index_source_fingerprint()
    index_rows: list[dict[str, Any]] = []
    with sqlite3.connect(index_path) as connection:
        _ensure_index_tables(connection)
        connection.execute("DELETE FROM rag_documents")
        for document, embedding in zip(doc_list, vectors):
            title, category, source, tags, content, metadata = _document_fields(document)
            cursor = connection.execute(
                """
                INSERT INTO rag_documents (title, category, source, tags, content, metadata, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    title,
                    category,
                    source,
                    tags,
                    content,
                    json.dumps(metadata, ensure_ascii=False),
                    json.dumps(embedding, ensure_ascii=False),
                ),
            )
            index_rows.append(
                {
                    "id": cursor.lastrowid,
                    "title": title,
                    "category": category,
                    "source": source,
                    "tags": metadata["tags"],
                    "content": content,
                    "metadata": metadata,
                    "embedding": embedding,
                }
            )
        connection.execute(
            """
            INSERT INTO rag_index_state (key, value) VALUES ('source_fingerprint', ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (source_fingerprint,),
        )
        embedding_status = "semantic" if any(vectors) else "keyword"
        connection.execute(
            """
            INSERT INTO rag_index_state (key, value) VALUES ('embedding_status', ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (embedding_status,),
        )
        connection.commit()

    return index_rows


def ensure_rag_index(db_path: str | Path | None = None) -> int:
    index_path = Path(db_path) if db_path else DEFAULT_INDEX_PATH
    index_path.parent.mkdir(parents=True, exist_ok=True)
    fingerprint = _index_source_fingerprint()

    if index_path.exists():
        with sqlite3.connect(index_path) as connection:
            _ensure_index_tables(connection)
            state = connection.execute(
                "SELECT value FROM rag_index_state WHERE key = 'source_fingerprint'"
            ).fetchone()
            embedding_state = connection.execute(
                "SELECT value FROM rag_index_state WHERE key = 'embedding_status'"
            ).fetchone()
            count = connection.execute("SELECT COUNT(*) FROM rag_documents").fetchone()[0]
        if state and state[0] == fingerprint and count:
            if db_path is not None:
                if embedding_state and embedding_state[0] == "keyword":
                    if not _embedding_model_available():
                        return int(count)
                else:
                    return int(count)
            if embedding_state and embedding_state[0] == "semantic":
                return int(count)
            if embedding_state and embedding_state[0] == "keyword":
                if not _embedding_model_available():
                    return int(count)

    return len(build_rag_index(db_path=index_path))


def search_rag_documents(
    query: str,
    top_k: int = 5,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    query_text = " ".join((query or "").split()).strip()
    if not query_text or top_k <= 0:
        return []

    index_path = Path(db_path) if db_path else DEFAULT_INDEX_PATH
    ensure_rag_index(index_path)

    rows: list[tuple[Any, ...]]
    with sqlite3.connect(index_path) as connection:
        rows = connection.execute(
            """
            SELECT id, title, category, source, tags, content, metadata, embedding
            FROM rag_documents
            """
        ).fetchall()

    if not rows:
        return []

    documents: list[dict[str, Any]] = []
    for row in rows:
        try:
            metadata = json.loads(row[6]) if row[6] else {}
            embedding = json.loads(row[7]) if row[7] else []
        except (TypeError, json.JSONDecodeError):
            metadata, embedding = {}, []
        documents.append(
            {
                "id": metadata.get("article_id"),
                "title": row[1],
                "category": row[2],
                "source": row[3],
                "tags": [tag for tag in row[4].split(",") if tag] if row[4] else [],
                "content": row[5],
                "metadata": metadata,
                "embedding": embedding,
            }
        )

    query_vector: list[float] = []
    global _embedding_warning_logged
    if any(document["embedding"] for document in documents):
        try:
            query_vector = [float(value) for value in get_embeddings().embed_query(query_text)]
        except Exception as exc:
            if not _embedding_warning_logged:
                LOGGER.warning(
                    "Ollama query embeddings are unavailable; using lexical RAG retrieval: %s",
                    exc,
                )
                _embedding_warning_logged = True

    semantic_scores: list[float] = []
    keyword_scores = [_keyword_score(query_text, document) for document in documents]
    for document in documents:
        semantic_scores.append(
            _cosine_similarity(query_vector, document["embedding"])
            if query_vector and document["embedding"]
            else 0.0
        )

    def normalize(scores: list[float]) -> list[float]:
        positive_scores = [score for score in scores if score > 0]
        if not positive_scores:
            return [0.0] * len(scores)
        maximum = max(positive_scores)
        return [score / maximum if score > 0 else 0.0 for score in scores]

    normalized_semantic = normalize(semantic_scores)
    normalized_keyword = normalize(keyword_scores)
    semantic_available = bool(query_vector and any(normalized_semantic))
    ranked: list[tuple[float, dict[str, Any]]] = []
    for index, document in enumerate(documents):
        semantic = normalized_semantic[index]
        lexical = normalized_keyword[index]
        score = 0.7 * semantic + 0.3 * lexical if semantic_available else lexical
        if score <= 0:
            continue
        result = {key: value for key, value in document.items() if key != "embedding"}
        result["score"] = round(score, 4)
        result["retrieval_method"] = "hybrid" if semantic_available else "keyword"
        ranked.append((score, result))

    ranked.sort(key=lambda item: item[0], reverse=True)
    diversified: list[dict[str, Any]] = []
    pdf_source_counts: dict[str, int] = {}
    for _, document in ranked:
        metadata = document.get("metadata") or {}
        source = str(document.get("source") or "")
        is_pdf_chunk = source.lower().endswith(".pdf") and not metadata.get("article_id")
        if is_pdf_chunk and pdf_source_counts.get(source, 0) >= 2:
            continue
        if is_pdf_chunk:
            pdf_source_counts[source] = pdf_source_counts.get(source, 0) + 1
        diversified.append(document)
        if len(diversified) == top_k:
            break
    return diversified
