from __future__ import annotations

from typing import Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from agents import get_llm
from rag.retriever import search_rag_documents


def answer_rag_question(
    question: str,
    top_k: int = 5,
    max_context_chars: int = 3200,
) -> str:
    docs = search_rag_documents(question, top_k=top_k)
    context_parts = []
    total_chars = 0
    for doc in docs:
        content = str(doc.get("content") or "").strip()
        if not content:
            continue
        snippet = (
            f"Title: {doc.get('title', 'Untitled')}\n"
            f"Category: {doc.get('category', 'General')}\n"
            f"Source: {doc.get('source', 'unknown')}\n"
            f"Content: {content}\n"
        )
        if total_chars + len(snippet) > max_context_chars:
            break
        context_parts.append(snippet)
        total_chars += len(snippet)

    context = "\n\n---\n\n".join(context_parts) if context_parts else "No relevant knowledge was found."

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpdesk assistant using local retrieval-grounded knowledge. "
                "Answer using the provided context and avoid guessing. If the context is insufficient, say so clearly.",
            ),
            (
                "human",
                """Question:
{question}

Relevant context:
{context}

Provide a concise but practical answer. Mention the sources you used when relevant.""",
            ),
        ]
    )

    try:
        return (
            prompt
            | get_llm(temperature=0.2, num_predict=700)
            | StrOutputParser()
        ).invoke({"question": question, "context": context})
    except Exception:
        if not docs:
            return "I could not find enough evidence in the knowledge base for this question."
        return "\n\n".join(
            f"{doc.get('title', 'Untitled')}: {doc.get('content', '')[:500]}"
            for doc in docs[:3]
        )


__all__ = ["answer_rag_question"]
