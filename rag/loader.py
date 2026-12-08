from langchain_core.documents import Document

from tools import ensure_ready, list_kb_documents


def load_helpdesk_documents() -> list[Document]:
    """Return all knowledge-base articles as LangChain Documents."""
    ensure_ready()
    articles = list_kb_documents()

    documents: list[Document] = []
    for article in articles:
        content = (article.get("content") or "").strip()
        if not content:
            continue

        documents.append(
            Document(
                page_content=content,
                metadata={
                    "article_id": str(article.get("id", "")),
                    "title": article.get("title", "Untitled article"),
                    "category": article.get("category", "General"),
                    "tags": ",".join(article.get("tags", [])),
                    "source": "Helpdesk knowledge base",
                },
            )
        )

    return documents
