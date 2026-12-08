from langchain_core.documents import Document

import agents
import pipeline
import rag.retriever as retriever
import tools


def test_pdf_chunks_read_documents_from_knowledge_root(monkeypatch, tmp_path):
    from rag import chunker

    loaded_from = {}

    class FakeLoader:
        def __init__(self, directory):
            loaded_from["directory"] = directory

        def load(self):
            return [
                Document(
                    page_content="VPN connection steps and MFA checks.",
                    metadata={"source": str(tmp_path / "VPN-guide.pdf"), "page": 2},
                )
            ]

    monkeypatch.setattr(chunker, "PyPDFDirectoryLoader", FakeLoader)
    monkeypatch.setattr(chunker, "PROJECT_ROOT", tmp_path)
    pdf_dir = tmp_path / "knowledge"
    pdf_dir.mkdir()

    chunks = chunker.load_pdf_chunks()

    assert loaded_from["directory"] == str(pdf_dir)
    assert chunks[0].metadata["title"] == "VPN-guide"
    assert chunks[0].metadata["source"] == "VPN-guide.pdf"
    assert chunks[0].metadata["category"] == "IT"


def test_rag_index_uses_keyword_retrieval_when_ollama_embeddings_unavailable(
    monkeypatch, tmp_path
):
    index_path = tmp_path / "rag_index.db"
    documents = [
        Document(
            page_content="Disconnect and reconnect the VPN, confirm MFA, and check the VPN profile.",
            metadata={
                "title": "VPN connection guide",
                "category": "IT",
                "source": "VPN-guide.pdf",
            },
        ),
        Document(
            page_content="Check leave balances and request approvals in the HR portal.",
            metadata={
                "title": "Leave policy",
                "category": "HR",
                "source": "HR-policy.pdf",
            },
        ),
    ]
    monkeypatch.setattr(retriever, "_embed_documents", lambda docs: [[] for _ in docs])

    retriever.build_rag_index(
        documents=documents,
        db_path=index_path,
        include_pdf_chunks=False,
    )
    results = retriever.search_rag_documents(
        "VPN MFA profile connection",
        top_k=2,
        db_path=index_path,
    )

    assert results
    assert results[0]["title"] == "VPN connection guide"
    assert results[0]["retrieval_method"] == "keyword"
    assert results[0]["source"] == "VPN-guide.pdf"


def test_rag_index_is_not_rebuilt_when_knowledge_sources_are_unchanged(
    monkeypatch, tmp_path
):
    index_path = tmp_path / "rag_index.db"
    monkeypatch.setattr(retriever, "_embed_documents", lambda docs: [[] for _ in docs])
    retriever.build_rag_index(
        documents=[Document(page_content="A sample helpdesk article.")],
        db_path=index_path,
        include_pdf_chunks=False,
    )

    def unexpected_rebuild(*args, **kwargs):
        raise AssertionError("The RAG index should be reused while its sources are unchanged.")

    monkeypatch.setattr(retriever, "build_rag_index", unexpected_rebuild)

    assert retriever.ensure_rag_index(index_path) == 1


def test_semantic_retrieval_can_find_a_paraphrased_document(monkeypatch, tmp_path):
    index_path = tmp_path / "semantic_index.db"
    documents = [
        Document(
            page_content="Troubleshooting steps for a company virtual private network.",
            metadata={"title": "VPN connection guide", "source": "vpn.pdf"},
        ),
        Document(
            page_content="How staff request paid time off and manager approval.",
            metadata={"title": "Leave policy", "source": "leave.pdf"},
        ),
    ]
    vectors = [[0.0, 1.0], [1.0, 0.0]]

    class FakeEmbeddings:
        def embed_query(self, query):
            return [0.0, 1.0]

    monkeypatch.setattr(
        retriever,
        "_embed_documents",
        lambda docs: vectors,
    )
    monkeypatch.setattr(retriever, "get_embeddings", lambda: FakeEmbeddings())
    retriever.build_rag_index(
        documents=documents,
        db_path=index_path,
        include_pdf_chunks=False,
    )

    results = retriever.search_rag_documents(
        "remote secure connection",
        top_k=1,
        db_path=index_path,
    )

    assert results[0]["title"] == "VPN connection guide"
    assert results[0]["retrieval_method"] == "hybrid"


def test_keyword_index_upgrades_automatically_when_embedding_model_becomes_available(
    monkeypatch, tmp_path
):
    index_path = tmp_path / "upgrade_index.db"
    monkeypatch.setattr(retriever, "_embed_documents", lambda docs: [[] for _ in docs])
    retriever.build_rag_index(
        documents=[Document(page_content="Old keyword-only index")],
        db_path=index_path,
        include_pdf_chunks=False,
    )

    guide = Document(
        page_content="Steps for a virtual private network that disconnects remotely.",
        metadata={"title": "VPN connection guide", "source": "vpn-guide.pdf"},
    )

    class FakeEmbeddings:
        def embed_query(self, query):
            return [1.0, 0.0]

    monkeypatch.setattr(retriever, "load_helpdesk_documents", lambda: [guide])
    monkeypatch.setattr(retriever, "load_pdf_chunks", lambda directory: [])
    monkeypatch.setattr(retriever, "_embed_documents", lambda docs: [[1.0, 0.0] for _ in docs])
    monkeypatch.setattr(retriever, "_embedding_model_available", lambda: True)
    monkeypatch.setattr(retriever, "get_embeddings", lambda: FakeEmbeddings())

    results = retriever.search_rag_documents(
        "remote network connection keeps dropping",
        top_k=1,
        db_path=index_path,
    )

    assert results[0]["title"] == "VPN connection guide"
    assert results[0]["retrieval_method"] == "hybrid"


def test_shared_search_tool_searches_rag_documents_and_kb(monkeypatch):
    monkeypatch.setattr(
        retriever,
        "search_rag_documents",
        lambda query, top_k: [
            {
                "id": None,
                "title": "VPN setup guide",
                "category": "IT",
                "source": "VPN-guide.pdf",
                "tags": [],
                "content": "Check the VPN profile and MFA.",
                "metadata": {},
                "score": 0.9,
                "retrieval_method": "hybrid",
            }
        ],
    )
    monkeypatch.setattr(
        tools,
        "search_knowledge_base",
        lambda query, limit: [
            {
                "id": 4,
                "title": "Password reset",
                "category": "IT",
                "tags": ["password"],
                "content": "Use the approved password reset link.",
            }
        ],
    )

    results = tools.search_helpdesk_knowledge("VPN profile", limit=5)
    agent_tool_result = tools.knowledge_base_search.invoke({"query": "VPN profile"})

    assert {result["source_type"] for result in results} == {"document", "knowledge_base"}
    assert "VPN setup guide" in agent_tool_result
    assert "Password reset" in agent_tool_result


def test_evidence_context_includes_document_source_and_page():
    context = tools.format_kb_context(
        [
            {
                "title": "VPN guide",
                "category": "IT",
                "source": "VPN-guide.pdf",
                "metadata": {"page": 4},
                "content": "Check the VPN profile.",
            }
        ]
    )

    assert "VPN-guide.pdf, page 5" in context
    assert "Check the VPN profile." in context


def test_react_agent_can_make_targeted_search_decisions_and_adapts_steps(monkeypatch):
    captured = {}

    class AIMessage:
        content = "1. Check the updated VPN profile."

    class FakeAgent:
        def invoke(self, payload):
            captured["payload"] = payload
            return {"messages": [AIMessage()]}

    def fake_create_agent(*, model, tools, system_prompt):
        captured["tools"] = tools
        captured["system_prompt"] = system_prompt
        return FakeAgent()

    monkeypatch.setattr(agents, "create_agent", fake_create_agent)
    reply = agents.react_helpdesk_answer(
        "IT",
        "VPN still fails after I restarted the client.",
        [
            {"role": "user", "content": "I restarted the VPN client already."},
        ],
        [
            {
                "title": "VPN connection guide",
                "category": "IT",
                "source": "VPN-guide.pdf",
                "content": "Confirm internet access, verify MFA, and check the latest VPN profile.",
            }
        ],
        classification={"category": "IT", "priority": "medium"},
    )

    user_prompt = captured["payload"]["messages"][0]["content"]
    assert reply == "1. Check the updated VPN profile."
    assert any(tool.name == "knowledge_base_search" for tool in captured["tools"])
    assert "decide whether another targeted knowledge search" in captured["system_prompt"]
    assert "at most one concise follow-up question" in captured["system_prompt"]
    assert "never bundle questions" in captured["system_prompt"]
    assert "Do not use bullets, numbering, headings" in captured["system_prompt"]
    assert "VPN-guide.pdf" in user_prompt
    assert "Do not copy a whole document" in captured["system_prompt"]
    assert "already tried" in user_prompt


def test_fallback_response_avoids_recommending_a_completed_step():
    reply = agents.fallback_helpdesk_answer(
        "IT",
        "My VPN still does not connect.",
        [{"role": "user", "content": "I already restarted the VPN client."}],
        [
            {
                "title": "VPN connection guide",
                "source": "VPN-guide.pdf",
                "content": "Check MFA and the latest VPN profile.",
            }
        ],
        classification={
            "category": "IT",
            "priority": "medium",
            "suggestedActions": [
                "Restart the VPN client",
                "Check the MFA prompt",
                "Collect the exact error code",
            ],
        },
    )

    assert "Restart the VPN client" not in reply
    assert "Check the MFA prompt" in reply
    assert "VPN connection guide" in reply


def test_collaborative_retrieval_ranks_best_evidence_and_keeps_sources(monkeypatch):
    monkeypatch.setattr(agents, "build_knowledge_queries", lambda *args: ["VPN profile"])
    monkeypatch.setattr(
        pipeline,
        "search_helpdesk_knowledge",
        lambda query, limit: [
            {
                "title": "VPN guide",
                "source": "VPN-guide.pdf",
                "content": "Check the profile.",
                "score": 0.85,
            },
            {
                "title": "Other guide",
                "source": "other.pdf",
                "content": "Unrelated material.",
                "score": 0.1,
            },
        ],
    )

    queries, documents = pipeline.retrieve_collaborative_knowledge(
        "VPN profile",
        {"category": "IT"},
        [],
        limit=1,
    )

    assert queries == ["VPN profile"]
    assert documents[0]["source"] == "VPN-guide.pdf"
