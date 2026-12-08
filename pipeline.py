from typing import Any

import agents as agents_module
from agents import (
    answer_support_message,
    build_multi_agent_plan,
    classify_ticket,
    format_knowledge_queries,
    make_ticket_title,
    suggest_ticket_actions,
)
from tools import (
    create_conversation,
    create_ticket,
    dashboard_stats,
    ensure_ready,
    get_messages,
    get_ticket,
    list_tickets,
    save_message,
    search_helpdesk_knowledge,
    search_knowledge_base,
)


def bootstrap() -> None:
    ensure_ready()


def start_conversation(agent_type: str = "IT", user_id: int | None = None) -> dict[str, Any]:
    bootstrap()
    return create_conversation(title="New Support Chat", agent_type=agent_type, user_id=user_id)


def retrieve_collaborative_knowledge(
    content: str,
    classification: dict[str, Any],
    history: list[dict[str, Any]],
    limit: int = 5,
) -> tuple[list[str], list[dict[str, Any]]]:
    queries = agents_module.build_knowledge_queries(content, classification, history)
    documents_by_id: dict[int, dict[str, Any]] = {}
    fallback_documents: list[dict[str, Any]] = []

    for query in queries:
        for document in search_helpdesk_knowledge(query, limit=limit):
            document_id = document.get("id")
            identity = (
                str(document_id) if isinstance(document_id, int)
                else (
                    str(document.get("title", "")).strip().lower(),
                    str(document.get("content", "")).strip().lower(),
                )
            )
            if isinstance(identity, tuple):
                fallback_documents.append(document)
            else:
                documents_by_id.setdefault(identity, document)

    merged_documents = list(documents_by_id.values())
    merged_documents.extend(fallback_documents)
    merged_documents.sort(
        key=lambda document: float(document.get("score", 0.0) or 0.0),
        reverse=True,
    )
    return queries, merged_documents[:limit]


def submit_support_message(conversation_id: int, content: str, active_agent: str = "IT") -> dict[str, Any]:
    bootstrap()

    user_message = save_message(conversation_id, "user", content)
    classification = classify_ticket(content)
    agent_type = classification.get("agentType") or active_agent
    history = get_messages(conversation_id, limit=8)
    knowledge_queries, kb_documents = retrieve_collaborative_knowledge(content, classification, history)
    knowledge_query = format_knowledge_queries(knowledge_queries)
    multi_agent_plan = build_multi_agent_plan(content, classification, history)
    assistant_reply = answer_support_message(
        agent_type,
        content,
        history,
        kb_documents,
        classification=classification,
        knowledge_query=knowledge_query,
        plan=multi_agent_plan,
    )
    assistant_message = save_message(conversation_id, "assistant", assistant_reply)

    return {
        "conversationId": conversation_id,
        "userMessage": user_message,
        "assistantMessage": assistant_message,
        "reply": assistant_reply,
        "classification": classification,
        "knowledgeQuery": knowledge_query,
        "knowledgeQueries": knowledge_queries,
        "knowledgeBase": kb_documents,
        "multiAgentPlan": multi_agent_plan,
        "lowConfidence": float(classification.get("confidence", 0.0)) < 0.7,
    }


def create_ticket_from_message(
    message: str,
    classification: dict[str, Any],
    employee_name: str | None = None,
    employee_id: str | None = None,
    conversation_id: int | None = None,
    created_by_user_id: int | None = None,
) -> dict[str, Any]:
    return create_ticket(
        title=make_ticket_title(message),
        description=message,
        category=classification.get("category", "General"),
        priority=classification.get("priority", "medium"),
        sentiment=classification.get("sentiment", "neutral"),
        employee_name=employee_name,
        employee_id=employee_id,
        created_by_user_id=created_by_user_id,
        conversation_id=conversation_id,
        ai_confidence=classification.get("confidence"),
    )


def ticket_action_plan(
    ticket_id: int,
    user_id: int | None = None,
    include_all: bool = False,
) -> str:
    ticket = get_ticket(ticket_id, user_id=user_id, include_all=include_all)
    if not ticket:
        return "Ticket not found."
    kb_documents = search_knowledge_base(f"{ticket['title']} {ticket['description']}")
    return suggest_ticket_actions(ticket, kb_documents)


def get_dashboard(user_id: int | None = None, include_all: bool = False) -> dict[str, Any]:
    bootstrap()
    return dashboard_stats(user_id=user_id, include_all=include_all)


def get_recent_tickets(
    limit: int = 10,
    user_id: int | None = None,
    include_all: bool = False,
) -> list[dict[str, Any]]:
    bootstrap()
    return list_tickets(user_id=user_id, include_all=include_all)[:limit]


def run_ticket_pipeline(message: str) -> dict[str, Any]:
    bootstrap()
    classification = classify_ticket(message)
    knowledge_queries, kb_documents = retrieve_collaborative_knowledge(message, classification, [])
    knowledge_query = format_knowledge_queries(knowledge_queries)
    return {
        "classification": classification,
        "knowledgeQuery": knowledge_query,
        "knowledgeQueries": knowledge_queries,
        "knowledgeBase": kb_documents,
        "ticketTitle": make_ticket_title(message),
    }
