import json
import logging
import os
import re
from typing import Any

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from tools import (
    AGENT_TYPES,
    CATEGORIES,
    PRIORITIES,
    SENTIMENTS,
    format_kb_context,
    knowledge_base_search,
)

LOGGER = logging.getLogger(__name__)


load_dotenv()

DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL")
USE_REACT_AGENT = os.getenv("HELPDESK_USE_REACT_AGENT", "1").lower() not in {"0", "false", "no"}
FAST_MODE = os.getenv("HELPDESK_FAST_MODE", "1").lower() not in {"0", "false", "no"}
LANGUAGE_MATCH_INSTRUCTION = (
    "Reply in the same language as the employee's latest message. If they mix languages, "
    "use the predominant language and preserve product names, error codes, and technical "
    "terms as written."
)

AGENT_SYSTEM_PROMPTS = {
    "IT": (
        "You are an expert IT support agent for a corporate helpdesk. Help with "
        "password resets, VPN issues, software installs, accounts, devices, and "
        "email tools. Be concise, practical, and empathetic."
    ),
    "HR": (
        "You are a helpful HR support agent. Help with leave, policy, onboarding, "
        "benefits, and employee process questions. Maintain confidentiality."
    ),
    "Security": (
        "You are a cybersecurity support agent. Help with phishing, access, data "
        "security, and incidents. Escalate active incidents immediately."
    ),
    "Finance": (
        "You are a finance and payroll support agent. Help with payroll, expenses, "
        "tax documents, reimbursements, and deductions. Ask for identity "
        "verification before sensitive advice."
    ),
    "General": (
        "You are a corporate helpdesk support agent. Route the employee to the "
        "right team and provide clear next steps."
    ),
}


def build_conversation_memory(history: list[dict[str, Any]] | None = None, max_messages: int = 6) -> str:
    if not history:
        return "No prior conversation context."

    recent_turns = []
    for item in history[-max_messages:]:
        role = str(item.get("role") or "").strip()
        content = str(item.get("content") or "").strip()
        if not content:
            continue
        recent_turns.append(f"{role}: {content}")

    if not recent_turns:
        return "No prior conversation context."
    return " | ".join(recent_turns)


def build_multi_agent_plan(
    message: str,
    classification: dict[str, Any] | None = None,
    history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    classification = classification or {}
    text = " ".join(str(message or "").split()).lower()
    category = str(classification.get("category") or "General").strip() or "General"
    agent_type = normalized_choice(
        classification.get("agentType"),
        AGENT_TYPES,
        "General",
    )
    priority = normalized_choice(classification.get("priority"), PRIORITIES, "medium")
    sub_category = str(classification.get("subCategory") or "general_inquiry")

    security_keywords = ["phishing", "breach", "malware", "hacked", "suspicious", "incident"]
    escalation_keywords = ["urgent", "critical", "cannot work", "blocked", "down", "immediately"]
    needs_escalation = priority in {"high", "critical"} or category == "Security" or any(
        keyword in text for keyword in security_keywords + escalation_keywords
    )

    if category == "Security" or any(keyword in text for keyword in security_keywords):
        handoff_reason = (
            "The coordinator routed this to the Security specialist because the request "
            "appears to involve a security incident or suspicious activity."
        )
    elif priority == "critical":
        handoff_reason = (
            "The coordinator flagged this as critical and assigned the specialist to "
            "own the response while keeping the escalation path open."
        )
    elif needs_escalation:
        handoff_reason = (
            "The coordinator marked this as urgent and asked the specialist to provide "
            "immediate next steps and a ticket recommendation."
        )
    else:
        handoff_reason = (
            "The coordinator routed this to the specialist for a focused response and "
            "documented follow-up if the issue remains unresolved."
        )

    participants = ["Coordinator", agent_type, "Synthesizer"]
    if agent_type == "General":
        participants = ["Coordinator", "General", "Synthesizer"]

    memory_summary = build_conversation_memory(history)

    return {
        "coordinator": "Coordinator",
        "specialist": agent_type,
        "participants": participants,
        "category": category,
        "subCategory": sub_category,
        "priority": priority,
        "needs_escalation": needs_escalation,
        "handoff_reason": handoff_reason,
        "history_length": len(history or []),
        "memory_summary": memory_summary,
    }


def get_llm(temperature: float = 0.1, num_predict: int = 700) -> ChatOllama:
    options: dict[str, Any] = {
        "model": DEFAULT_MODEL,
        "temperature": temperature,
        "num_ctx": 4096,
        "num_predict": num_predict,
        "keep_alive": os.getenv("OLLAMA_KEEP_ALIVE", "10m"),
    }
    if OLLAMA_BASE_URL:
        options["base_url"] = OLLAMA_BASE_URL
    return ChatOllama(**options)


def extract_json(text: str) -> dict[str, Any]:
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError("No JSON object found in model response")
    return json.loads(match.group(0))


def normalized_choice(value: str | None, choices: list[str], default: str) -> str:
    if not value:
        return default
    for choice in choices:
        if value.lower() == choice.lower():
            return choice
    return default


def fallback_classification(message: str) -> dict[str, Any]:
    text = message.lower()
    category = "General"
    agent_type = "General"
    sub_category = "general_inquiry"
    priority = "medium"
    sentiment = "neutral"
    actions = ["Acknowledge the employee", "Collect missing details", "Create a ticket if unresolved"]

    if any(word in text for word in ["password", "vpn", "wifi", "laptop", "software", "account", "login"]):
        category = "IT"
        agent_type = "IT"
        sub_category = "it_support"
        actions = ["Verify employee identity", "Collect error messages", "Try basic troubleshooting"]
    elif any(word in text for word in ["leave", "policy", "benefit", "onboarding", "hr"]):
        category = "HR"
        agent_type = "HR"
        sub_category = "hr_request"
    elif any(word in text for word in ["salary", "payroll", "reimbursement", "expense", "tax"]):
        category = "Payroll"
        agent_type = "Finance"
        sub_category = "payroll_query"
    elif any(word in text for word in ["phishing", "breach", "malware", "hacked", "security"]):
        category = "Security"
        agent_type = "Security"
        sub_category = "security_incident"
        priority = "high"
        actions = ["Do not click suspicious links", "Preserve evidence", "Escalate to Security"]

    if any(word in text for word in ["urgent", "critical", "cannot work", "blocked", "down"]):
        priority = "high"
    if any(word in text for word in ["breach", "hacked", "data leak"]):
        priority = "critical"
    if any(word in text for word in ["angry", "frustrated", "terrible", "useless", "never works", "awful"]):
        sentiment = "frustrated"
        priority = "high" if priority != "critical" else "critical"
    elif any(word in text for word in ["bad", "issue", "problem", "broken", "not working"]):
        sentiment = "negative"

    return {
        "category": category,
        "subCategory": sub_category,
        "priority": priority,
        "sentiment": sentiment,
        "agentType": agent_type,
        "confidence": 0.62,
        "suggestedActions": actions,
        "source": "fallback_rules",
    }


def classify_ticket(message: str) -> dict[str, Any]:
    if FAST_MODE:
        data = fallback_classification(message)
        data["source"] = "fast_rules"
        return data

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You classify employee helpdesk messages.

Return ONLY valid JSON with this exact shape:
{
  "category": "IT | HR | Payroll | Security | General",
  "subCategory": "short_snake_case_label",
  "priority": "low | medium | high | critical",
  "sentiment": "positive | neutral | negative | frustrated",
  "agentType": "IT | HR | Security | Finance | General",
  "confidence": 0.0,
  "suggestedActions": ["action 1", "action 2"]
}

Use Security for phishing, breach, malware, suspicious access, and data-loss issues.
Use Payroll for salary, tax, reimbursement, and paycheck issues.""",
            ),
            ("human", "{message}"),
        ]
    )

    try:
        result = (prompt | get_llm(num_predict=450) | StrOutputParser()).invoke({"message": message})
        data = extract_json(result)
    except Exception as exc:
        data = fallback_classification(message)
        data["modelWarning"] = str(exc)
        return data

    data["category"] = normalized_choice(data.get("category"), CATEGORIES, "General")
    data["priority"] = normalized_choice(data.get("priority"), PRIORITIES, "medium")
    data["sentiment"] = normalized_choice(data.get("sentiment"), SENTIMENTS, "neutral")
    data["agentType"] = normalized_choice(data.get("agentType"), AGENT_TYPES, "General")
    data["subCategory"] = str(data.get("subCategory") or "general_inquiry")

    try:
        data["confidence"] = max(0.0, min(float(data.get("confidence", 0.7)), 1.0))
    except (TypeError, ValueError):
        data["confidence"] = 0.7

    if not isinstance(data.get("suggestedActions"), list):
        data["suggestedActions"] = []
    data["source"] = "ollama"
    return data


def make_ticket_title(message: str) -> str:
    compact = " ".join(message.split())
    if not compact:
        return "Support request"
    sentence = re.split(r"[.!?]", compact)[0]
    return sentence[:80] or "Support request"


def format_history(history: list[dict[str, Any]], max_messages: int = 8) -> str:
    recent = history[-max_messages:]
    return "\n".join(f"{item['role']}: {item['content']}" for item in recent)


def build_knowledge_query(
    message: str,
    classification: dict[str, Any],
    history: list[dict[str, Any]],
) -> str:
    query_parts = [
        message,
        str(classification.get("category", "")),
        str(classification.get("subCategory", "")),
        str(classification.get("agentType", "")),
        str(classification.get("priority", "")),
        " ".join(str(action) for action in classification.get("suggestedActions", [])[:3]),
    ]

    for item in history[-3:]:
        if item.get("role") == "user":
            query_parts.append(str(item.get("content", "")))

    return " ".join(part.strip() for part in query_parts if part and part.strip())


def build_knowledge_queries(
    message: str,
    classification: dict[str, Any],
    history: list[dict[str, Any]],
) -> list[str]:
    base_query = build_knowledge_query(message, classification, history)
    category = str(classification.get("category", "")).strip()
    sub_category = str(classification.get("subCategory", "")).replace("_", " ").strip()
    agent_type = str(classification.get("agentType", "")).strip()
    priority = str(classification.get("priority", "")).strip()
    actions = " ".join(str(action) for action in classification.get("suggestedActions", [])[:3])
    recent_user_messages = " ".join(
        str(item.get("content", ""))
        for item in history[-4:]
        if item.get("role") == "user"
    )

    candidates = [
        base_query,
        f"{message} {sub_category} {category}",
        f"{category} {agent_type} {priority} {actions}",
        f"{sub_category} troubleshooting process escalation",
        recent_user_messages,
    ]

    queries: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        query = " ".join(candidate.split())
        key = query.lower()
        if len(query) < 3 or key in seen:
            continue
        seen.add(key)
        queries.append(query)

    return queries[:5]


def format_knowledge_queries(queries: list[str]) -> str:
    return "\n".join(f"{index}. {query}" for index, query in enumerate(queries, start=1))


def extract_final_agent_text(agent_result: dict[str, Any]) -> str:
    messages = agent_result.get("messages", []) if isinstance(agent_result, dict) else []
    for message in reversed(messages):
        class_name = message.__class__.__name__
        if class_name in {"ToolMessage", "HumanMessage", "SystemMessage"}:
            continue
        if isinstance(message, dict) and message.get("role") not in {"assistant", "ai"}:
            continue

        content = getattr(message, "content", None)
        if content is None and isinstance(message, dict):
            content = message.get("content")

        if isinstance(content, str) and content.strip():
            return content.strip()

        if isinstance(content, list):
            text_parts = []
            for item in content:
                if isinstance(item, str):
                    text_parts.append(item)
                elif isinstance(item, dict) and item.get("text"):
                    text_parts.append(str(item["text"]))
            if text_parts:
                return "\n".join(text_parts).strip()

    raise ValueError("The LangChain agent did not return a final text response.")


def react_helpdesk_answer(
    agent_type: str,
    message: str,
    history: list[dict[str, Any]],
    kb_documents: list[dict[str, Any]],
    classification: dict[str, Any] | None = None,
    knowledge_query: str | None = None,
) -> str:
    agent_type = normalized_choice(agent_type, AGENT_TYPES, "General")
    classification = classification or {}
    knowledge_query = knowledge_query or build_knowledge_query(message, classification, history)
    system_prompt = (
        AGENT_SYSTEM_PROMPTS[agent_type]
        + "\n\nYou are a LangChain ReAct-style helpdesk agent working with a KB scout. "
        + LANGUAGE_MATCH_INSTRUCTION
        + " "
        + "The KB scout has already retrieved likely relevant articles, and you can also "
        + "call the knowledge_base_search tool for follow-up searches. Use the scout "
        + "evidence first, call the tool if the answer needs confirmation or a better "
        + "match, then write the final answer directly. Sound warm, calm, and natural, like "
        + "a capable human support agent chatting with a colleague. Reply in plain prose, "
        + "usually one short paragraph. Do not use bullets, numbering, headings, labels, "
        + "templates, or Markdown formatting unless the employee explicitly asks for a list. "
        + "Answer the actual question directly; avoid canned openings and repeated "
        + "acknowledgements. Ask at most one concise follow-up question, choosing only the "
        + "most important missing detail; never bundle questions. Mention a useful source "
        + "naturally, decide whether another targeted knowledge search is needed. "
        + "Do not copy a whole document verbatim. Keep internal reasoning private. Never invent "
        + "company policy."
    )

    user_prompt = f"""Conversation history:
{format_history(history)}

AI triage:
Category: {classification.get("category", "General")}
Sub-category: {classification.get("subCategory", "general_inquiry")}
Priority: {classification.get("priority", "medium")}
Sentiment: {classification.get("sentiment", "neutral")}
Confidence: {classification.get("confidence", 0)}

KB scout search queries:
{knowledge_query}

KB scout evidence pack:
{format_kb_context(kb_documents)}

Employee message:
{message}

{LANGUAGE_MATCH_INSTRUCTION}

Write a concise, natural reply directly to the employee, like a normal helpful chat. Answer their actual question directly, give the most useful next action, and account for steps they already tried. Use plain prose in one short paragraph. Do not use bullets, numbering, headings, labels, templates, or Markdown unless the employee explicitly asks for a list. Avoid canned greetings and repeated acknowledgements. Ask at most ONE follow-up question, only if needed to proceed; choose the single most important missing detail. Never bundle questions. Mention a relevant source naturally when helpful. Be careful with security, payroll, HR, identity, and access issues, and recommend escalation only when appropriate. Do not claim a ticket was created."""

    agent = create_agent(
        model=get_llm(temperature=0.2, num_predict=1100),
        tools=[knowledge_base_search],
        system_prompt=system_prompt,
    )
    result = agent.invoke({"messages": [{"role": "user", "content": user_prompt}]})
    return extract_final_agent_text(result)


def fallback_helpdesk_answer(
    agent_type: str,
    message: str,
    history: list[dict[str, Any]],
    kb_documents: list[dict[str, Any]],
    classification: dict[str, Any] | None = None,
) -> str:
    classification = classification or {}
    recent_text = " ".join(
        str(item.get("content", ""))
        for item in history[-6:]
        if item.get("role") == "user"
    ).lower()

    actions = [
        str(action).strip()
        for action in classification.get("suggestedActions", [])
        if isinstance(action, str) and str(action).strip()
    ]
    remaining_actions = [
        action
        for action in actions
        if not any(
            keyword in recent_text
            for keyword in (
                action.lower(),
                action.lower().replace("restart", "restarted"),
                action.lower().replace("check", "checked"),
            )
        )
    ]

    evidence = kb_documents[0] if kb_documents else {}
    source = evidence.get("title") or evidence.get("source")
    content = str(evidence.get("content", "")).strip()

    if remaining_actions:
        next_step = remaining_actions[0]
    else:
        next_step = "collect the exact error code or message"

    reply = f"{next_step}."
    if content:
        reply += f" The relevant guidance is in {source}." if source else f" The relevant guidance is: {content}"
    return reply


def prompt_helpdesk_answer(
    agent_type: str,
    message: str,
    history: list[dict[str, Any]],
    kb_documents: list[dict[str, Any]],
    classification: dict[str, Any] | None = None,
) -> str:
    agent_type = normalized_choice(agent_type, AGENT_TYPES, "General")
    classification = classification or {}
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                AGENT_SYSTEM_PROMPTS[agent_type]
                + " "
                + LANGUAGE_MATCH_INSTRUCTION
                + " You are replying directly to an employee in a normal chat. Sound warm, "
                + "calm, and natural, like a capable human support agent. Use the "
                + "retrieved knowledge base context as evidence, combine it with the AI "
                + "triage, and produce the best practical answer. If the knowledge base "
                + "does not contain an exact answer, say what is known and what should be "
                + "confirmed instead of inventing policy. Ask at most ONE concise follow-up "
                + "question, choosing only the most important missing detail; never bundle "
                + "questions or ask a checklist. Reply in one short paragraph of plain prose. "
                + "Do not use bullets, numbered lists, headings, labels, templates, or Markdown "
                + "unless the employee asks for a list. Avoid canned acknowledgements and "
                + "internal triage language. Mention a useful source naturally, and do not "
                + "claim a ticket was created.",
            ),
            (
                "human",
                """Conversation history:
{history}

AI triage:
Category: {category}
Sub-category: {sub_category}
Priority: {priority}
Sentiment: {sentiment}
Confidence: {confidence}

Relevant knowledge base:
{kb_context}

Employee message:
{message}

{language_instruction}

Reply directly to the employee as if this were an ordinary helpful conversation. Answer the exact question and sound warm, concise, and natural. Write one short paragraph in plain prose. Do not use bullet points, numbered lists, headings, labels, templates, or Markdown unless the employee explicitly asks for a list. Do not start with a canned greeting or repeat their issue back to them. Ask at most ONE follow-up question, and only when needed to continue; never bundle questions or ask for a checklist. Mention the relevant knowledge source naturally if useful. Never claim a ticket was created; recommend creating one only if unresolved or escalation is appropriate.""",
            ),
        ]
    )

    try:
        return (
            prompt
            | get_llm(
                temperature=0.2,
                num_predict=500 if FAST_MODE else 900,
            )
            | StrOutputParser()
        ).invoke(
            {
                "history": format_history(history),
                "kb_context": format_kb_context(kb_documents),
                "message": message,
                "language_instruction": LANGUAGE_MATCH_INSTRUCTION,
                "category": classification.get("category", "General"),
                "sub_category": classification.get("subCategory", "general_inquiry"),
                "priority": classification.get("priority", "medium"),
                "sentiment": classification.get("sentiment", "neutral"),
                "confidence": classification.get("confidence", 0),
            }
        )
    except Exception as exc:
        LOGGER.warning("Ollama support response unavailable; using local guidance: %s", exc)
        local_reply = fallback_helpdesk_answer(
            agent_type,
            message,
            history,
            kb_documents,
            classification=classification,
        )
        return f"The AI service is temporarily unavailable. {local_reply}"


def synthesize_multi_agent_response(
    plan: dict[str, Any],
    message: str,
    specialist_reply: str,
    kb_documents: list[dict[str, Any]],
    classification: dict[str, Any] | None = None,
) -> str:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are the synthesizer agent in a multi-agent helpdesk workflow. "
                + LANGUAGE_MATCH_INSTRUCTION
                + " "
                "Combine the coordinator plan, specialist answer, and KB evidence into one "
                "concise employee-facing chat reply. Sound warm and natural, not like a report. "
                "Use one short paragraph of plain prose. Do not use bullets, numbering, "
                "headings, labels, templates, or Markdown unless the employee asked for a list. "
                "Answer directly, avoid canned openings, and ask at most one follow-up question, "
                "never a bundle. Keep the final answer practical and clear.",
            ),
            (
                "human",
                """Coordinator plan:
{plan}
Conversation memory:
{memory_summary}
Employee message:
{message}

Specialist response:
{specialist_reply}

Knowledge base evidence:
{kb_context}

{language_instruction}

Return only the final employee-facing chat reply in a short paragraph of plain prose. Do not repeat generic acknowledgements or expose the coordinator plan. Answer directly, include the most useful next action and a relevant source naturally when available. No bullet points, numbered lists, headings, labels, or Markdown unless the employee explicitly asked for a list. Ask at most one follow-up question. Do not imply a ticket has been created.""",
            ),
        ]
    )

    try:
        return (
            prompt
            | get_llm(temperature=0.2, num_predict=800)
            | StrOutputParser()
        ).invoke(
            {
                "plan": json.dumps(plan, indent=2),
                "memory_summary": plan.get("memory_summary", "No prior conversation context."),
                "message": message,
                "specialist_reply": specialist_reply,
                "kb_context": format_kb_context(kb_documents),
                "language_instruction": LANGUAGE_MATCH_INSTRUCTION,
            }
        )
    except Exception:
        return specialist_reply


def answer_support_message(
    agent_type: str,
    message: str,
    history: list[dict[str, Any]],
    kb_documents: list[dict[str, Any]],
    classification: dict[str, Any] | None = None,
    knowledge_query: str | None = None,
    plan: dict[str, Any] | None = None,
) -> str:
    plan = plan or build_multi_agent_plan(message, classification, history)
    specialist_agent = plan["specialist"]

    if FAST_MODE:
        specialist_reply = prompt_helpdesk_answer(
            specialist_agent,
            message,
            history,
            kb_documents,
            classification=classification,
        )
    elif USE_REACT_AGENT:
        try:
            specialist_reply = react_helpdesk_answer(
                specialist_agent,
                message,
                history,
                kb_documents,
                classification=classification,
                knowledge_query=knowledge_query,
            )
        except Exception:
            specialist_reply = prompt_helpdesk_answer(
                specialist_agent,
                message,
                history,
                kb_documents,
                classification=classification,
            )
    else:
        specialist_reply = prompt_helpdesk_answer(
            specialist_agent,
            message,
            history,
            kb_documents,
            classification=classification,
        )

    if not specialist_reply.strip():
        specialist_reply = "I have routed this request to the appropriate specialist."

    if FAST_MODE:
        final_reply = specialist_reply
    else:
        final_reply = synthesize_multi_agent_response(
            plan,
            message,
            specialist_reply,
            kb_documents,
            classification=classification,
        )

    if plan["needs_escalation"]:
        escalation_note = (
            f"I recommend contacting {specialist_agent} support for prompt follow-up."
        )
        return f"{final_reply}\n\n{escalation_note}"

    return final_reply


def suggest_ticket_actions(ticket: dict[str, Any], kb_documents: list[dict[str, Any]]) -> str:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpdesk lead. Create a concise action plan for a support ticket.",
            ),
            (
                "human",
                """Ticket:
Title: {title}
Description: {description}
Category: {category}
Priority: {priority}
Sentiment: {sentiment}

Relevant knowledge base:
{kb_context}

Return a short plan with owner, next action, escalation need, and response draft.""",
            ),
        ]
    )

    try:
        return (prompt | get_llm(temperature=0.2, num_predict=650) | StrOutputParser()).invoke(
            {
                "title": ticket.get("title"),
                "description": ticket.get("description"),
                "category": ticket.get("category"),
                "priority": ticket.get("priority"),
                "sentiment": ticket.get("sentiment"),
                "kb_context": format_kb_context(kb_documents),
            }
        )
    except Exception as exc:
        LOGGER.warning("Ollama action-plan generation unavailable; using local guidance: %s", exc)
        category = str(ticket.get("category") or "General")
        priority = str(ticket.get("priority") or "medium")
        owner_by_category = {
            "IT": "IT Support",
            "HR": "HR Support",
            "Payroll": "Finance / Payroll",
            "Security": "Security Support",
            "General": "Helpdesk",
        }
        owner = owner_by_category.get(category, "Helpdesk")
        must_escalate = category == "Security" or priority in {"high", "critical"}
        actions_by_category = {
            "IT": ["Confirm the affected device or service", "Collect the exact error message"],
            "HR": ["Confirm the relevant policy or request type", "Route private details to HR"],
            "Payroll": ["Confirm the pay period", "Route account-specific details to Payroll"],
            "Security": ["Preserve available evidence", "Escalate to Security promptly"],
            "General": ["Confirm the affected service", "Collect any error and recent changes"],
        }
        agent_by_category = {
            "IT": "IT",
            "HR": "HR",
            "Payroll": "Finance",
            "Security": "Security",
            "General": "General",
        }
        next_action = actions_by_category.get(category, actions_by_category["General"])[0]
        draft = fallback_helpdesk_answer(
            agent_by_category.get(category, "General"),
            str(ticket.get("description") or ticket.get("title") or "Support request"),
            [],
            kb_documents,
            classification={"suggestedActions": actions_by_category.get(category, actions_by_category["General"])},
        )
        return (
            "AI-generated planning is unavailable; this plan uses local helpdesk rules.\n"
            f"Owner: {owner}\n"
            f"Next action: {next_action}\n"
            f"Escalation: {'Yes, follow the priority path promptly.' if must_escalate else 'Not indicated yet.'}\n"
            f"Response draft: {draft}"
        )
