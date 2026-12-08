import importlib
import os

import agents
from agents import build_multi_agent_plan
from langchain_core.runnables import RunnableLambda


def test_security_requests_trigger_escalation_plan():
    classification = {
        "agentType": "Security",
        "priority": "critical",
        "category": "Security",
        "subCategory": "security_incident",
    }

    plan = build_multi_agent_plan("A phishing email was clicked and I need help now.", classification)

    assert plan["specialist"] == "Security"
    assert plan["needs_escalation"] is True
    assert "security" in plan["handoff_reason"].lower()
    assert "Coordinator" in plan["participants"]
    assert "Synthesizer" in plan["participants"]


def test_it_requests_use_specialist_without_escalation():
    classification = {
        "agentType": "IT",
        "priority": "medium",
        "category": "IT",
        "subCategory": "it_support",
    }

    plan = build_multi_agent_plan("My VPN stopped working and I need a quick fix.", classification)

    assert plan["specialist"] == "IT"
    assert plan["needs_escalation"] is False
    assert plan["coordinator"] == "Coordinator"
    assert plan["participants"][-1] == "Synthesizer"


def test_plan_uses_conversation_memory():
    classification = {
        "agentType": "IT",
        "priority": "medium",
        "category": "IT",
        "subCategory": "it_support",
    }
    history = [
        {"role": "user", "content": "I already rebooted my laptop twice"},
        {"role": "assistant", "content": "I will help with your VPN issue"},
    ]

    plan = build_multi_agent_plan("My VPN still fails", classification, history)

    assert "rebooted" in plan["memory_summary"].lower()
    assert "vpn" in plan["memory_summary"].lower()


def test_fast_mode_avoids_expensive_classification_llm(monkeypatch):
    monkeypatch.setenv("HELPDESK_FAST_MODE", "1")
    reloaded = importlib.reload(agents)

    def fail_get_llm(*args, **kwargs):
        raise AssertionError("LLM should not be used in fast mode")

    monkeypatch.setattr(reloaded, "get_llm", fail_get_llm)
    result = reloaded.classify_ticket("My VPN stopped working")

    assert result["agentType"] == "IT"
    assert result["priority"] in {"low", "medium", "high", "critical"}


def test_support_reply_matches_employee_language(monkeypatch):
    captured = {}

    def fake_model(prompt_value):
        captured["prompt"] = prompt_value.to_string()
        return "Claro, puedo ayudarte con eso."

    monkeypatch.setattr(agents, "get_llm", lambda **kwargs: RunnableLambda(fake_model))

    reply = agents.prompt_helpdesk_answer(
        "IT",
        "No puedo conectarme a la VPN.",
        [{"role": "user", "content": "No puedo conectarme a la VPN."}],
        [],
        classification={"category": "IT", "priority": "medium"},
    )

    assert reply == "Claro, puedo ayudarte con eso."
    assert "same language as the employee's latest message" in captured["prompt"]
    assert "No puedo conectarme a la VPN." in captured["prompt"]


def test_support_and_ticket_plan_use_safe_local_fallback_when_ollama_is_unavailable(monkeypatch):
    def unavailable_llm(**kwargs):
        raise RuntimeError("simulated private endpoint detail")

    monkeypatch.setattr(agents, "get_llm", unavailable_llm)
    classification = {
        "category": "IT",
        "priority": "medium",
        "suggestedActions": ["Confirm the affected device or service"],
    }

    reply = agents.prompt_helpdesk_answer(
        "IT",
        "My VPN stopped working",
        [],
        [],
        classification=classification,
    )
    assert "temporarily unavailable" in reply
    assert "Confirm the affected device or service" in reply
    assert "simulated private endpoint detail" not in reply

    plan = agents.suggest_ticket_actions(
        {
            "title": "VPN outage",
            "description": "My VPN stopped working",
            "category": "Security",
            "priority": "critical",
        },
        [],
    )
    assert "Owner: Security Support" in plan
    assert "Escalation: Yes" in plan
    assert "simulated private endpoint detail" not in plan
