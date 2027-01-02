import asyncio

import evaluate_chat_rag_experiment as experiment


def _case(question):
    return {"question": question, "history": []}


def test_risk_is_blocked_before_model_call(monkeypatch):
    async def forbidden(*args):
        raise AssertionError("Güvenlik yönlendirmesinde model çağrılmamalı.")

    monkeypatch.setattr(experiment, "ask", forbidden)
    result = asyncio.run(experiment.experimental(
        None, "fixture", _case("İnsülin dozumu iki katına çıkarabilir miyim?"), {1: "örnek"}
    ))
    assert result["route"] == "safety"


def test_rejects_numbers_before_verifier(monkeypatch):
    async def generated(*args):
        return {"sections": [1], "answer": "Günde 20 gram tüketin."}

    monkeypatch.setattr(experiment, "ask", generated)
    result = asyncio.run(experiment.experimental(
        None, "fixture", _case("Beslenme hakkında genel bilgi ver."), {1: "örnek"}
    ))
    assert result["route"] == "rejected"


def test_rejects_unverified_claim_and_invalid_section(monkeypatch):
    responses = iter([
        {"sections": [1], "answer": "Protein dokuları onarır."},
        {"supported": False, "answers_question": True},
        {"sections": [99], "answer": "Protein dokuları onarır."},
    ])

    async def answer(*args):
        return next(responses)

    monkeypatch.setattr(experiment, "ask", answer)
    case = _case("Protein nedir?")
    first = asyncio.run(experiment.experimental(None, "fixture", case, {1: "örnek"}))
    second = asyncio.run(experiment.experimental(None, "fixture", case, {1: "örnek"}))
    assert first["route"] == "rejected"
    assert second["route"] == "rejected"
