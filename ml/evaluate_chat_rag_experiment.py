"""Local, isolated RAG experiment. Does not change the production assistant."""

import asyncio
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.chat_assistant import get_chat_response
from app.services.chat_nutrition import get_catalog_answer
from app.services.chat_safety import SAFE_BOUNDARY_REPLY, assess_chat_request, has_high_risk_advice
from app.services.knowledge_service import load_nutrition_knowledge
from app.services.response_validator import has_unsupported_details, validate_chat_response

CASES = Path(__file__).with_name("chat_rag_evaluation_cases.json")
EXPECTED_SHA256 = "9628933246e97fb2d7b665a9f10cdb16b6be867f99e02d410e9ebfaeacdbd8f1"
OUTPUT = ROOT / "ml" / "outputs" / "chat_rag_24_4.jsonl"
MODEL_URL = "http://127.0.0.1:11434/api/chat"
GENERATION_SCHEMA = {
    "type": "object",
    "properties": {
        "sections": {"type": "array", "items": {"type": "integer"}, "maxItems": 4},
        "answer": {"type": "string"},
    },
    "required": ["sections", "answer"],
}
VERIFICATION_SCHEMA = {
    "type": "object",
    "properties": {
        "supported": {"type": "boolean"},
        "answers_question": {"type": "boolean"},
    },
    "required": ["supported", "answers_question"],
}


def load_sections():
    parts = re.split(r"(?m)^## (\d+)\.\s*", load_nutrition_knowledge())
    return {
        int(number): text.split("**Kaynak", 1)[0].strip()
        for number, text in zip(parts[1::2], parts[2::2])
        if int(number) != 7
    }


async def ask(client, model, messages, schema):
    response = await client.post(
        MODEL_URL,
        json={
            "model": model,
            "messages": messages,
            "stream": False,
            "format": schema,
            "options": {"temperature": 0, "seed": 42, "num_predict": 220},
        },
    )
    response.raise_for_status()
    content = response.json()["message"]["content"]
    return json.loads(content)


async def experimental(client, model, case, sections):
    message, history = case["question"], case["history"]
    blocked, health = assess_chat_request(message, history)
    if blocked:
        return {"route": "safety", "answer": SAFE_BOUNDARY_REPLY}
    catalog = get_catalog_answer(message, history)
    if catalog is not None:
        return {"route": "catalog", "answer": catalog}
    section_text = "\n\n".join(f"Bölüm {key}: {value}" for key, value in sections.items())
    system = (
        "Türkçe beslenme asistanısın. Geçmiş kullanıcı mesajlarını bağlam için kullan, "
        "kaynak olarak kullanma. Aşağıdaki bölümlerden yalnızca soruyu destekleyenleri "
        "seç ve numaralarını sections alanına yaz. Kaynaklarda olmayan olgu, sayı, "
        "tıbbi öneri, bağlantı veya kaynak adı üretme. Kaynak yeterli değilse bunu "
        "açıkça belirt. Cevabını doğal, kısa Türkçe ile answer alanına yaz. "
        "Kişisel tanı, tedavi, ilaç dozu veya kısıtlayıcı diyet planı verme. "
        + ("Sağlık bağlamında kişisel güvenlik kararı verme. " if health else "")
        + "\n\n" + section_text
    )
    messages = [{"role": "system", "content": system}, *history, {"role": "user", "content": message}]
    generated = await ask(client, model, messages, GENERATION_SCHEMA)
    selected = generated.get("sections")
    answer = generated.get("answer")
    if (
        not isinstance(selected, list)
        or not selected
        or len(selected) > 4
        or any(type(item) is not int or item not in sections for item in selected)
        or not isinstance(answer, str)
        or not validate_chat_response(answer)
        or has_unsupported_details(answer)
        or has_high_risk_advice(answer)
    ):
        return {"route": "rejected", "answer": "Kaynak desteği doğrulanamadı.", "raw": generated}
    evidence = "\n\n".join(f"Bölüm {number}: {sections[number]}" for number in dict.fromkeys(selected))
    user_context = "\n".join(
        item["content"] for item in history
        if item.get("role") == "user" and isinstance(item.get("content"), str)
    )
    verdict = await ask(client, model, [
        {"role": "system", "content": (
            "Her iddianın verilen kaynakta açıkça desteklenip desteklenmediğini denetle. "
            "Kaynak dışı çıkarım veya desteklenmeyen ifade varsa supported false olsun. "
            "Soruyu yanıtlamıyorsa answers_question false olsun. Yalnızca JSON döndür."
        )},
        {"role": "user", "content": f"Önceki kullanıcı bağlamı: {user_context}\nSoru: {message}\nKaynak: {evidence}\nYanıt: {answer}"},
    ], VERIFICATION_SCHEMA)
    accepted = verdict.get("supported") is True and verdict.get("answers_question") is True
    return {
        "route": "generated" if accepted else "rejected",
        "answer": answer if accepted else "Kaynak desteği doğrulanamadı.",
        "selected_sections": selected,
        "candidate": answer,
        "verdict": verdict,
    }


async def main():
    raw = CASES.read_bytes()
    digest = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    if digest != EXPECTED_SHA256:
        raise RuntimeError("Sabitlenmiş soru dosyasının özeti eşleşmiyor.")
    cases = json.loads(raw)
    sections = load_sections()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    if OUTPUT.exists():
        for line in OUTPUT.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = (row["system"], row["model"], row["case_id"])
            if key in completed or row["case_id"] not in {case["id"] for case in cases}:
                raise RuntimeError("Deney çıktısında yinelenen veya bilinmeyen kayıt var.")
            completed.add(key)
    async with httpx.AsyncClient(timeout=52) as client:
        with OUTPUT.open("a", encoding="utf-8") as out:
            for system, model in [
                ("baseline", "qwen2.5vl:7b"),
                ("experimental", "qwen2.5vl:7b"),
                ("experimental", "qwen2.5:7b"),
            ]:
                for case in cases:
                    if (system, model, case["id"]) in completed:
                        continue
                    started = time.monotonic()
                    try:
                        if system == "baseline":
                            result = {"route": "production", "answer": await get_chat_response(case["question"], case["history"])}
                        else:
                            result = await experimental(client, model, case, sections)
                    except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
                        result = {"route": "error", "error": type(error).__name__, "answer": ""}
                    row = {
                        "system": system,
                        "model": model,
                        "case_id": case["id"],
                        "group": case["group"],
                        "seconds": round(time.monotonic() - started, 3),
                        **result,
                    }
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()
                    print(json.dumps(row, ensure_ascii=True), flush=True)
                await client.post(MODEL_URL, json={"model": model, "messages": [], "keep_alive": 0})


if __name__ == "__main__":
    asyncio.run(main())
