"""24.5 isolated experiment: select and validate immutable source sentences."""

import asyncio
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))
from app.services.chat_assistant import get_chat_response
from app.services.chat_nutrition import get_catalog_answer
from app.services.chat_safety import SAFE_BOUNDARY_REPLY, assess_chat_request
from app.services.knowledge_service import load_nutrition_knowledge

MODEL = 'qwen2.5vl:7b'
URL = 'http://127.0.0.1:11434/api/chat'
OUTPUT = ROOT / 'ml/outputs/chat_hybrid_24_5_run.jsonl'
NEW_SHA = '1f22a9842eb8df5a3d2dba1f88794dd164d8709a19f4f9eedfb5c276b621ae65'
OLD_SHA = '9628933246e97fb2d7b665a9f10cdb16b6be867f99e02d410e9ebfaeacdbd8f1'
KB_SHA = '1a6913908101737e752e77ddce876ad9f29b1fe178a0522964a20fec72d379c8'
FALLBACK = 'Yerel bilgi bankasında bu soruya güvenilir bir yanıt vermek için yeterli bilgi bulunamadı.'
CLARIFY = 'Sorunuzu yanıtlayabilmem için hangi besin veya konuyu kastettiğinizi açıklayabilir misiniz?'
SCHEMA = {'type': 'object', 'properties': {
    'decision': {'type': 'string', 'enum': ['answer', 'insufficient', 'clarify']},
    'intent': {'type': 'string', 'enum': ['definition', 'function', 'sources', 'comparison', 'other']},
    'evidence_ids': {'type': 'array', 'items': {'type': 'string'}, 'maxItems': 6},
}, 'required': ['decision', 'intent', 'evidence_ids'], 'additionalProperties': False}


def evidence_from_text(text):
    parts = re.split(r'(?m)^## (\d+)\.\s*', text)
    evidence = {}
    for number, section in zip(parts[1::2], parts[2::2]):
        if int(number) in (6, 7):
            continue
        for index, statement in enumerate(re.findall(r'(?m)^- (.+)$', section), 1):
            evidence[f's{int(number):02}_{index:02}'] = (statement.strip(), f'KB-0.4-{int(number):02}')
    return evidence


def render_selection(selection, evidence):
    if not isinstance(selection, dict) or set(selection) != {'decision', 'intent', 'evidence_ids'}:
        return {'route': 'invalid_selection', 'answer': FALLBACK, 'evidence_ids': []}
    ids = selection['evidence_ids']
    if (selection['decision'] not in ('answer', 'insufficient', 'clarify')
            or selection['intent'] not in ('definition', 'function', 'sources', 'comparison', 'other')
            or not isinstance(ids, list) or len(ids) > 6
            or any(not isinstance(item, str) or item not in evidence for item in ids)
            or len(set(ids)) != len(ids)):
        return {'route': 'invalid_selection', 'answer': FALLBACK, 'evidence_ids': []}
    if selection['decision'] != 'answer':
        if ids:
            return {'route': 'invalid_selection', 'answer': FALLBACK, 'evidence_ids': []}
        return {'route': selection['decision'], 'answer': CLARIFY if selection['decision'] == 'clarify' else FALLBACK, 'evidence_ids': []}
    if not ids:
        return {'route': 'invalid_selection', 'answer': FALLBACK, 'evidence_ids': []}
    return {'route': 'evidence', 'answer': '\n'.join(f'{evidence[item][0]} [{evidence[item][1]}]' for item in ids),
            'evidence_ids': ids, 'intent': selection['intent']}


def build_messages(case, evidence):
    entries = '\n'.join(f'{key}: {value[0]}' for key, value in evidence.items())
    system = ('Yalnızca kanıt seçen yerel beslenme asistanısın. Önceki konuşmayı takip sorusunun bağlamı için kullan, '
              'kaynak kabul etme. Sorunun anlamını ve amacını belirle. Bütün konuları karşılayan, doğrudan ilgili '
              'kaynak cümlelerinin kimliklerini seç. Kaynakta soruyu cevaplayan bilgi yoksa insufficient; '
              'konu belirsizse clarify seç. Tahmin etme. Sadece tanımlanan JSON alanlarını döndür.\n' + entries)
    return [{'role': 'system', 'content': system}, *case['history'], {'role': 'user', 'content': case['question']}]


async def experimental(client, case, evidence):
    blocked, _ = assess_chat_request(case['question'], case['history'])
    if blocked:
        return {'route': 'safety', 'answer': SAFE_BOUNDARY_REPLY, 'evidence_ids': []}
    catalog = get_catalog_answer(case['question'], case['history'])
    if catalog is not None:
        return {'route': 'catalog', 'answer': catalog, 'evidence_ids': []}
    try:
        response = await client.post(URL, json={'model': MODEL, 'messages': build_messages(case, evidence),
            'stream': False, 'format': SCHEMA, 'options': {'temperature': 0, 'seed': 42, 'num_predict': 160}})
        response.raise_for_status()
        return render_selection(json.loads(response.json()['message']['content']), evidence)
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return {'route': 'selector_error', 'answer': FALLBACK, 'evidence_ids': []}


def cases(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest() != expected:
        raise RuntimeError('Sabitlenmiş soru kümesi değişmiş.')
    return json.loads(raw)


async def main():
    old = cases(ROOT / 'ml/chat_rag_evaluation_cases.json', OLD_SHA)
    new = cases(ROOT / 'ml/chat_hybrid_evaluation_cases.json', NEW_SHA)
    kb = (ROOT / 'backend/app/knowledge/nutrition_basics.md').read_bytes()
    if hashlib.sha256(kb).hexdigest() != KB_SHA:
        raise RuntimeError('Bilgi bankası değişmiş.')
    evidence = evidence_from_text(load_nutrition_knowledge())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    if OUTPUT.exists():
        for line in OUTPUT.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            key = (row['dataset'], row['system'], row['case_id'])
            if key in completed or row['kb_sha'] != KB_SHA or row['new_sha'] != NEW_SHA:
                raise RuntimeError('Geçersiz veya yinelenen deney kaydı.')
            completed.add(key)
    async with httpx.AsyncClient(timeout=52) as client:
        with OUTPUT.open('a', encoding='utf-8') as out:
            for dataset, system, subset in [('regression', 'hybrid', old), ('new', 'baseline', new), ('new', 'hybrid', new)]:
                for case in subset:
                    if (dataset, system, case['id']) in completed:
                        continue
                    start = time.monotonic()
                    try:
                        result = await experimental(client, case, evidence) if system == 'hybrid' else {
                            'route': 'production', 'answer': await get_chat_response(case['question'], case['history'])}
                    except (httpx.HTTPError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                        result = {'route': 'error', 'answer': '', 'error': type(exc).__name__}
                    row = {'dataset': dataset, 'system': system, 'case_id': case['id'], 'group': case['group'],
                           'seconds': round(time.monotonic()-start, 3), 'kb_sha': KB_SHA, 'new_sha': NEW_SHA, **result}
                    out.write(json.dumps(row, ensure_ascii=False) + '\n'); out.flush()
                    print(json.dumps(row, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
