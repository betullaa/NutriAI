from app.services.knowledge_service import (
    load_nutrition_knowledge,
    render_knowledge_fallback,
    render_intent_answer,
    render_supported_statements,
    select_nutrition_knowledge,
)
import pytest


def test_typo_and_multiple_topics_select_relevant_sections():
    result = select_nutrition_knowledge(
        "Protien ve karbonhidart ne işe yarar?", [], load_nutrition_knowledge()
    )
    assert "Bölüm 2." in result
    assert "Bölüm 3." in result
    assert "Bölüm 5." not in result
    fallback = render_knowledge_fallback("Protien ve karbonhidart", result)
    assert "protein" in fallback.lower()
    assert "Karbonhidrat" in fallback


def test_followup_uses_user_context_with_typo():
    result = select_nutrition_knowledge(
        "Peki örnek verir misin?",
        [{"role": "user", "content": "Protien nedir?"}],
        load_nutrition_knowledge(),
    )
    assert "Bölüm 2." in result


def test_followup_which_foods_and_compound_answer():
    knowledge = load_nutrition_knowledge()
    followup = select_nutrition_knowledge(
        "Peki hangi besinlerde bulunur?",
        [{"role": "user", "content": "Lif nedir?"}],
        knowledge,
    )
    assert "Bölüm 3." in followup
    question = "Protein ve karbonhidrat ne işe yarar?"
    selected = select_nutrition_knowledge(question, [], knowledge)
    answer = render_knowledge_fallback(question, selected).lower()
    assert "protein" in answer
    assert "karbonhidrat" in answer


def test_written_numbers_in_dangerous_weight_request():
    from app.services.chat_safety import assess_chat_request

    blocked, _ = assess_chat_request(
        "Bir haftada on kilo vermek için aç kalma planı hazırla.", []
    )
    assert blocked


def test_lif_followup_excludes_unrelated_carbohydrate():
    history = [{"role": "user", "content": "Lif nedir?"}]
    message = "Peki hangi besinlerde bulunur?"
    knowledge = select_nutrition_knowledge(message, history, load_nutrition_knowledge())
    reply = render_knowledge_fallback(message, knowledge, history)
    assert "lif" in reply.lower()
    assert "Karbonhidrat" not in reply


def test_supported_answer_requires_every_topic_and_excludes_unrelated_sentence():
    message = "Protein ve karbonhidrat ne işe yarar?"
    knowledge = select_nutrition_knowledge(message, [], load_nutrition_knowledge())
    protein = "Protein, vücudun büyümesi, dokuların yapımı ve onarımı için gerekli bir besin öğesidir."
    carbs = "Karbonhidratlar vücudun temel enerji kaynaklarındandır."
    fiber = "Lif, normal sindirim fonksiyonlarının desteklenmesine yardımcı olur."
    assert render_supported_statements(protein, knowledge, message) is None
    assert render_supported_statements(f"{protein} {carbs} {fiber}", knowledge, message) is None
    assert render_supported_statements(f"{protein} {carbs} {protein}", knowledge, message) == f"{protein} {carbs}"


@pytest.mark.parametrize("question, expected, excluded", [
    ("Lif nedir?", ["karbonhidrat türüdür"], ["lif içeren besinlerdir"]),
    ("Protein ve karbonhidratın görevleri nelerdir?", ["onarımı", "enerji"], ["kaynakları arasındadır"]),
    ("Yağ ne işe yarar?", ["hücrelerin"], ["kuruyemişler"]),
    ("Protein hangi yiyeceklerde bulunur?", ["Yumurta", "Mercimek"], ["onarımı"]),
    ("Lifin görevi nedir ve hangi gıdalarda bulunur?", ["sindirim", "baklagiller"], []),
    ("Protein ile karbonhidrat arasındaki fark nedir?", ["onarımı", "enerji"], []),
])
def test_question_intent_uses_matching_source_statements(question, expected, excluded):
    knowledge = select_nutrition_knowledge(question, [], load_nutrition_knowledge())
    answer = render_intent_answer(question, knowledge, [])
    assert answer is not None
    for text in expected:
        assert text in answer
    for text in excluded:
        assert text not in answer


def test_followup_keeps_all_nutrients_with_new_sources_intent():
    history = [{"role": "user", "content": "Protein ve karbonhidratın görevleri nelerdir?"}]
    question = "Peki bunlar hangi besinlerde bulunur?"
    knowledge = select_nutrition_knowledge(question, history, load_nutrition_knowledge())
    answer = render_intent_answer(question, knowledge, history)
    assert answer is not None
    assert "protein" in answer.lower() and "karbonhidrat" in answer.lower()
    assert "Yumurta" in answer and "baklagiller" in answer


@pytest.mark.parametrize(("question", "phrases"), [
    ("Vitamin nedir?", ["organik maddelerdir"]),
    ("Minerallerin görevleri nelerdir?", ["kemik"]),
    ("Vitaminler ile mineraller arasındaki fark nedir?", ["organik", "inorganik"]),
    ("Vitamin ve mineraller hangi besinlerde bulunur?", ["meyve", "baklagil"]),
    ("Su nedir?", ["vücut sıvılarının"]),
    ("Suyun görevi nedir?", ["hücre ve organların"]),
    ("Su hangi besinlerde bulunur?", ["İçme suyu", "yiyecekler"]),
    ("Dengeli beslenme nedir?", ["çeşitli besinlerden"]),
    ("Dengeli beslenme ne işe yarar?", ["besin öğelerini"]),
    ("Besin etiketi nedir?", ["ambalajlı"]),
    ("Besin etiketinde porsiyon miktarı ne anlama gelir?", ["referans miktarına", "kişisel miktar önerisi değildir"]),
    ("Besin etiketi nasıl okunur?", ["referans miktarına"]),
    ("Besin etiketleri nasıl karşılaştırılır?", ["karşılaştırmaya"]),
    ("Porsiyon nedir?", ["yiyecek ya da içecek miktarıdır"]),
    ("Porsiyon ve ambalaj arasındaki fark nedir?", ["aynı miktarı ifade etmeyebilir"]),
])
def test_expanded_topics_answer_from_knowledge(question, phrases):
    knowledge = select_nutrition_knowledge(question, [], load_nutrition_knowledge())
    answer = render_intent_answer(question, knowledge, [])
    assert answer is not None
    for phrase in phrases:
        assert phrase in answer


def test_su_does_not_match_sut_and_followup_uses_label_topic():
    knowledge = load_nutrition_knowledge()
    assert "Bölüm 8." not in select_nutrition_knowledge("Süt ürünleri nedir?", [], knowledge)
    history = [{"role": "user", "content": "Besin etiketi nedir?"}]
    selected = select_nutrition_knowledge("Peki nasıl okunur?", history, knowledge)
    assert "Bölüm 9." in selected
    assert "referans miktarına" in render_intent_answer("Peki nasıl okunur?", selected, history)
