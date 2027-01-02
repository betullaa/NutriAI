from app.services.knowledge_service import (
    load_nutrition_knowledge,
    render_knowledge_fallback,
    render_supported_statements,
    select_nutrition_knowledge,
)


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
