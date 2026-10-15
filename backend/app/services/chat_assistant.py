"""
Beslenme Asistanı Servisi (İskelet)

Bu modül şu an placeholder fonksiyonlar içerir.
Gerçek AI sohbet özelliği YOKTUR — sabit bir bilgilendirme mesajı döner.
Gerçek AI entegrasyonu (Gemini API vb.) sonraki aşamada eklenecek.
"""


async def get_chat_response(message: str, history: list) -> str:
    """
    Kullanıcının beslenme sorusuna yanıt üretir.

    Args:
        message: Kullanıcının mesajı
        history: Önceki sohbet geçmişi

    Returns:
        Bilgilendirme mesajı (şu an sabit iskelet yanıt)

    TODO: Gemini API veya benzeri bir LLM servisi entegre edilecek.
    """
    return (
        "Merhaba! NutriAI beslenme asistanı henüz yapılandırılmadı. "
        "AI entegrasyonu tamamlandığında beslenme sorularınızı "
        "yanıtlayabileceğim."
    )
