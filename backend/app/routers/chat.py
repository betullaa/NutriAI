from fastapi import APIRouter

from app.models.schemas import ChatRequest, ChatResponse
from app.services.chat_assistant import get_chat_response

router = APIRouter()


@router.post("/send", response_model=ChatResponse)
async def send_message(request: ChatRequest):
    """
    Beslenme asistanına mesaj gönderir.

    İskelet endpoint — gerçek AI entegrasyonu sonraki aşamada eklenecek.
    """
    history_dicts = [msg.model_dump() for msg in request.history]
    reply = await get_chat_response(request.message, history_dicts)
    return ChatResponse(reply=reply)
