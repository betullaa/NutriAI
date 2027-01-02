from fastapi import APIRouter, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute

from app.chat_limits import CHAT_BODY_MAX_BYTES
from app.models.schemas import ChatRequest, ChatResponse
from app.services.chat_assistant import get_chat_response

class ChatBodyLimitRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()

        async def limited_handler(request: Request):
            received = 0

            async def limited_receive():
                nonlocal received
                event = await request.receive()
                received += len(event.get("body", b""))
                if received > CHAT_BODY_MAX_BYTES:
                    raise HTTPException(413, "Sohbet isteği boyut sınırını aştı.")
                return event

            try:
                return await handle(Request(request.scope, receive=limited_receive))
            except RequestValidationError as error:
                # Validation errors can otherwise echo the conversation.
                detail = [
                    {"loc": item["loc"], "type": item["type"], "msg": item["msg"]}
                    for item in error.errors()
                ]
                raise HTTPException(422, detail=detail) from None

        return limited_handler


router = APIRouter(route_class=ChatBodyLimitRoute)


@router.post("/send", response_model=ChatResponse)
async def send_message(request: ChatRequest):
    """Beslenme asistanına mesaj gönderir."""
    history_dicts = [msg.model_dump() for msg in request.history]
    reply = await get_chat_response(request.message, history_dicts)
    return ChatResponse(reply=reply)
