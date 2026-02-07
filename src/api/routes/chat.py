"""Chat endpoint — RAG chatbot via REST and WebSocket."""

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from src.api.schemas import ChatRequest, ChatResponse
from src.api.main import get_models
from src.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.post("", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Send message to RAG chatbot. Retrieves policy docs and generates answer."""
    chatbot = get_models().get("chatbot")
    if not chatbot:
        return ChatResponse(answer="Chatbot not initialized. Run setup_vector_db.py first.",
                            sources=[], tokens_used=0, mode=req.mode.value)

    ctx = {"claim_id": req.claim_id} if req.claim_id else None
    result = chatbot.chat(query=req.message, mode=req.mode.value, claim_ctx=ctx)
    return ChatResponse(**result)


@router.websocket("/ws")
async def ws_chat(ws: WebSocket):
    await ws.accept()
    chatbot = get_models().get("chatbot")
    try:
        while True:
            data = await ws.receive_json()
            if chatbot:
                r = chatbot.chat(data.get("message", ""), data.get("mode", "agent"))
                await ws.send_json({"answer": r["answer"], "sources": r["sources"]})
            else:
                await ws.send_json({"error": "Chatbot not initialized"})
    except WebSocketDisconnect:
        logger.info("WebSocket closed")
