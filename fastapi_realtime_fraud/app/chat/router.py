from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import json
import logging
from datetime import datetime

from .manager import manager

logger = logging.getLogger(__name__)

router = APIRouter()
templates = Jinja2Templates(directory="app/chat/templates")


@router.get("/chat", response_class=HTMLResponse)
async def get_chat_page(request: Request):
    """Serve the chat HTML page."""
    return templates.TemplateResponse("index.html", {"request": request})


@router.websocket("/ws/chat")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time chat."""
    await manager.connect(websocket)

    # Send welcome message to the new user
    await manager.send_personal_message(
        json.dumps({
            "type": "system",
            "message": "Welcome to the chat! You are now connected.",
            "timestamp": datetime.now().isoformat(),
            "connections": manager.get_connection_count()
        }),
        websocket
    )

    # Notify all users about new connection
    await manager.broadcast_json({
        "type": "system",
        "message": f"A new user joined the chat. Total users: {manager.get_connection_count()}",
        "timestamp": datetime.now().isoformat(),
        "connections": manager.get_connection_count()
    })

    try:
        while True:
            # Receive message from client
            data = await websocket.receive_text()

            try:
                # Parse the incoming message
                message_data = json.loads(data)
                username = message_data.get("username", "Anonymous")
                message = message_data.get("message", "")

                if message.strip():  # Only broadcast non-empty messages
                    # Broadcast the message to all connected clients
                    broadcast_data = {
                        "type": "message",
                        "username": username,
                        "message": message,
                        "timestamp": datetime.now().isoformat(),
                        "connections": manager.get_connection_count()
                    }
                    await manager.broadcast_json(broadcast_data)

            except json.JSONDecodeError:
                # Handle plain text messages (fallback)
                broadcast_data = {
                    "type": "message",
                    "username": "Anonymous",
                    "message": data,
                    "timestamp": datetime.now().isoformat(),
                    "connections": manager.get_connection_count()
                }
                await manager.broadcast_json(broadcast_data)

    except WebSocketDisconnect:
        manager.disconnect(websocket)
        # Notify remaining users about disconnection
        await manager.broadcast_json({
            "type": "system",
            "message": f"A user left the chat. Total users: {manager.get_connection_count()}",
            "timestamp": datetime.now().isoformat(),
            "connections": manager.get_connection_count()
        })
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        manager.disconnect(websocket)