"""FastAPI web server with SSE streaming for the Groq OmniSearch AI Agent.

Run:
    python app.py
    # Then open http://localhost:8000
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from agent import AVAILABLE_MODELS, DEFAULT_MODEL, GroqSearchAgent, TOOL_SCHEMAS

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
STATIC_INDEX = BASE_DIR / "static" / "index.html"

app = FastAPI(title="Groq OmniSearch AI Agent", version="1.0.0")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=10000)
    history: List[ChatMessage] = Field(default_factory=list)
    model: Optional[str] = None
    api_key: Optional[str] = None
    max_steps: int = Field(default=8, ge=1, le=15)


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_INDEX)


@app.get("/api/config")
def get_config() -> JSONResponse:
    return JSONResponse(
        {
            "has_server_key": bool(os.getenv("GROQ_API_KEY", "").strip()),
            "default_model": DEFAULT_MODEL,
            "models": AVAILABLE_MODELS,
            "tools": [
                {
                    "name": t["function"]["name"],
                    "description": t["function"]["description"],
                }
                for t in TOOL_SCHEMAS
            ],
        }
    )


@app.post("/api/chat")
def chat_stream(req: ChatRequest) -> StreamingResponse:
    api_key = (req.api_key or os.getenv("GROQ_API_KEY", "")).strip()
    agent = GroqSearchAgent(
        api_key=api_key,
        model=req.model or DEFAULT_MODEL,
        max_steps=req.max_steps,
    )
    history_dicts: List[Dict[str, str]] = [
        {"role": m.role, "content": m.content} for m in req.history
    ]

    def event_generator():
        for event in agent.run_stream(req.message, history=history_dicts):
            payload = json.dumps(event, ensure_ascii=False)
            yield f"data: {payload}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok"}


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "127.0.0.1")
    print(f"Starting Groq OmniSearch AI Agent at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, reload=False)

