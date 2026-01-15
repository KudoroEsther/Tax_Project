from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Optional
import uuid
from datetime import datetime
import asyncio

from langchain_core.messages import HumanMessage
from agent_logic import agent as graph  # compiled LangGraph

app = FastAPI(title="TaxGPT API")

# ------------------ CORS ------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------ THREAD METADATA ------------------
# Only metadata, NOT message history
threads_db: Dict[str, Dict[str, str]] = {}


# ------------------ MODELS ------------------
class ChatRequest(BaseModel):
    messages: List[Dict[str, str]]
    thread_id: Optional[str] = None


class ChatResponse(BaseModel):
    response: str
    thread_id: str


# ------------------ ROUTES ------------------
@app.get("/")
def health():
    return {"status": "ok", "message": "TaxGPT API running"}


@app.get("/threads")
def list_threads():
    return sorted(
        [{"id": tid, **meta} for tid, meta in threads_db.items()],
        key=lambda x: x["updated_at"],
        reverse=True
    )


@app.delete("/threads/{thread_id}")
def delete_thread(thread_id: str):
    if thread_id not in threads_db:
        raise HTTPException(status_code=404, detail="Thread not found")

    del threads_db[thread_id]
    return {"status": "deleted", "thread_id": thread_id}


# ------------------ CORE CHAT ------------------
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    if not request.messages:
        raise HTTPException(status_code=400, detail="No messages provided")

    last = request.messages[-1]
    if last.get("role") != "user":
        raise HTTPException(status_code=400, detail="Last message must be from user")

    # Thread handling
    thread_id = request.thread_id or str(uuid.uuid4())
    now = datetime.utcnow().isoformat()

    if thread_id not in threads_db:
        threads_db[thread_id] = {
            "title": last["content"][:40],
            "created_at": now,
            "updated_at": now,
        }
    else:
        threads_db[thread_id]["updated_at"] = now

    # Only pass the NEW message
    human_msg = HumanMessage(content=last["content"])
    config = {"configurable": {"thread_id": thread_id}}

    try:
        # IMPORTANT: run blocking graph.invoke off the event loop
        result = await asyncio.to_thread(
            graph.invoke,
            {"messages": [human_msg]},
            config
        )
    except Exception as e:
        print("Graph error:", e)
        raise HTTPException(status_code=500, detail="Agent failed to respond")

    # Extract last assistant message
    messages = result.get("messages", [])
    if not messages:
        raise HTTPException(status_code=500, detail="Empty agent response")

    response_text = messages[-1].content

    return {
        "response": response_text,
        "thread_id": thread_id
    }
