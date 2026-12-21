import os
from typing import Any
from uuid import uuid4

from fastapi import FastAPI
from pydantic import BaseModel, Field

from bilan import build_bilan_summary
from graph import build_emergency_graph
from schemas import EmergencyNumbers, GeoLocation, SessionState

app = FastAPI(title="Secours TALN Agent API", version="0.1.0")
graph = build_emergency_graph()
SESSIONS: dict[str, SessionState] = {}


class ChatRequest(BaseModel):
    session_id: str | None = None
    message: str = Field(..., min_length=1)
    language: str | None = None  # None = laisser le graphe garder/détecter la langue
    gps: GeoLocation | None = None


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "ollama_url": os.getenv("OLLAMA_BASE_URL", "http://ollama:11434"),
        "qdrant_url": os.getenv("QDRANT_URL", "http://qdrant:6333"),
    }


@app.post("/chat")
def chat_turn(req: ChatRequest) -> dict[str, Any]:
    sid = req.session_id or str(uuid4())
    gps_dict = req.gps.model_dump() if req.gps else {}
    is_new_session = sid not in SESSIONS

    state: SessionState = SESSIONS.get(
        sid,
        {
            "session_id": sid,
            "user_message": req.message,
            "language": req.language or "fr",
            "gps": gps_dict,
            "scenario_id": None,
            "scenario_title": None,
            "current_step": 1,
            "current_bilan_field": None,
            "current_transitions": {},
            "guardrail_notice": None,
            "bilan": {},
            "bilan_summary": "",
            "instruction_short": "",
            "check_question": "",
            "is_completed": False,
            "needs_reclassify": False,
            "emergency": EmergencyNumbers().model_dump(),
        },
    )

    state["user_message"] = req.message
    # On ne force la langue que sur le 1er message ou si l'utilisateur la choisit explicitement
    if is_new_session and req.language:
        state["language"] = req.language
    elif req.language and req.language != "fr":
        state["language"] = req.language

    if gps_dict:
        state["gps"] = gps_dict

    updated_state: SessionState = graph.invoke(state)
    updated_state["bilan_summary"] = build_bilan_summary(updated_state)
    SESSIONS[sid] = updated_state

    return {
        "session_id": sid,
        "language": updated_state.get("language", "fr"),
        "emergency": updated_state["emergency"],
        "scenario_id": updated_state["scenario_id"],
        "scenario_title": updated_state["scenario_title"],
        "current_step": updated_state["current_step"],
        "instruction_short": updated_state["instruction_short"],
        "check_question": updated_state["check_question"],
        "guardrail_notice": updated_state.get("guardrail_notice"),
        "bilan": updated_state["bilan"],
        "bilan_summary": updated_state["bilan_summary"],
        "gps": updated_state["gps"],
        "is_completed": updated_state["is_completed"],
    }
