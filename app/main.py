import os
from typing import Any
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from bilan import build_bilan_summary, ensure_started_event
from graph import COLLECTION_NAME, LLM_MODEL, OLLAMA_URL, QDRANT_URL, build_emergency_graph, get_qdrant_client
from schemas import EmergencyNumbers, GeoLocation, SessionState
from storage import SessionStore

EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL") or os.getenv("EMBEDDING_MODEL", "bge-m3")

app = FastAPI(title="Secours TALN Agent API", version="0.2.0")
graph = build_emergency_graph()
store = SessionStore()


class ChatRequest(BaseModel):
    session_id: str | None = None
    message: str = Field(..., min_length=1)
    language: str | None = None  # None = laisser le graphe garder/détecter la langue
    gps: GeoLocation | None = None


def _check_qdrant() -> dict[str, Any]:
    try:
        client = get_qdrant_client()
        exists = client.collection_exists(COLLECTION_NAME)
        points_count = None
        if exists:
            info = client.get_collection(COLLECTION_NAME)
            points_count = info.points_count
        return {
            "status": "ok" if exists else "degraded",
            "url": QDRANT_URL,
            "collection": COLLECTION_NAME,
            "collection_exists": exists,
            "points_count": points_count,
        }
    except Exception as exc:
        return {"status": "error", "url": QDRANT_URL, "error": str(exc)}


def _check_ollama() -> dict[str, Any]:
    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(f"{OLLAMA_URL}/api/tags")
            resp.raise_for_status()
            models = [m.get("name", "") for m in resp.json().get("models", [])]
        has_llm = any(m == LLM_MODEL or m.startswith(f"{LLM_MODEL}:") for m in models)
        has_embed = any(m == EMBED_MODEL or m.startswith(f"{EMBED_MODEL}:") for m in models)
        return {
            "status": "ok" if (has_llm and has_embed) else "degraded",
            "url": OLLAMA_URL,
            "llm_model": LLM_MODEL,
            "llm_available": has_llm,
            "embed_model": EMBED_MODEL,
            "embed_available": has_embed,
            "models": models,
        }
    except Exception as exc:
        return {"status": "error", "url": OLLAMA_URL, "error": str(exc)}


@app.get("/health")
def health_check():
    qdrant_status = _check_qdrant()
    ollama_status = _check_ollama()
    try:
        store.ping()
        sqlite_status = {"status": "ok", "path": store.db_path}
    except Exception as exc:
        sqlite_status = {"status": "error", "path": store.db_path, "error": str(exc)}

    all_ok = (
        qdrant_status["status"] == "ok"
        and ollama_status["status"] == "ok"
        and sqlite_status["status"] == "ok"
    )
    return {
        "status": "ok" if all_ok else "degraded",
        "ollama": ollama_status,
        "qdrant": qdrant_status,
        "sqlite": sqlite_status,
    }


@app.post("/chat")
def chat_turn(req: ChatRequest) -> dict[str, Any]:
    sid = req.session_id or str(uuid4())
    gps_dict = req.gps.model_dump() if req.gps else {}
    existing = store.get_session(sid)
    is_new_session = existing is None

    state: SessionState = existing or {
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
        "bilan": ensure_started_event({}),
        "bilan_summary": "",
        "instruction_short": "",
        "check_question": "",
        "is_completed": False,
        "needs_reclassify": False,
        "fallback_used": False,
        "emergency": EmergencyNumbers().model_dump(),
    }

    state["user_message"] = req.message
    state["fallback_used"] = False
    # On ne force la langue que sur le 1er message ou si l'utilisateur la choisit explicitement
    if is_new_session and req.language:
        state["language"] = req.language
    elif req.language and req.language != "fr":
        state["language"] = req.language

    if gps_dict:
        state["gps"] = gps_dict

    updated_state: SessionState = graph.invoke(state)
    updated_state["bilan_summary"] = build_bilan_summary(updated_state)
    store.save_session(sid, dict(updated_state))
    store.append_message(sid, "user", req.message)
    assistant_text = "\n".join(
        p for p in (updated_state.get("instruction_short", ""), updated_state.get("check_question", "")) if p
    )
    store.append_message(sid, "assistant", assistant_text)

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
        "fallback_used": bool(updated_state.get("fallback_used", False)),
    }


@app.get("/sessions/{session_id}")
def get_session(session_id: str) -> dict[str, Any]:
    state = store.get_session(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Session introuvable.")
    return {
        "session_id": session_id,
        "state": state,
        "messages": store.get_messages(session_id),
    }


@app.get("/sessions/{session_id}/bilan")
def get_session_bilan(session_id: str) -> dict[str, Any]:
    state = store.get_session(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Session introuvable.")
    messages = store.get_messages(session_id)
    return {
        "session_id": session_id,
        "scenario_id": state.get("scenario_id"),
        "scenario_title": state.get("scenario_title"),
        "language": state.get("language", "fr"),
        "gps": state.get("gps", {}),
        "bilan": state.get("bilan", {}),
        "bilan_summary": build_bilan_summary(state),
        "is_completed": bool(state.get("is_completed", False)),
        "messages_count": len(messages),
    }
