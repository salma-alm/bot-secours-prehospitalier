import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any


def _resolve_protocols_path() -> Path:
    env_path = os.getenv("PROTOCOLS_PATH")
    if env_path:
        return Path(env_path)
    docker_path = Path("/code/data/protocols/fiches_reflexes.json")
    if docker_path.exists():
        return docker_path
    return Path(__file__).resolve().parent.parent / "data" / "protocols" / "fiches_reflexes.json"


@lru_cache(maxsize=1)
def load_protocols() -> list[dict[str, Any]]:
    path = _resolve_protocols_path()
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw.get("protocols", [])


def get_protocol(scenario_id: str | None) -> dict[str, Any] | None:
    if not scenario_id:
        return None
    for proto in load_protocols():
        if proto.get("scenario_id") == scenario_id:
            return proto
    return None


def get_step(scenario_id: str | None, step_order: int) -> dict[str, Any] | None:
    proto = get_protocol(scenario_id)
    if not proto:
        return None
    for step in proto.get("steps", []):
        if int(step.get("step_order", 0)) == int(step_order):
            return step
    return None


def get_step_payload(scenario_id: str | None, step_order: int) -> dict[str, Any] | None:
    proto = get_protocol(scenario_id)
    step = get_step(scenario_id, step_order)
    if not proto or not step:
        return None
    return {
        "scenario_id": proto["scenario_id"],
        "scenario_title": proto["title"],
        "priorite": proto.get("priorite", "vitale_immediate"),
        "champs_bilan": proto.get("champs_bilan", []),
        "step_order": int(step["step_order"]),
        "instruction_short": step["instruction_short"],
        "check_question": step["check_question"],
        "bilan_field": step["bilan_field"],
        "transitions": step.get("transitions", {}),
    }


def get_transitions(scenario_id: str | None, step_order: int) -> dict[str, Any]:
    step = get_step(scenario_id, step_order)
    if not step:
        return {}
    return step.get("transitions") or {}
