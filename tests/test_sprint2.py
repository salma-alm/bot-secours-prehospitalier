import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent / "app"
if not APP_DIR.exists():
    APP_DIR = Path("/code")
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import graph  # noqa: E402
from bilan import build_bilan_summary, ensure_started_event  # noqa: E402
from fallback import classify_reply_fallback, classify_scenario_fallback  # noqa: E402
from protocols import get_step_payload, load_protocols  # noqa: E402
from schemas import EmergencyNumbers  # noqa: E402
from storage import SessionStore  # noqa: E402


def _make_initial_state(message: str, language: str = "fr") -> dict:
    return {
        "session_id": "test-session",
        "user_message": message,
        "language": language,
        "gps": {"latitude": 35.7595, "longitude": -5.834, "accuracy_m": 12, "landmark": "Gare Tanger"},
        "scenario_id": None,
        "scenario_title": None,
        "current_step": 1,
        "current_bilan_field": None,
        "current_transitions": {},
        "bilan": ensure_started_event({}),
        "bilan_summary": "",
        "instruction_short": "",
        "check_question": "",
        "guardrail_notice": None,
        "is_completed": False,
        "emergency": EmergencyNumbers().model_dump(),
        "needs_reclassify": False,
        "fallback_used": False,
    }


def _patch_qdrant_with_local_json(monkeypatch) -> None:
    def _fake_retrieve(state):
        scenario_id = state.get("scenario_id")
        if not scenario_id or state.get("is_completed"):
            return {"bilan_summary": build_bilan_summary(state)}
        payload = get_step_payload(scenario_id, state.get("current_step", 1))
        if not payload:
            return {
                "is_completed": True,
                "current_transitions": {},
                "instruction_short": "Terminé",
                "check_question": "Les secours sont-ils en route ?",
                "bilan_summary": build_bilan_summary(state),
            }
        lang = graph._normalize_display_lang(state.get("language", "fr"))
        return {
            "scenario_title": payload["scenario_title"][lang],
            "current_bilan_field": payload["bilan_field"],
            "current_transitions": payload["transitions"],
            "instruction_short": payload["instruction_short"][lang],
            "check_question": payload["check_question"][lang],
            "is_completed": False,
            "bilan_summary": build_bilan_summary(state),
        }

    monkeypatch.setattr(graph, "retrieve_step_rag_node", _fake_retrieve)


def test_protocols_bilan_fields_match_steps():
    for proto in load_protocols():
        declared = set(proto.get("champs_bilan", []))
        actual = {step["bilan_field"] for step in proto.get("steps", [])}
        assert declared == actual, f"Champs incohérents pour {proto['scenario_id']}: {declared} != {actual}"


def test_fallback_multilingual_scenarios():
    assert classify_scenario_fallback("kayn dem bezaf mn yedo").scenario_id == "hemorragie_externe"
    assert classify_scenario_fallback("kayn dem bezaf mn yedo").detected_language == "darija_latin"
    assert classify_scenario_fallback("t7re9 b lma tayb").scenario_id == "brulure_grave"
    assert classify_scenario_fallback("7sel lih chi haja f 7el9o").scenario_id == "etouffement_obstruction"
    assert classify_scenario_fallback("3endo 7ri9 f sedro").scenario_id == "malaise_douleur_thoracique"
    assert classify_scenario_fallback("he is not breathing").scenario_id == "arret_cardiaque"
    assert classify_scenario_fallback("فاقد الوعي ولا يستجيب").scenario_id == "inconscience_pls"


def test_fallback_reply_kinds():
    assert classify_reply_fallback("oui c'est fait").reply_kind == "oui"
    assert classify_reply_fallback("non pas encore").reply_kind == "non"
    assert classify_reply_fallback("3awed ma fhemtch").reply_kind == "repeter"
    assert classify_reply_fallback("3lash w9a3 lo ca").reply_kind == "question_hors_protocole"
    assert classify_reply_fallback("non c'est pas une brûlure, il saigne").reply_kind == "changer_scenario"


def test_reclassification_in_single_turn_preserves_bilan(monkeypatch):
    _patch_qdrant_with_local_json(monkeypatch)
    responses = iter(
        [
            {"scenario_id": "brulure_grave", "detected_language": "fr", "confidence": 0.9},
            {"reply_kind": "changer_scenario", "detected_language": "fr", "extracted_value": None},
            {"scenario_id": "malaise_douleur_thoracique", "detected_language": "fr", "confidence": 0.95},
        ]
    )
    monkeypatch.setattr(graph, "_call_ollama_json", lambda _prompt: next(responses))
    app_graph = graph.build_emergency_graph()

    state = app_graph.invoke(_make_initial_state("il s'est brûlé"))
    assert state["scenario_id"] == "brulure_grave"
    assert state["current_step"] == 1

    state["user_message"] = "non c'est pas une brûlure, il a mal à la poitrine"
    state = app_graph.invoke(state)
    assert state["scenario_id"] == "malaise_douleur_thoracique"
    assert state["current_step"] == 1
    assert state["needs_reclassify"] is False
    assert state["bilan"]["previous_scenarios"][0]["scenario_id"] == "brulure_grave"
    assert state["bilan"]["previous_scenarios"][0]["stopped_at_step"] == 1


def test_guardrail_keeps_current_step(monkeypatch):
    _patch_qdrant_with_local_json(monkeypatch)
    responses = iter(
        [
            {"scenario_id": "hemorragie_externe", "detected_language": "fr", "confidence": 0.9},
            {"reply_kind": "question_hors_protocole", "detected_language": "fr", "extracted_value": None},
        ]
    )
    monkeypatch.setattr(graph, "_call_ollama_json", lambda _prompt: next(responses))
    app_graph = graph.build_emergency_graph()

    state = app_graph.invoke(_make_initial_state("il saigne beaucoup"))
    assert state["current_step"] == 1

    state["user_message"] = "pourquoi il saigne comme ça ?"
    state = app_graph.invoke(state)
    assert state["current_step"] == 1
    assert state["guardrail_notice"] is not None


def test_conditional_transition_choking_cleared(monkeypatch):
    _patch_qdrant_with_local_json(monkeypatch)
    responses = iter(
        [
            {"scenario_id": "etouffement_obstruction", "detected_language": "fr", "confidence": 0.9},
            {"reply_kind": "non", "detected_language": "fr", "extracted_value": "non"},
            {"reply_kind": "oui", "detected_language": "fr", "extracted_value": "oui"},
        ]
    )
    monkeypatch.setattr(graph, "_call_ollama_json", lambda _prompt: next(responses))
    app_graph = graph.build_emergency_graph()

    state = app_graph.invoke(_make_initial_state("il s'étouffe"))
    assert state["current_step"] == 1

    state["user_message"] = "non il ne peut pas parler"
    state = app_graph.invoke(state)
    assert state["current_step"] == 2

    state["user_message"] = "oui l'objet est sorti"
    state = app_graph.invoke(state)
    assert state["is_completed"] is True
    assert state["bilan"]["objet_expulse"] == "oui"


def test_conditional_transition_cardiac_to_pls(monkeypatch):
    _patch_qdrant_with_local_json(monkeypatch)
    responses = iter(
        [
            {"scenario_id": "arret_cardiaque", "detected_language": "fr", "confidence": 0.9},
            {"reply_kind": "oui", "detected_language": "fr", "extracted_value": "oui"},
            {"reply_kind": "non", "detected_language": "fr", "extracted_value": "non"},
            {"reply_kind": "oui", "detected_language": "fr", "extracted_value": "oui"},
        ]
    )
    monkeypatch.setattr(graph, "_call_ollama_json", lambda _prompt: next(responses))
    app_graph = graph.build_emergency_graph()

    state = app_graph.invoke(_make_initial_state("arrêt cardiaque"))
    state["user_message"] = "oui appel lancé"
    state = app_graph.invoke(state)
    assert "call_started_at" in state["bilan"]["events"]

    state["user_message"] = "non il ne répond pas"
    state = app_graph.invoke(state)
    assert state["current_step"] == 3

    state["user_message"] = "oui il respire normalement"
    state = app_graph.invoke(state)
    assert state["scenario_id"] == "inconscience_pls"
    assert state["current_step"] == 2
    assert state["bilan"]["previous_scenarios"][0]["scenario_id"] == "arret_cardiaque"


def test_completed_state_does_not_increment_step(monkeypatch):
    _patch_qdrant_with_local_json(monkeypatch)
    responses = iter(
        [
            {"scenario_id": "etouffement_obstruction", "detected_language": "fr", "confidence": 0.9},
            {"reply_kind": "oui", "detected_language": "fr", "extracted_value": "oui"},
            {"reply_kind": "oui", "detected_language": "fr", "extracted_value": "oui"},
        ]
    )
    monkeypatch.setattr(graph, "_call_ollama_json", lambda _prompt: next(responses))
    app_graph = graph.build_emergency_graph()

    state = app_graph.invoke(_make_initial_state("étouffement"))
    state["user_message"] = "oui il tousse bien"
    state = app_graph.invoke(state)
    assert state["is_completed"] is True
    step_at_done = state["current_step"]

    state["user_message"] = "oui les secours sont en route"
    state = app_graph.invoke(state)
    assert state["is_completed"] is True
    assert state["current_step"] == step_at_done
    assert state["bilan"]["secours_en_route"] == "oui"


def test_sqlite_session_persistence(tmp_path: Path):
    db_file = tmp_path / "test_secours.db"
    store = SessionStore(str(db_file))
    assert store.ping() is True

    state = _make_initial_state("kayn dem bezaf")
    state["scenario_id"] = "hemorragie_externe"
    state["bilan_summary"] = build_bilan_summary(state)
    store.save_session("sid-1", state)
    store.append_message("sid-1", "user", "kayn dem bezaf")
    store.append_message("sid-1", "assistant", "Appuyez fermement sur la plaie.")

    # Nouveau client pointant vers le même fichier (simule un redémarrage)
    store2 = SessionStore(str(db_file))
    loaded = store2.get_session("sid-1")
    msgs = store2.get_messages("sid-1")
    assert loaded is not None
    assert loaded["scenario_id"] == "hemorragie_externe"
    assert "Gare Tanger" in loaded["bilan_summary"]
    assert len(msgs) == 2
