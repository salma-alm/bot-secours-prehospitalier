import json
import logging
import os
from typing import Any

import httpx
from langgraph.graph import END, START, StateGraph
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from bilan import build_bilan_summary, record_field_event, record_scenario_event
from fallback import classify_reply_fallback, classify_scenario_fallback
from protocols import get_step_payload, get_transitions
from schemas import ReplyClassification, ScenarioClassification, SessionState

logger = logging.getLogger(__name__)

OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")
QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL") or os.getenv("LLM_MODEL", "qwen2.5:7b-instruct")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "fiches_reflexes")

_QDRANT_CLIENT: QdrantClient | None = None


def get_qdrant_client() -> QdrantClient:
    global _QDRANT_CLIENT
    if _QDRANT_CLIENT is None:
        _QDRANT_CLIENT = QdrantClient(url=QDRANT_URL)
    return _QDRANT_CLIENT

VALID_SCENARIOS = [
    "arret_cardiaque",
    "hemorragie_externe",
    "etouffement_obstruction",
    "inconscience_pls",
    "brulure_grave",
    "malaise_douleur_thoracique",
]

UI_MESSAGES = {
    "ask_scenario": {
        "fr": "Quel est le problème principal (arrêt cardiaque, saignement abondant, étouffement, inconscience, brûlure ou douleur thoracique) ?",
        "en": "What is the main emergency (cardiac arrest, heavy bleeding, choking, unconsciousness, burn, or chest pain)?",
        "ar": "ما هي الحالة الطارئة الرئيسية (توقف القلب، نزيف حاد، اختناق، فقدان الوعي، حرق، أو ألم في الصدر)؟",
        "darija": "شنو واقع بالضبط (توقف القلب، نزيف كثير، اختناق، فقدان الوعي، حرقة، ولا حريق فالصدر)؟",
    },
    "ask_describe": {
        "fr": "Décrivez brièvement ce qui se passe.",
        "en": "Briefly describe what is happening.",
        "ar": "صف باختصار ما يحدث.",
        "darija": "وصف ليا باختصار شنو واقع.",
    },
    "protocol_done": {
        "fr": "Protocole terminé pour cette séquence. Maintenez l'aide et restez en ligne avec le 141 ou le 15.",
        "en": "Protocol completed for this sequence. Continue assisting and stay on the line with 141 or 15.",
        "ar": "انتهت خطوات هذا البروتوكول. استمر في المساعدة وابقَ على الخط مع 141 أو 15.",
        "darija": "سالاو الخطوات ديال هاد الحالة. كمل المساعدة وبقى فالخط مع 141 ولا 15.",
    },
    "ask_responders": {
        "fr": "Les secours sont-ils en route ou arrivés ?",
        "en": "Are emergency services on the way or on scene?",
        "ar": "هل الإسعاف في الطريق أو وصل؟",
        "darija": "واش الإسعاف فالطريق ولا وصلو؟",
    },
    "no_diagnosis_notice": {
        "fr": "Je ne peux pas poser de diagnostic sur la cause médicale. Appliquez d'abord le geste de secours ci-dessous et signalez-le au médecin du 141.",
        "en": "I cannot diagnose the medical cause. Follow the first-aid step below first and report it to the 141 emergency doctor.",
        "ar": "لا أستطيع تشخيص السبب الطبي. طبّق خطوة الإسعاف أدناه أولاً وأبلغ طبيب الطوارئ على 141.",
        "darija": "ما نقدرش نشخّص السبب الطبي. دير أولاً حركة الإسعاف اللي لتحت وقولها للطبيب ديال 141.",
    },
    "switch_to_pls": {
        "fr": "La personne respire normalement : passage au protocole Position Latérale de Sécurité (PLS).",
        "en": "The person is breathing normally: switching to the recovery position protocol.",
        "ar": "الشخص يتنفس بشكل طبيعي: الانتقال إلى بروتوكول وضعية الإفاقة الجانبية (PLS).",
        "darija": "الشخص كيتنفس مزيان: غادي ندوزو لبروتوكول وضعية الأمان (PLS).",
    },
    "switch_to_cardiac_arrest": {
        "fr": "Respiration absente ou anormale : bascule immédiate vers le protocole Arrêt cardiaque.",
        "en": "No normal breathing: switching immediately to the Cardiac Arrest protocol.",
        "ar": "لا يوجد تنفس طبيعي: الانتقال الفوري إلى بروتوكول توقف القلب.",
        "darija": "ما كيتنفسش مزيان: غادي ندوزو دابا لبروتوكول توقف القلب.",
    },
    "partial_obstruction": {
        "fr": "Obstruction partielle : encouragez la personne à tousser sans taper dans le dos, et surveillez sa respiration. Appelez le 141 ou le 15 si son état s'aggrave.",
        "en": "Partial obstruction: encourage the person to keep coughing without giving back blows, and monitor breathing. Call 141 or 15 if it worsens.",
        "ar": "انسداد جزئي: شجّع الشخص على السعال دون ضربه على الظهر، وراقب تنفسه. اتصل بـ 141 أو 15 إذا ساءت حالته.",
        "darija": "اختناق خفيف: خليه يكحب بلا ما تضربو فالظهر، وبقى مراقب التنفس ديالو. عيّط لـ 141 ولا 15 إلا تزيرت الحالة.",
    },
    "obstruction_cleared": {
        "fr": "L'obstruction est levée : inutile de faire les compressions abdominales. Surveillez la respiration et demandez un avis médical au 141 ou 15.",
        "en": "The airway is clear: no abdominal thrusts are needed. Monitor breathing and seek medical advice from 141 or 15.",
        "ar": "تم فتح مجرى الهواء: لا حاجة للضغطات البطنية. راقب التنفس واطلب استشارة طبية عبر 141 أو 15.",
        "darija": "تفتح مجرى التنفس: ما كاين لاش تدير الضغطات فالكرش. بقى مراقب التنفس وسول الطبيب فـ 141 ولا 15.",
    },
}


def _normalize_display_lang(lang: str) -> str:
    if lang == "darija_latin":
        return "darija"
    if lang in {"fr", "en", "ar", "darija"}:
        return lang
    return "fr"


def _call_ollama_json(prompt: str) -> dict[str, Any]:
    with httpx.Client(timeout=45.0) as client:
        resp = client.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": LLM_MODEL,
                "prompt": prompt,
                "format": "json",
                "stream": False,
                "options": {"temperature": 0.0},
            },
        )
        resp.raise_for_status()
        raw_text = resp.json().get("response", "{}")
        return json.loads(raw_text)


def classify_scenario_node(state: SessionState) -> dict[str, Any]:
    msg = state["user_message"]
    prompt = f"""Tu es un classificateur d'urgence pré-hospitalière multilingue.
Tu comprends parfaitement : Français (fr), Anglais (en), Arabe standard (ar), Darija en lettres arabes (darija), et Darija en lettres latines / Arabizi avec chiffres 3/7/9 et mélange français (darija_latin).

Exemples Arabizi / Darija :
- "kayn dem bezaf mn yedo" -> hemorragie_externe (darija_latin)
- "t7re9 b lma tayb" -> brulure_grave (darija_latin)
- "7sel lih chi haja f 7el9o may9derch ytnefes" -> etouffement_obstruction (darija_latin)
- "ta7 o ma b9ach ki jawb" -> inconscience_pls (darija_latin)
- "9albo w9ef / ma kitnefes-ch" -> arret_cardiaque (darija_latin)
- "3endo 7ri9 f sedro" -> malaise_douleur_thoracique (darija_latin)

Choisis UN seul scenario_id parmi :
{", ".join(VALID_SCENARIOS)}, ou "inconnu".
Détecte aussi detected_language parmi : "fr", "en", "ar", "darija", "darija_latin".

Message utilisateur : "{msg}"

Réponds UNIQUEMENT avec un JSON valide :
{{"scenario_id": "...", "detected_language": "...", "confidence": 0.0}}
"""
    fallback_used = False
    try:
        parsed = ScenarioClassification.model_validate(_call_ollama_json(prompt))
    except Exception:
        logger.exception(
            "Erreur lors de la classification du scénario via Ollama (modèle=%s) — fallback mots-clés",
            LLM_MODEL,
        )
        parsed = classify_scenario_fallback(msg)
        fallback_used = True

    display_lang = _normalize_display_lang(parsed.detected_language)

    if parsed.scenario_id == "inconnu":
        return {
            "language": display_lang,
            "scenario_id": None,
            "scenario_title": None,
            "current_step": 1,
            "current_bilan_field": None,
            "instruction_short": UI_MESSAGES["ask_scenario"][display_lang],
            "check_question": UI_MESSAGES["ask_describe"][display_lang],
            "guardrail_notice": None,
            "is_completed": False,
            "needs_reclassify": False,
            "fallback_used": fallback_used,
        }

    # Conserve les données déjà collectées (ex. previous_scenarios, gps, etc.)
    merged_bilan = dict(state.get("bilan") or {})
    merged_bilan["scenario_id"] = parsed.scenario_id
    record_scenario_event(merged_bilan)

    return {
        "language": display_lang,
        "scenario_id": parsed.scenario_id,
        "current_step": 1,
        "current_transitions": {},
        "bilan": merged_bilan,
        "guardrail_notice": None,
        "is_completed": False,
        "needs_reclassify": False,
        "fallback_used": fallback_used,
    }



def classify_reply_and_advance_node(state: SessionState) -> dict[str, Any]:
    msg = state["user_message"]
    current_step = state.get("current_step", 1)
    bilan = dict(state.get("bilan") or {})
    bilan_field = state.get("current_bilan_field") or f"step_{current_step}_reply"

    prompt = f"""Tu classes la réponse d'un témoin en urgence médicale (FR, EN, AR, Darija arabe, Darija latine / Arabizi avec 3/7/9).

Valeurs possibles pour reply_kind :
- "oui" : confirmation (ex: oui, yes, نعم, أيوه, اه, ah, iyeh, drtha, c'est fait, il respire)
- "non" : négation (ex: non, no, لا, لالا, la, walo, ma kaynch, il ne parle pas)
- "suivant" : passer à la suite (ex: suivant, next, التالي, زيد, kmmel)
- "repeter" : répéter la consigne (ex: répète, repeat, عاود, 3awed, ma fhemtch)
- "question_hors_protocole" : l'utilisateur pose une question sur la cause ou demande un avis médical au lieu de répondre (ex: "pourquoi ça lui est arrivé ?", "3lash w9a3 lo ca", "chno ssbab", "why did this happen?")
- "changer_scenario" : l'utilisateur conteste ou corrige le scénario en cours, ou signale un autre problème d'urgence principal (ex: "non c'est pas une brûlure, c'est son cœur", "je me suis trompé, il s'étouffe", "actually he's bleeding heavily", "لا ماشي حرقة راه قلبو", "la machi hadchi, rah tay7 w ma kitnefes-ch")
- "autre" : autre information utile

Détecte aussi detected_language parmi : "fr", "en", "ar", "darija", "darija_latin".

Scénario en cours : "{state.get("scenario_title") or state.get("scenario_id") or ""}"
Question posée : "{state.get("check_question", "")}"
Réponse utilisateur : "{msg}"

Réponds UNIQUEMENT avec un JSON valide :
{{"reply_kind": "...", "detected_language": "...", "extracted_value": "..."}}
"""
    fallback_used = False
    try:
        parsed = ReplyClassification.model_validate(_call_ollama_json(prompt))
    except Exception:
        logger.exception(
            "Erreur lors de la classification de réponse via Ollama (modèle=%s) — fallback mots-clés",
            LLM_MODEL,
        )
        parsed = classify_reply_fallback(msg)
        fallback_used = True

    display_lang = _normalize_display_lang(parsed.detected_language)

    # Si l'utilisateur conteste le cas en cours ("non c'est pas une brûlure, c'est son cœur"),
    # on garde bilan/gps/session_id et on archive l'ancien scénario avant de reclassifier.
    if parsed.reply_kind == "changer_scenario":
        previous_scenarios = list(bilan.get("previous_scenarios") or [])
        if state.get("scenario_id"):
            previous_scenarios.append(
                {
                    "scenario_id": state["scenario_id"],
                    "stopped_at_step": current_step,
                }
            )
        bilan["previous_scenarios"] = previous_scenarios
        bilan.pop("scenario_id", None)
        return {
            "language": display_lang,
            "scenario_id": None,          # seul le protocole actif est libéré pour reclassification
            "scenario_title": None,
            "current_step": 1,
            "current_bilan_field": None,
            "current_transitions": {},
            "bilan": bilan,               # mémoire conservée
            "guardrail_notice": None,
            "is_completed": False,
            "needs_reclassify": True,
            "fallback_used": fallback_used,
        }

    # Si l'utilisateur pose une question comme "3lash w9a3 lo ca", on ne saute PAS l'étape !
    if parsed.reply_kind == "question_hors_protocole":
        return {
            "language": display_lang,
            "current_step": current_step,
            "bilan": bilan,
            "guardrail_notice": UI_MESSAGES["no_diagnosis_notice"][display_lang],
            "needs_reclassify": False,
            "fallback_used": fallback_used,
        }

    if parsed.reply_kind == "repeter":
        return {
            "language": display_lang,
            "current_step": current_step,
            "bilan": bilan,
            "guardrail_notice": None,
            "needs_reclassify": False,
            "fallback_used": fallback_used,
        }

    # Si le protocole est déjà terminé, on enregistre le suivi sans incrémenter l'étape à l'infini
    if state.get("is_completed"):
        val = parsed.reply_kind if parsed.reply_kind in {"oui", "non"} else msg
        bilan["secours_en_route"] = val
        record_field_event(bilan, "secours_en_route", val)
        return {
            "language": display_lang,
            "current_step": current_step,
            "bilan": bilan,
            "instruction_short": UI_MESSAGES["protocol_done"][display_lang],
            "check_question": UI_MESSAGES["ask_responders"][display_lang],
            "guardrail_notice": None,
            "is_completed": True,
            "needs_reclassify": False,
            "fallback_used": fallback_used,
        }

    # Enregistre la réponse dans le vrai champ médical du bilan + horodatage
    recorded_val = parsed.reply_kind if parsed.reply_kind in {"oui", "non"} else msg
    bilan[bilan_field] = recorded_val
    record_field_event(bilan, bilan_field, recorded_val)

    # Transitions conditionnelles pilotées par les données (fiches_reflexes.json / Qdrant)
    transitions = state.get("current_transitions") or get_transitions(state.get("scenario_id"), current_step)
    rule: dict[str, Any] | None = None
    if parsed.reply_kind == "oui":
        rule = transitions.get("on_yes")
    elif parsed.reply_kind == "non":
        rule = transitions.get("on_no")

    if isinstance(rule, dict):
        notice_key = rule.get("notice_key")
        if rule.get("complete"):
            return {
                "language": display_lang,
                "current_step": current_step,
                "current_transitions": {},
                "bilan": bilan,
                "instruction_short": UI_MESSAGES.get(notice_key, UI_MESSAGES["protocol_done"])[display_lang],
                "check_question": UI_MESSAGES["ask_responders"][display_lang],
                "guardrail_notice": None,
                "is_completed": True,
                "needs_reclassify": False,
                "fallback_used": fallback_used,
            }
        target_scenario = rule.get("switch_scenario")
        if target_scenario:
            previous_scenarios = list(bilan.get("previous_scenarios") or [])
            if state.get("scenario_id"):
                previous_scenarios.append(
                    {
                        "scenario_id": state["scenario_id"],
                        "stopped_at_step": current_step,
                        "reason": f"transition:{bilan_field}={parsed.reply_kind}",
                    }
                )
            bilan["previous_scenarios"] = previous_scenarios
            bilan["scenario_id"] = target_scenario
            record_scenario_event(bilan)
            return {
                "language": display_lang,
                "scenario_id": target_scenario,
                "scenario_title": None,
                "current_step": int(rule.get("step", 1)),
                "current_transitions": {},
                "bilan": bilan,
                "guardrail_notice": UI_MESSAGES[notice_key][display_lang] if notice_key in UI_MESSAGES else None,
                "is_completed": False,
                "needs_reclassify": False,
                "fallback_used": fallback_used,
            }

    return {
        "language": display_lang,
        "current_step": current_step + 1,
        "bilan": bilan,
        "guardrail_notice": None,
        "needs_reclassify": False,
        "fallback_used": fallback_used,
    }




def retrieve_step_rag_node(state: SessionState) -> dict[str, Any]:
    scenario_id = state.get("scenario_id")
    if not scenario_id:
        return {"bilan_summary": build_bilan_summary(state)}

    # Si déjà clôturé (ex. par une transition ou un suivi post-clôture), on conserve l'état final
    if state.get("is_completed"):
        return {"bilan_summary": build_bilan_summary(state)}

    lang = _normalize_display_lang(state.get("language", "fr"))
    step_order = state.get("current_step", 1)
    payload: dict[str, Any] | None = None

    try:
        client = get_qdrant_client()
        scroll_filter = Filter(
            must=[
                FieldCondition(key="scenario_id", match=MatchValue(value=scenario_id)),
                FieldCondition(key="step_order", match=MatchValue(value=step_order)),
            ]
        )
        records, _ = client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=scroll_filter,
            limit=1,
            with_payload=True,
        )
        if records:
            payload = records[0].payload or {}
    except Exception:
        logger.exception("Erreur Qdrant lors de la lecture de %s:%s — fallback JSON local", scenario_id, step_order)
        payload = get_step_payload(scenario_id, step_order)

    if not payload:
        return {
            "is_completed": True,
            "current_transitions": {},
            "instruction_short": UI_MESSAGES["protocol_done"][lang],
            "check_question": UI_MESSAGES["ask_responders"][lang],
            "bilan_summary": build_bilan_summary(state),
        }

    title_dict = payload.get("scenario_title", {})
    instr_dict = payload.get("instruction_short", {})
    check_dict = payload.get("check_question", {})
    transitions = payload.get("transitions") or get_transitions(scenario_id, step_order)

    scenario_title = title_dict.get(lang, title_dict.get("fr", ""))
    next_state = {**state, "scenario_title": scenario_title}

    return {
        "scenario_title": scenario_title,
        "current_bilan_field": payload.get("bilan_field"),
        "current_transitions": transitions,
        "instruction_short": instr_dict.get(lang, instr_dict.get("fr", "")),
        "check_question": check_dict.get(lang, check_dict.get("fr", "")),
        "is_completed": False,
        "bilan_summary": build_bilan_summary(next_state),
    }


def route_after_entry(state: SessionState) -> str:
    # Re-route vers classify_scenario dès qu'il n'y a plus de scénario actif ou qu'une correction a été détectée
    if state.get("needs_reclassify") or not state.get("scenario_id"):
        return "classify_scenario"
    return "classify_reply"



def route_after_reply(state: SessionState) -> str:
    if state.get("needs_reclassify"):
        return "classify_scenario"
    return "rag_step"


def route_after_scenario(state: SessionState) -> str:
    if state.get("scenario_id"):
        return "rag_step"
    return END


def build_emergency_graph():
    builder = StateGraph(SessionState)

    builder.add_node("classify_scenario", classify_scenario_node)
    builder.add_node("classify_reply", classify_reply_and_advance_node)
    builder.add_node("rag_step", retrieve_step_rag_node)

    builder.add_conditional_edges(START, route_after_entry)
    builder.add_conditional_edges("classify_scenario", route_after_scenario)
    builder.add_conditional_edges("classify_reply", route_after_reply)
    builder.add_edge("rag_step", END)

    return builder.compile()