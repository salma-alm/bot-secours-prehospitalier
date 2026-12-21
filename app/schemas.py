from typing import Any, Literal, TypedDict
from pydantic import BaseModel, Field

ScenarioId = Literal[
    "arret_cardiaque",
    "hemorragie_externe",
    "etouffement_obstruction",
    "inconscience_pls",
    "brulure_grave",
    "malaise_douleur_thoracique",
    "inconnu",
]

DetectedLanguage = Literal["fr", "en", "ar", "darija", "darija_latin"]
# Ajouter "changer_scenario" pour permettre la correction de la classification du scénario si nécessaire
UserReplyKind = Literal[
    "oui",
    "non",
    "suivant",
    "repeter",
    "question_hors_protocole",
    "changer_scenario",
    "autre",
]


class ScenarioClassification(BaseModel):
    scenario_id: ScenarioId = Field(default="inconnu")
    detected_language: DetectedLanguage = Field(default="fr")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class ReplyClassification(BaseModel):
    reply_kind: UserReplyKind = Field(default="autre")
    detected_language: DetectedLanguage = Field(default="fr")
    extracted_value: str | None = Field(default=None)


class EmergencyNumbers(BaseModel):
    samu: str = "141"
    protection_civile: str = "15"
    urgence_mobile: str = "112"
    consigne_appel: dict[str, str] = {
        "fr": "Passez l'appel en haut-parleur tout en suivant les étapes.",
        "en": "Put the call on speakerphone while following the steps.",
        "ar": "شغّل مكبر الصوت أثناء متابعة الخطوات.",
        "darija": "خدم haut-parleur ونتا متبع الخطوات.",
    }


class GeoLocation(BaseModel):
    latitude: float | None = None
    longitude: float | None = None
    accuracy_m: float | None = None
    landmark: str | None = None


class SessionState(TypedDict):
    session_id: str
    user_message: str
    language: str
    gps: dict[str, Any]
    scenario_id: str | None
    scenario_title: str | None
    current_step: int
    current_bilan_field: str | None
    current_transitions: dict[str, Any]
    bilan: dict[str, Any]
    bilan_summary: str
    instruction_short: str
    check_question: str
    guardrail_notice: str | None
    is_completed: bool
    emergency: dict[str, Any]
    needs_reclassify: bool # pour indiquer si le scénario doit être reclassifié après un changement de scénario
    fallback_used: bool