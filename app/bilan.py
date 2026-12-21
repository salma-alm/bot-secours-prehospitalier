from datetime import datetime, timezone
from typing import Any

from protocols import get_protocol

FIELD_LABELS: dict[str, dict[str, str]] = {
    "appel_lance": {"fr": "Appel secours (141/15)", "en": "Emergency call (141/15)", "ar": "الاتصال بالإسعاف", "darija": "عيّطنا للإسعاف"},
    "conscience": {"fr": "Conscience / réaction", "en": "Consciousness", "ar": "الوعي والاستجابة", "darija": "الوعي"},
    "respiration": {"fr": "Respiration normale", "en": "Normal breathing", "ar": "التنفس الطبيعي", "darija": "التنفس"},
    "rcp_demarree": {"fr": "Compressions thoraciques (RCP)", "en": "Chest compressions (CPR)", "ar": "الضغطات الصدرية (RCP)", "darija": "الضغط على الصدر"},
    "compression_active": {"fr": "Compression sur la plaie", "en": "Direct pressure", "ar": "الضغط على الجرح", "darija": "الضغط على الجرحة"},
    "saignement_controle": {"fr": "Saignement diminué/contrôlé", "en": "Bleeding controlled", "ar": "تحسن النزيف", "darija": "النزيف نقص"},
    "peut_parler_ou_tousser": {"fr": "Peut parler ou tousser", "en": "Can speak or cough", "ar": "يستطيع الكلام/السعال", "darija": "كيقدر يهضر/يكحب"},
    "objet_expulse": {"fr": "Obstruction levée", "en": "Obstruction cleared", "ar": "زال الانسداد", "darija": "خرجات الحاجة"},
    "compressions_effectuees": {"fr": "Compressions effectuées", "en": "Thrusts performed", "ar": "الضغطات البطنية/الصدرية", "darija": "الضغطات تدارت"},
    "pls_realisee": {"fr": "Position latérale (PLS)", "en": "Recovery position", "ar": "وضعية الإفاقة (PLS)", "darija": "وضعية الأمان (PLS)"},
    "refroidissement_eau": {"fr": "Refroidissement à l'eau", "en": "Water cooling", "ar": "التبريد بالماء", "darija": "التبريد بالماء"},
    "vetements_retires": {"fr": "Zone protégée sans produit", "en": "Area protected", "ar": "حماية المنطقة المحروقة", "darija": "البلاصة محمية"},
    "position_repos": {"fr": "Position de repos", "en": "Resting position", "ar": "وضعية الراحة", "darija": "وضعية الراحة"},
    "secours_en_route": {"fr": "Secours en route / arrivés", "en": "Responders on the way", "ar": "الإسعاف في الطريق", "darija": "الإسعاف فالطريق"},
}

SUMMARY_HEADERS: dict[str, dict[str, str]] = {
    "fr": {
        "title": "BILAN SECOURISTE (141 / 15)",
        "scenario": "Situation",
        "priority": "Priorité",
        "location": "Localisation",
        "landmark": "Repère",
        "started": "Début",
        "call_time": "Appel lancé",
        "rcp_time": "RCP démarrée",
        "previous": "Scénarios précédents",
        "none": "Aucune information collectée pour le moment.",
    },
    "en": {
        "title": "FIRST-AID SUMMARY (141 / 15)",
        "scenario": "Situation",
        "priority": "Priority",
        "location": "Location",
        "landmark": "Landmark",
        "started": "Started",
        "call_time": "Call made",
        "rcp_time": "CPR started",
        "previous": "Previous scenarios",
        "none": "No information collected yet.",
    },
    "ar": {
        "title": "ملخص الإسعاف (141 / 15)",
        "scenario": "الحالة",
        "priority": "الأولوية",
        "location": "الموقع",
        "landmark": "علامة مميزة",
        "started": "البداية",
        "call_time": "وقت الاتصال",
        "rcp_time": "بداية الإنعاش",
        "previous": "الحالات السابقة",
        "none": "لم تُجمع أي معلومات بعد.",
    },
    "darija": {
        "title": "ملخص الإسعاف (141 / 15)",
        "scenario": "الحالة",
        "priority": "الأولوية",
        "location": "البلاصة",
        "landmark": "علامة قريبة",
        "started": "وقت البداية",
        "call_time": "وقت الاتصال",
        "rcp_time": "بداية الضغط على الصدر",
        "previous": "الحالات اللي دازو",
        "none": "مازال ما تجمعو حتى معلومات.",
    },
}

EVENT_FIELD_MAP = {
    "appel_lance": "call_started_at",
    "rcp_demarree": "rcp_started_at",
    "refroidissement_eau": "cooling_started_at",
    "pls_realisee": "pls_started_at",
}

IGNORED_SUMMARY_KEYS = {"scenario_id", "previous_scenarios", "events"}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _format_hhmm(iso_ts: str | None) -> str | None:
    if not iso_ts:
        return None
    try:
        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
        return dt.strftime("%H:%M UTC")
    except ValueError:
        return iso_ts


def ensure_started_event(bilan: dict[str, Any]) -> dict[str, Any]:
    events = dict(bilan.get("events") or {})
    now = _now_iso()
    events.setdefault("started_at", now)
    events["updated_at"] = now
    bilan["events"] = events
    return bilan


def record_scenario_event(bilan: dict[str, Any]) -> dict[str, Any]:
    ensure_started_event(bilan)
    bilan["events"]["scenario_started_at"] = _now_iso()
    return bilan


def record_field_event(bilan: dict[str, Any], field_name: str, value: Any) -> dict[str, Any]:
    ensure_started_event(bilan)
    event_key = EVENT_FIELD_MAP.get(field_name)
    if event_key and value == "oui":
        bilan["events"].setdefault(event_key, _now_iso())
    return bilan


def _display_lang(lang: str | None) -> str:
    if lang == "darija_latin":
        return "darija"
    if lang in SUMMARY_HEADERS:
        return lang
    return "fr"


def build_bilan_summary(state: dict[str, Any]) -> str:
    lang = _display_lang(state.get("language"))
    headers = SUMMARY_HEADERS[lang]
    bilan = state.get("bilan") or {}
    gps = state.get("gps") or {}
    events = bilan.get("events") or {}

    lines = [headers["title"]]

    scenario_id = state.get("scenario_id") or bilan.get("scenario_id")
    proto = get_protocol(scenario_id)
    scenario_title = state.get("scenario_title")
    if not scenario_title and proto:
        title_dict = proto.get("title", {})
        scenario_title = title_dict.get(lang, title_dict.get("fr", scenario_id))

    if scenario_title:
        lines.append(f"- {headers['scenario']}: {scenario_title}")
    if proto and proto.get("priorite"):
        lines.append(f"- {headers['priority']}: {proto['priorite']}")

    lat = gps.get("latitude")
    lon = gps.get("longitude")
    if lat is not None and lon is not None:
        acc = gps.get("accuracy_m")
        acc_str = f" (±{acc}m)" if acc is not None else ""
        lines.append(f"- {headers['location']}: {lat}, {lon}{acc_str}")
    if gps.get("landmark"):
        lines.append(f"- {headers['landmark']}: {gps['landmark']}")

    if events.get("started_at"):
        lines.append(f"- {headers['started']}: {_format_hhmm(events['started_at'])}")
    if events.get("call_started_at"):
        lines.append(f"- {headers['call_time']}: {_format_hhmm(events['call_started_at'])}")
    if events.get("rcp_started_at"):
        lines.append(f"- {headers['rcp_time']}: {_format_hhmm(events['rcp_started_at'])}")

    collected_lines: list[str] = []
    for key, val in bilan.items():
        if key in IGNORED_SUMMARY_KEYS or val in (None, ""):
            continue
        label = FIELD_LABELS.get(key, {}).get(lang, FIELD_LABELS.get(key, {}).get("fr", key))
        collected_lines.append(f"- {label}: {val}")

    prev = bilan.get("previous_scenarios") or []
    if prev:
        prev_str = ", ".join(
            f"{p.get('scenario_id')} (step {p.get('stopped_at_step')})"
            if lang == "en"
            else f"{p.get('scenario_id')} (étape {p.get('stopped_at_step')})"
            for p in prev
            if isinstance(p, dict)
        )
        if prev_str:
            collected_lines.append(f"- {headers['previous']}: {prev_str}")

    if collected_lines:
        lines.extend(collected_lines)
    elif not scenario_title:
        lines.append(headers["none"])

    return "\n".join(lines)
