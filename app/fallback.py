import re

from schemas import ReplyClassification, ScenarioClassification

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")

_DARIJA_AR_MARKERS = ("شنو", "واش", "بزاف", "راه", "ماشي", "ديال", "فاش", "حريق", "سخفة", "حصلت", "كيتنفس")
_DARIJA_LATIN_MARKERS = (
    "kayn", "bezaf", "t7re9", "7sel", "7el9", "9alb", "kitnefes", "ma b9ach",
    "machi", "w9a3", "3lash", "3awed", "3endo", "7ri9", "sedro", "tay7", "dem",
    "iyeh", "walo", "kmmel", "drtha", "ma fhemtch",
)
_EN_MARKERS = ("bleeding", "choking", "burn", "burned", "chest pain", "cardiac", "unconscious", "breathing", "help", "repeat", "next", "why did", "actually", "wrong")

_SCENARIO_KEYWORDS: dict[str, tuple[str, ...]] = {
    "arret_cardiaque": (
        "arret cardiaque", "arrêt cardiaque", "coeur arrete", "cœur arrêté", "cardiac arrest",
        "no pulse", "not breathing", "ne respire pas", "ne respire plus", "توقف القلب",
        "قلبه وقف", "9albo w9ef", "ma kitnefes", "ma kaytnefes", "heart stopped",
    ),
    "hemorragie_externe": (
        "saigne", "saignement", "hemorragie", "hémorragie", "sang", "plaie", "coupure", "coupe",
        "bleeding", "blood", "wound", "نزيف", "دم", "جرح", "kayn dem", "dem bezaf", "kaysil",
    ),
    "etouffement_obstruction": (
        "etouffe", "étouffe", "etouffement", "étouffement", "obstruction", "avale", "avalé",
        "choking", "choke", "swallowed", "اختناق", "يختنق", "حصلت", "7sel", "7el9o", "may9derch ytnefes",
    ),
    "inconscience_pls": (
        "inconscient", "inconsciente", "evanoui", "évanoui", "ne repond", "ne répond", "pls",
        "perte de connaissance", "unconscious", "fainted", "passed out", "not responding",
        "فاقد الوعي", "فقدان الوعي", "ما كيجاوب", "ta7", "ma b9ach ki jawb", "sakhfan",
    ),
    "brulure_grave": (
        "brulure", "brûlure", "brule", "brûlé", "brulee", "brûlée", "eau chaude", "bouillante",
        "burn", "burned", "hot water", "fire", "acid", "chemical", "حرق", "حروق", "حرقة",
        "ماء ساخن", "t7re9", "lma tayb", "7er9a",
    ),
    "malaise_douleur_thoracique": (
        "douleur thoracique", "mal a la poitrine", "mal à la poitrine", "poitrine", "malaise",
        "oppresse", "oppression", "crise cardiaque", "chest pain", "chest", "heart pain",
        "ألم في الصدر", "حريق فالصدر", "سخفة", "وعكة", "3endo 7ri9", "7ri9 f sedro", "sedro",
    ),
}

_CHANGE_SCENARIO_MARKERS = (
    "changer de scenario", "changer de scénario", "pas une ", "pas un ", "ce n'est pas",
    "je me suis trompe", "je me suis trompé", "autre probleme", "autre problème",
    "en fait non", "wrong scenario", "actually ", "not a burn", "not bleeding",
    "ماشي ", "غلطت", "machi ", "la machi",
)

_OFF_PROTOCOL_MARKERS = (
    "pourquoi", "quelle est la cause", "c'est grave", "c est grave", "diagnostic",
    "why ", "what caused", "is it serious", "لماذا", "شنو السبب", "علاش", "3lash", "chno ssbab",
)

_REPEAT_MARKERS = (
    "repeter", "répéter", "repete", "répète", "repeat", "again", "pas compris",
    "عاود", "3awed", "ma fhemtch",
)

_NEXT_MARKERS = ("suivant", "next", "continue", "التالي", "زيد", "kmmel")
_YES_MARKERS = ("oui", "yes", "ok", "d'accord", "fait", "c'est fait", "نعم", "أيوه", "اه", "iyeh", "ah", "drtha", "eh")
_NO_MARKERS = ("non", "no", "pas encore", "لا", "لالا", "la", "walo", "ma kaynch")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _contains_word_or_phrase(text: str, marker: str) -> bool:
    if " " in marker or _ARABIC_RE.search(marker) or any(ch.isdigit() for ch in marker):
        return marker in text
    return re.search(rf"\b{re.escape(marker)}\b", text) is not None


def detect_language_fallback(text: str) -> str:
    raw = text or ""
    low = _norm(raw)
    if _ARABIC_RE.search(raw):
        if any(m in raw for m in _DARIJA_AR_MARKERS):
            return "darija"
        return "ar"
    if any(m in low for m in _DARIJA_LATIN_MARKERS):
        return "darija_latin"
    if any(_contains_word_or_phrase(low, m) for m in _EN_MARKERS):
        return "en"
    return "fr"


def classify_scenario_fallback(text: str) -> ScenarioClassification:
    low = _norm(text)
    lang = detect_language_fallback(text)

    best_scenario = "inconnu"
    best_score = 0

    for scenario_id, keywords in _SCENARIO_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in low)
        if score > best_score:
            best_score = score
            best_scenario = scenario_id

    confidence = min(0.9, 0.55 + 0.15 * best_score) if best_score > 0 else 0.0
    return ScenarioClassification(
        scenario_id=best_scenario,
        detected_language=lang,
        confidence=confidence,
    )


def classify_reply_fallback(text: str) -> ReplyClassification:
    low = _norm(text)
    lang = detect_language_fallback(text)

    if any(m in low for m in _CHANGE_SCENARIO_MARKERS):
        return ReplyClassification(reply_kind="changer_scenario", detected_language=lang, extracted_value=text)
    if any(m in low for m in _OFF_PROTOCOL_MARKERS):
        return ReplyClassification(reply_kind="question_hors_protocole", detected_language=lang, extracted_value=text)
    if any(_contains_word_or_phrase(low, m) for m in _REPEAT_MARKERS):
        return ReplyClassification(reply_kind="repeter", detected_language=lang, extracted_value=text)
    if any(_contains_word_or_phrase(low, m) for m in _NEXT_MARKERS):
        return ReplyClassification(reply_kind="suivant", detected_language=lang, extracted_value=text)
    if any(_contains_word_or_phrase(low, m) for m in _YES_MARKERS):
        return ReplyClassification(reply_kind="oui", detected_language=lang, extracted_value="oui")
    if any(_contains_word_or_phrase(low, m) for m in _NO_MARKERS):
        return ReplyClassification(reply_kind="non", detected_language=lang, extracted_value="non")

    return ReplyClassification(reply_kind="autre", detected_language=lang, extracted_value=text)
