import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fallback import classify_scenario_fallback  # noqa: E402
from graph import LLM_MODEL, _call_ollama_json  # noqa: E402
from schemas import ScenarioClassification  # noqa: E402


def _eval_path() -> Path:
    docker_path = Path("/code/tests/eval_multilingual.json")
    if docker_path.exists():
        return docker_path
    return Path(__file__).resolve().parent.parent.parent / "tests" / "eval_multilingual.json"


def run_eval(mode: str = "fallback") -> None:
    dataset = json.loads(_eval_path().read_text(encoding="utf-8"))
    scenario_ok = 0
    lang_ok = 0
    latencies: list[float] = []

    for item in dataset:
        text = item["text"]
        t0 = time.perf_counter()
        if mode == "ollama":
            prompt = (
                "Classe l'urgence médicale en JSON valide "
                '{"scenario_id": "...", "detected_language": "...", "confidence": 0.0} '
                "parmi arret_cardiaque, hemorragie_externe, etouffement_obstruction, "
                "inconscience_pls, brulure_grave, malaise_douleur_thoracique, inconnu. "
                "Langues: fr, en, ar, darija, darija_latin.\n"
                f'Message: "{text}"'
            )
            pred = ScenarioClassification.model_validate(_call_ollama_json(prompt))
        else:
            pred = classify_scenario_fallback(text)
        latencies.append((time.perf_counter() - t0) * 1000)

        s_match = pred.scenario_id == item["expected_scenario"]
        l_match = pred.detected_language == item["expected_lang"]
        if s_match:
            scenario_ok += 1
        if l_match:
            lang_ok += 1
        status = "OK" if (s_match and l_match) else "DIFF"
        print(f"[{status}] {text!r} -> {pred.scenario_id} ({pred.detected_language})")

    total = len(dataset)
    avg_ms = sum(latencies) / total if total else 0.0
    print(f"\nMode: {mode} (modèle={LLM_MODEL if mode == 'ollama' else 'keywords'})")
    print(f"Précision scénario : {scenario_ok}/{total} ({100 * scenario_ok / total:.1f}%)")
    print(f"Précision langue   : {lang_ok}/{total} ({100 * lang_ok / total:.1f}%)")
    print(f"Latence moyenne    : {avg_ms:.1f} ms")


if __name__ == "__main__":
    chosen_mode = sys.argv[1] if len(sys.argv) > 1 else "fallback"
    run_eval(chosen_mode)
