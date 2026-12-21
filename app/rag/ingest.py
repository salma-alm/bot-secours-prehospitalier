import json
import os
import uuid
from pathlib import Path

import httpx
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

# Configuration & chemin du JSON

OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")
QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL") or os.getenv("EMBEDDING_MODEL", "bge-m3")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "fiches_reflexes")

default_path = Path("/code/data/protocols/fiches_reflexes.json")
if not default_path.exists():
    default_path = Path(__file__).resolve().parent.parent.parent / "data" / "protocols" / "fiches_reflexes.json"
PROTOCOLS_PATH = Path(os.getenv("PROTOCOLS_PATH", str(default_path)))


def get_embedding(client: httpx.Client, text: str) -> list[float]:
    resp = client.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=60.0,
    )
    resp.raise_for_status()
    return resp.json()["embedding"]


def ingest_protocols() -> int:
    raw = json.loads(PROTOCOLS_PATH.read_text(encoding="utf-8"))
    protocols = raw.get("protocols", [])

    qdrant = QdrantClient(url=QDRANT_URL)
    points: list[PointStruct] = []
    vector_size: int | None = None

    with httpx.Client() as http:
        for proto in protocols:
            scenario_id = proto["scenario_id"]
            title_dict = proto["title"]
            priorite = proto.get("priorite", "vitale_immediate")
            champs_bilan = proto.get("champs_bilan", [])

            for step in proto.get("steps", []):
                step_order = int(step["step_order"])
                instr_dict = step["instruction_short"]
                check_dict = step["check_question"]
                bilan_field = step["bilan_field"]

                text_to_embed = (
                    f"{title_dict['fr']} | {title_dict['en']} | {title_dict['ar']} | {title_dict['darija']} - "
                    f"Step {step_order}: {instr_dict['fr']} | {instr_dict['en']} | {instr_dict['ar']} | {instr_dict['darija']}"
                )
                vector = get_embedding(http, text_to_embed)
                if vector_size is None:
                    vector_size = len(vector)

                point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{scenario_id}:{step_order}"))
                points.append(
                    PointStruct(
                        id=point_id,
                        vector=vector,
                        payload={
                            "scenario_id": scenario_id,
                            "scenario_title": title_dict,
                            "priorite": priorite,
                            "champs_bilan": champs_bilan,
                            "step_order": step_order,
                            "instruction_short": instr_dict,
                            "check_question": check_dict,
                            "bilan_field": bilan_field,
                            "transitions": step.get("transitions", {}),
                        },
                    )
                )

    if not points or vector_size is None:
        raise ValueError("Aucune étape à indexer.")

    if not qdrant.collection_exists(COLLECTION_NAME):
        qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

    qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
    return len(points)


if __name__ == "__main__":
    count = ingest_protocols()
    print(f"Indexation multilingue terminée : {count} étapes chargées dans '{COLLECTION_NAME}'.")