# Assistant d'urgence pré-hospitalier (RAG déterministe & multilingue)

Système conteneurisé et souverain guidant un témoin étape par étape dans les gestes de premiers secours (**6 protocoles**) en **français, anglais, arabe et darija** (y compris Arabizi / Darija latine), avec garde-fou anti-diagnostic, transitions conditionnelles, persistance SQLite et génération d'un bilan secouriste prêt pour le régulateur (**141 / 15 / 112**).

**Équipe :** KHOUKA Hajar · EL ALAMI Salma

---

## Architecture

- **`nginx`** (`:8080`) : sert la PWA (`frontend/`) et proxy `/chat`, `/sessions`, `/health`, `/docs`, `/openapi.json` vers `api:8000`.
- **`api`** (FastAPI + LangGraph + SQLite) : classification multilingue, arbre décisionnel conditionnel, fallback local par mots-clés si Ollama est indisponible, génération du résumé 141 horodaté, persistance des sessions et historique.
- **`qdrant`** : base vectorielle stockant les étapes multilingues et leurs règles de transition (`protocoles_secours`).
- **`ollama`** : modèles locaux souverains (`qwen2.5:7b-instruct` et `bge-m3`).

---

## Lancement rapide (Docker Compose)

1. **Démarrer les services** :
   ```powershell
   docker compose up -d --build
   ```

2. **Télécharger les modèles Ollama** (une seule fois) :
   ```powershell
   docker exec -it secours_ollama ollama pull qwen2.5:7b-instruct
   docker exec -it secours_ollama ollama pull bge-m3
   ```
   *(Astuce CPU sans GPU : vous pouvez utiliser `qwen2.5:3b-instruct` en modifiant `OLLAMA_LLM_MODEL` dans `.env` puis en relançant `docker compose up -d api`.)*

3. **Indexer les 6 fiches réflexes dans Qdrant** (première fois ou après modification de `data/protocols/fiches_reflexes.json`) :
   ```powershell
   docker exec -it secours_api python rag/ingest.py
   ```

4. **Ouvrir l'application** :
   - Interface PWA : `http://localhost:8080`
   - Documentation Swagger : `http://localhost:8080/docs`
   - État réel des services (Ollama, Qdrant, SQLite) : `http://localhost:8080/health`

---

## Endpoints API

| Méthode | Route | Description |
|---|---|---|
| `GET` | `/health` | Vérifie Qdrant (collection + nombre de points), Ollama (modèles disponibles) et SQLite |
| `POST` | `/chat` | Traite un tour de dialogue, applique le graphe LangGraph, persiste la session et retourne `bilan` + `bilan_summary` |
| `GET` | `/sessions/{session_id}` | Récupère l'état complet et l'historique des messages d'une session |
| `GET` | `/sessions/{session_id}/bilan` | Récupère uniquement le bilan structuré et le résumé prêt à dicter au 141 |

---

## Nouveautés Sprint 2

- **Reclassification dynamique** (`changer_scenario`) dans le même tour avec archivage de l'ancien scénario (`previous_scenarios`).
- **Arbre décisionnel** dans `fiches_reflexes.json` (`transitions`) :
  - `arret_cardiaque` → `inconscience_pls` si respiration normale.
  - `inconscience_pls` → `arret_cardiaque` si respiration absente.
  - `etouffement_obstruction` : clôture anticipée si obstruction partielle ou objet expulsé.
  - Suivi propre après `is_completed=True` sans incrémenter `current_step` à l'infini.
- **Bilan secouriste enrichi** : `champs_bilan` alignés, horodatage des gestes clés, résumé multilingue (`bilan_summary`) copiable en un clic.
- **Résilience** : client Qdrant réutilisé, logs d'erreurs explicites, fallback mots-clés multilingue (`app/fallback.py`) si Ollama échoue, fallback JSON local si Qdrant échoue.
- **Persistance SQLite** (`sqlite_data` volume Docker) + restauration de session au rechargement de la page.
- **PWA multilingue** (FR / EN / AR / Darija + RTL complet, sélecteur de langue, bandeau `emergency` dynamique, lecture vocale TTS, métronome RCP 110 bpm, minuteur brûlure 15 min).

---

## Tests et évaluation

```powershell
# Tests unitaires (graphe, transitions, reclassification, garde-fou, fallback, SQLite)
docker exec secours_api pytest /code/tests -v

# Évaluation multilingue (mode mots-clés instantané)
docker exec secours_api python rag/eval.py fallback

# Évaluation multilingue (avec Ollama en direct)
docker exec secours_api python rag/eval.py ollama
```
