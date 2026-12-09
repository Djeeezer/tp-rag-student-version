"""Batch nocturne d'optimisations GEPA (étape 03 → 04 du devoir J6).

Lance une série de runs *sans supervision* : human_feedback_mode="jamais" et human_selection_mode="jamais"
partout (l'input() interactif de ces deux modes bloquerait le process toute la nuit). Les runs qui
démontrent l'intervention humaine (point 4 et 5 du devoir) se font séparément, à la main, AVANT de lancer
ce batch — voir run_human_demo.py.

Protocole dev/val : chaque run entraîne GEPA sur TRAIN_QUESTIONS et valide sur VAL_QUESTIONS (des questions
différentes). Sans ça, GEPA "valide" sur les mêmes questions qu'il a vues à l'entraînement — avec une seule
question ça revient à train = val = test, exactement le biais de "réglage sur le test" que la slide du cours
("Quand le score d'un agent est-il faussé ?") met en garde. TEST_QUESTIONS reste totalement inutilisé ici :
à vérifier à la main le lendemain matin (comparer baseline vs. prompt optimisé sur des questions que GEPA n'a
jamais vues), pour confirmer que l'amélioration généralise et n'est pas un artefact du train/val.

Chaque run a son propre dossier (resultats_optim/run_NNN/) et une ligne dans resultats_optim/index.jsonl.
Un échec sur un run (timeout, erreur API...) n'interrompt pas les suivants.

Lancement (depuis un terminal, pour survivre à la fermeture du terminal) :
    nohup .venv/bin/python run_batch.py > resultats_optim/batch.log 2>&1 &
    disown
    tail -f resultats_optim/batch.log   # pour suivre en direct

Pour arrêter proprement : trouver le PID avec `pgrep -af run_batch.py` puis `kill <PID>` (laisse le run en
cours se terminer avant de tuer, sinon son results.json ne sera pas écrit).
"""

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

from optim_agent import retrieval
from optim_agent.optimize import append_index, next_run_dir, run_optimization
from optim_agent.targets import OptimConfig

INDEX_PATH = Path("resultats_optim/index.jsonl")


def remaining_credit():
    """Clé de cours partagée à budget serré : on vérifie le crédit OpenRouter restant après chaque run,
    pour savoir en temps réel combien de runs supplémentaires sont réalistes avant extinction."""
    try:
        load_dotenv()
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.load(r)["data"]
        return data["limit_remaining"]
    except Exception:
        return None

TRAIN_QUESTIONS = [1, 2, 3, 4]
VAL_QUESTIONS = [5, 6]
# Jamais données à GEPA : à vérifier à la main demain matin (baseline vs. prompt optimisé).
TEST_QUESTIONS = [7, 8]

DEFAULT_SCORING = "combiné (moyenne précision + couverture)"
DEFAULT_FEEDBACK = "texte libre du juge"

# Ordre = priorité. Phase 1 (priorité absolue) : les 7 cibles du catalogue, chacune optimisée INDÉPENDAMMENT
# (une seule à la fois), une fois chacune — c'est le plan validé avec le binôme. Phase 2 (si le temps le
# permet seulement) : combinaisons de plusieurs cibles ensemble + ablations scoring/feedback.
# Budgets réduits par rapport à la version initiale : clé de cours partagée, ~0,80 $ restants pour tout le
# monde. Mieux vaut plus de cibles testées avec un budget modeste qu'un budget confortable sur 2-3 cibles.
RUNS = [
    # --- Phase 1 : chaque cible indépendamment (7 cibles du catalogue = 7 runs) ---
    dict(label="writer_role (équipe faits)", targets=["writer_role"], system="équipe faits", budget=10),
    dict(label="reviewer_system (équipe faits)", targets=["reviewer_system"], system="équipe faits", budget=10),
    dict(label="supervisor_system (équipe faits)", targets=["supervisor_system"], system="équipe faits", budget=10),
    dict(label="specialist_role (équipe faits)", targets=["specialist_role"], system="équipe faits", budget=10),
    dict(label="facts_extraction_system (équipe faits)", targets=["facts_extraction_system"], system="équipe faits", budget=10),
    dict(label="note_rules (équipe faits)", targets=["note_rules"], system="équipe faits", budget=10),
    dict(label="reference_role (référence)", targets=["reference_role"], system="référence", budget=10),

    # --- Phase 2 : combinaisons de plusieurs cibles + variantes système (si le budget restant le permet) ---
    dict(label="JOINT tous les prompts (équipe faits)",
         targets=["supervisor_system", "specialist_role", "facts_extraction_system", "writer_role", "note_rules", "reviewer_system"],
         system="équipe faits", budget=14),
    dict(label="JOINT tous les prompts (équipe brut)",
         targets=["supervisor_system", "specialist_role", "writer_role", "note_rules", "reviewer_system"],
         system="équipe brut", budget=14),
    dict(label="JOINT référence (reference_role + note_rules)", targets=["reference_role", "note_rules"], system="référence", budget=12),
    dict(label="writer_role (équipe brut) — transfert cross-système", targets=["writer_role"], system="équipe brut", budget=10),

    # --- Bonus : ablations méthode (scoring/feedback) sur writer_role, pour discuter le point "méthode" ---
    dict(label="writer_role — scoring précision seule", targets=["writer_role"], system="équipe faits",
         scoring="précision des citations", budget=8),
    dict(label="writer_role — scoring couverture seule", targets=["writer_role"], system="équipe faits",
         scoring="couverture des faits", budget=8),
    dict(label="writer_role — feedback score seul", targets=["writer_role"], system="équipe faits",
         feedback="score seul", budget=8),
    dict(label="writer_role — feedback citations rejetées", targets=["writer_role"], system="équipe faits",
         feedback="citations rejetées", budget=8),
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def already_done():
    """Labels déjà réussis dans index.jsonl : permet de reprendre un batch coupé (panne, quota API épuisé...)
    sans repayer les runs déjà faits. Les entrées d'avant ce mécanisme (sans "label") sont ignorées ici."""
    if not INDEX_PATH.exists():
        return set()
    labels = set()
    with open(INDEX_PATH, encoding="utf-8") as f:
        for line in f:
            label = json.loads(line).get("label")
            if label:
                labels.add(label)
    return labels


def main():
    log("Chargement du corpus...")
    retrieval.load_corpus()
    done = already_done()
    if done:
        log(f"Reprise : {len(done)} run(s) déjà réussi(s), sauté(s) : {sorted(done)}")
    log(f"{len(RUNS)} runs prévus. Train={TRAIN_QUESTIONS} Val={VAL_QUESTIONS} Test réservé (non utilisé)={TEST_QUESTIONS}")

    batch_start = time.time()
    for i, run in enumerate(RUNS, start=1):
        if run["label"] in done:
            log(f"[{i}/{len(RUNS)}] {run['label']} → déjà fait, sauté")
            continue
        cfg = OptimConfig(
            targets=run["targets"],
            scoring=run.get("scoring", DEFAULT_SCORING),
            feedback=run.get("feedback", DEFAULT_FEEDBACK),
            human_feedback_mode="jamais",
            human_selection_mode="jamais",
            questions=TRAIN_QUESTIONS,
        )
        run_dir = next_run_dir()
        log(f"[{i}/{len(RUNS)}] {run['label']} → {run_dir.name} (système={run['system']}, budget={run['budget']})")
        try:
            start = time.time()
            _, _, payload = run_optimization(
                cfg, system=run["system"], max_metric_calls=run["budget"], out_dir=run_dir, val_questions=VAL_QUESTIONS,
            )
            append_index(payload, run_dir, label=run["label"])
            log(f"  -> OK en {time.time() - start:.0f}s : seed={payload['all_scores'][0]:.3f} -> best={payload['best_score']:.3f}")
        except Exception as error:
            log(f"  -> ÉCHEC : {error!r} (run suivant)")

        credit = remaining_credit()
        if credit is not None:
            log(f"  Crédit OpenRouter restant : {credit:.3f} $")

    log(f"Batch terminé en {(time.time() - batch_start) / 60:.1f} min. Voir resultats_optim/index.jsonl pour le résumé.")


if __name__ == "__main__":
    sys.exit(main())
