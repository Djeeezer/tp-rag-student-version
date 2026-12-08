"""Démo interactive des points 4 et 5 du devoir (intervention humaine) — à lancer CE SOIR, avant le batch
nocturne (run_batch.py), car ces deux modes bloquent sur input() et ne peuvent pas tourner sans supervision.

Deux runs courts et peu coûteux (budget réduit, 1 question d'entraînement) :
  1. human_feedback_mode="toujours"  : tu relis/édites le feedback envoyé au LLM de réflexion à chaque itération.
  2. human_selection_mode="toujours" : à la fin, tu choisis toi-même le candidat retenu parmi ceux du front
     de Pareto, au lieu de prendre automatiquement le meilleur score.

Chaque run a son propre dossier (resultats_optim/run_NNN/) et une ligne dans resultats_optim/index.jsonl,
donc ces runs apparaissent dans le même tableau de comparaison que ceux du batch nocturne.

Lancement : .venv/bin/python run_human_demo.py
"""

from optim_agent import retrieval
from optim_agent.optimize import append_index, next_run_dir, run_optimization
from optim_agent.targets import OptimConfig

TRAIN_QUESTIONS = [1]
VAL_QUESTIONS = [5]
BUDGET = 6


def run(label, **overrides):
    print(f"\n=== {label} ===")
    defaults = dict(
        targets=["writer_role"], scoring="combiné (moyenne précision + couverture)", feedback="texte libre du juge",
        human_feedback_mode="jamais", human_selection_mode="jamais", questions=TRAIN_QUESTIONS,
    )
    defaults.update(overrides)
    cfg = OptimConfig(**defaults)
    run_dir = next_run_dir()
    _, _, payload = run_optimization(cfg, system="équipe faits", max_metric_calls=BUDGET, out_dir=run_dir, val_questions=VAL_QUESTIONS)
    payload["chosen_by"] = "humain (feedback)" if cfg.human_feedback_mode != "jamais" else payload.get("chosen_by", "humain (sélection)")
    append_index(payload, run_dir)
    print(f"-> {run_dir}/results.json (best={payload['best_score']:.3f})")


if __name__ == "__main__":
    retrieval.load_corpus()
    run("1. Intervention humaine sur le FEEDBACK (point 4)", human_feedback_mode="toujours")
    run("2. Intervention humaine sur la SÉLECTION du candidat (point 5)", human_selection_mode="toujours")
    print("\nFait. Les deux runs sont dans resultats_optim/index.jsonl, comparables au batch 'jamais/jamais'.")
