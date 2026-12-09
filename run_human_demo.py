"""Démo interactive des points 4 et 5 du devoir (intervention humaine) — à lancer AVANT le batch nocturne
(run_batch.py), car ces modes bloquent sur input() et ne peuvent pas tourner sans supervision.

Trois runs courts (budget réduit, 1 question d'entraînement), couvrant les 3 modes du catalogue
(HUMAN_FEEDBACK_MODES) + la sélection humaine :
  1. human_feedback_mode="toujours"        : tu relis/édites le feedback à CHAQUE itération.
  2. human_feedback_mode="début puis auto" : tu interviens sur les FEEDBACK_TURNS premiers appels, puis ça
     bascule automatiquement en "jamais" — à distinguer de "toujours" (bug corrigé : les deux se comportaient
     pareil avant).
  3. human_selection_mode="toujours"       : à la fin, tu choisis toi-même le candidat retenu parmi ceux du
     front de Pareto, au lieu de prendre automatiquement le meilleur score.

Chaque run a son propre dossier (resultats_optim/run_NNN/) et une ligne dans resultats_optim/index.jsonl,
donc ces runs apparaissent dans le même tableau de comparaison que ceux du batch nocturne.

Coût : chaque run consomme du budget sur la clé OpenRouter (plafond total, cf. incident de cette nuit) —
vérifie qu'il te reste du crédit avant de lancer.

Lancement : .venv/bin/python run_human_demo.py
"""

from optim_agent import retrieval
from optim_agent.optimize import append_index, next_run_dir, run_optimization
from optim_agent.targets import OptimConfig

TRAIN_QUESTIONS = [1]
VAL_QUESTIONS = [5]
BUDGET = 6
FEEDBACK_TURNS = 2  # pour le mode "début puis auto" : nombre d'interventions avant de passer en automatique


def run(label, chosen_by, run_kwargs=None, **overrides):
    print(f"\n=== {label} ===")
    defaults = dict(
        targets=["writer_role"], scoring="combiné (moyenne précision + couverture)", feedback="texte libre du juge",
        human_feedback_mode="jamais", human_selection_mode="jamais", questions=TRAIN_QUESTIONS,
    )
    defaults.update(overrides)
    cfg = OptimConfig(**defaults)
    run_dir = next_run_dir()
    _, _, payload = run_optimization(
        cfg, system="équipe faits", max_metric_calls=BUDGET, out_dir=run_dir, val_questions=VAL_QUESTIONS,
        **(run_kwargs or {}),
    )
    payload["chosen_by"] = chosen_by
    append_index(payload, run_dir, label=label)
    print(f"-> {run_dir}/results.json (best={payload['best_score']:.3f})")


if __name__ == "__main__":
    retrieval.load_corpus()
    run("1. Intervention humaine sur le FEEDBACK — toujours (point 4)", "humain (feedback, toujours)",
        human_feedback_mode="toujours")
    run("2. Intervention humaine sur le FEEDBACK — début puis auto (point 4)", "humain (feedback, début puis auto)",
        human_feedback_mode="début puis auto", run_kwargs={"human_feedback_turns": FEEDBACK_TURNS})
    run("3. Intervention humaine sur la SÉLECTION du candidat (point 5)", "humain (sélection)",
        human_selection_mode="toujours")
    print("\nFait. Les 3 runs sont dans resultats_optim/index.jsonl, comparables au batch 'jamais/jamais'.")
