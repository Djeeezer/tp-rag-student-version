"""Étape 03 du devoir J6 : branche `gepa.optimize_anything` sur nos prompts et notre fonction de score.

API réellement installée (`pip show gepa`) — différente de l'exemple du slide du cours (qui citait
`OptimizeAnythingConfig`, absente de cette version) : la config se fait via `GEPAConfig(engine=..., reflection=...)`.
Vérifié par inspection directe du paquet avant d'écrire ce module.

Point important : le registre de prompts (`prompts.PROMPT_REGISTRY`) est un état global partagé. GEPA parallélise
ses évaluations par défaut (`EngineConfig.parallel=True`, `max_workers=12`) : deux évaluations concurrentes
écraseraient mutuellement leurs prompts candidats. On force donc `parallel=False` ici — c'est plus lent, mais
correct. Une parallélisation sûre demanderait de faire recevoir le candidat en paramètre explicite à chaque
nœud du graphe plutôt que de le lire dans un registre global (refactor plus invasif, hors de portée ici).
"""

import json
import time
from pathlib import Path

import numpy as np
from gepa.optimize_anything import EngineConfig, GEPAConfig, ReflectionConfig, optimize_anything

from . import config as cfg_module
from . import scoring
from .prompts import PROMPT_REGISTRY, get_prompt, set_prompt
from .questions import QUESTIONS
from .targets import OptimConfig
from .workflow import run_single, run_team

# Même famille de modèle que l'équipe d'agents : coût prévisible, et on sait déjà qu'il suit bien les consignes
# de format une fois le raisonnement caché désactivé (cf. llm.generate).
REFLECTION_MODEL = f"openrouter/{cfg_module.MODEL_NAME}"
REFLECTION_LM_KWARGS = {"max_tokens": 2000, "extra_body": {"reasoning": {"enabled": False, "exclude": True}}}

SYSTEM_RUNNERS = {
    "référence": lambda question: run_single(question),
    "équipe faits": lambda question: run_team(question, transmission="faits"),
    "équipe brut": lambda question: run_team(question, transmission="brut"),
}


def _apply_candidate(candidate: dict) -> dict:
    """Applique un candidat (prompts) au registre ; renvoie les valeurs précédentes pour restauration."""
    previous = {}
    for name, value in candidate.items():
        previous[name] = get_prompt(name)
        set_prompt(name, value)
    return previous


def _restore(previous: dict) -> None:
    for name, value in previous.items():
        set_prompt(name, value)


def default_human_feedback_cb(candidate, score, feedback):
    """Implémentation CLI du point 4 (devoir, étape 02) : un humain peut éditer le feedback avant l'optimiseur."""
    print(f"\n--- Candidat (score={score:.2f}) ---")
    for name, value in candidate.items():
        print(f"[{name}]\n{value[:300]}\n")
    print(f"Feedback automatique :\n{feedback}\n")
    edited = input("Éditer le feedback (Entrée pour garder tel quel, 'skip' pour l'ignorer) : ").strip()
    if edited.lower() == "skip":
        return ""
    return edited or feedback


def make_evaluator(system_name, scoring_choice, human_feedback_mode="jamais", human_feedback_cb=None):
    """Construit `evaluator(candidate, example) -> (score, feedback)`, attendu par `optimize_anything`."""
    runner = SYSTEM_RUNNERS[system_name]

    def evaluator(candidate, example):
        previous = _apply_candidate(candidate)
        try:
            output = runner(example["question"])
            note = output["note"]
            precision, detail = scoring.citation_precision(note)
            coverage = scoring.fact_coverage(note, example["facts"])
        finally:
            _restore(previous)  # le candidat ne doit jamais fuiter vers l'évaluation suivante

        value = {
            "précision des citations": precision,
            "couverture des faits": coverage,
            "combiné (moyenne précision + couverture)": float(np.nanmean([precision, coverage])),
        }[scoring_choice]

        lines = [f"précision citations={precision:.2f}", f"couverture faits={coverage:.2f}"]
        rejected = detail[~detail["supported"]] if len(detail) else detail
        for row in rejected.itertuples():
            lines.append(f"citation rejetée « {row.phrase[:100]} » [{row.citation}] : {row.reason}")
        feedback = "\n".join(lines)

        if human_feedback_mode != "jamais" and human_feedback_cb is not None:
            feedback = human_feedback_cb(candidate, value, feedback) or feedback
        # GEPA attend un dict pour le side_info (pas une chaîne brute) : `dict(side_info)` sinon lève une erreur.
        return value, {"feedback": feedback, "precision": precision, "couverture": coverage}

    return evaluator


def pick_candidate_interactively(result):
    """Point 5 (devoir, étape 02) : un humain choisit le candidat retenu parmi ceux proposés."""
    print("\n=== Choix du candidat ===")
    for i, (candidate, score) in enumerate(zip(result.candidates, result.val_aggregate_scores)):
        preview = next(iter(candidate.values()), "")[:150].replace("\n", " ")
        print(f"[{i}] score={score:.2f} : {preview}")
    choice = input(f"Numéro du candidat à retenir (0-{len(result.candidates) - 1}, Entrée = meilleur score) : ").strip()
    if not choice:
        return best_index(result)
    return int(choice)


def best_index(result):
    return max(range(len(result.val_aggregate_scores)), key=lambda i: result.val_aggregate_scores[i])


def run_optimization(optim_config: OptimConfig, system="équipe faits", max_metric_calls=None, out_dir=Path("resultats_optim")):
    """Lance GEPA sur les cibles de `optim_config`. Renvoie `(result, best_idx, payload)` ; écrit `results.json`."""
    optim_config.validate()
    seed_candidate = {name: get_prompt(name) for name in optim_config.targets if name in PROMPT_REGISTRY}
    if not seed_candidate:
        raise ValueError(
            "Aucune cible de type prompt sélectionnée : GEPA optimise du texte, pas les variables "
            f"numériques ({', '.join(optim_config.targets) or '(aucune)'})."
        )

    dataset = [QUESTIONS[n - 1] for n in optim_config.questions]
    human_cb = default_human_feedback_cb if optim_config.human_feedback_mode != "jamais" else None
    evaluator = make_evaluator(system, optim_config.scoring, optim_config.human_feedback_mode, human_cb)

    gepa_config = GEPAConfig(
        engine=EngineConfig(
            parallel=False, max_workers=1,  # le registre de prompts est un état global partagé (voir docstring)
            max_metric_calls=max_metric_calls or max(8, len(dataset) * 4), display_progress_bar=True,
        ),
        reflection=ReflectionConfig(reflection_lm=REFLECTION_MODEL, reflection_lm_kwargs=REFLECTION_LM_KWARGS),
    )

    start = time.time()
    result = optimize_anything(seed_candidate=seed_candidate, evaluator=evaluator, dataset=dataset, config=gepa_config)
    idx = pick_candidate_interactively(result) if optim_config.human_selection_mode == "toujours" else best_index(result)

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": optim_config.to_dict(),
        "system": system,
        "seed_candidate": seed_candidate,
        "best_candidate": result.candidates[idx],
        "best_score": result.val_aggregate_scores[idx],
        "all_scores": result.val_aggregate_scores,
        "total_metric_calls": result.total_metric_calls,
        "elapsed_seconds": time.time() - start,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return result, idx, payload
