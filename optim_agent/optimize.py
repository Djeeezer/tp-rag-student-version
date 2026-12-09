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


def default_human_feedback_cb(candidate, score, feedback, note="", question=""):
    """Implémentation CLI du point 4 (devoir, étape 02) : un humain peut éditer le feedback avant l'optimiseur.

    Le feedback édité ici est ce que lira le LLM de réflexion pour réécrire le prompt — il ne voit PAS la note
    produite, seulement le prompt actuel + ce texte. D'où l'intérêt de montrer la note ici : sans la lire, un
    humain ne peut pas juger si le feedback automatique (précision/couverture) raconte bien ce qui s'est passé.
    """
    print("\n" + "=" * 70, flush=True)
    print(f"Question posée : {question}", flush=True)
    print(f"\n--- Candidat évalué (score={score:.2f}) ---", flush=True)
    for name, value in candidate.items():
        print(f"[{name}]\n{value[:400]}\n", flush=True)
    print(f"--- Note produite par ce candidat ---\n{note[:1500]}\n", flush=True)
    print(f"--- Feedback automatique (ce que lira le réflecteur) ---\n{feedback}\n", flush=True)
    print("=" * 70, flush=True)
    edited = input(
        "Éditer le feedback envoyé au réflecteur (Entrée pour garder tel quel, 'skip' pour l'ignorer) : "
    ).strip()
    if edited.lower() == "skip":
        return ""
    return edited or feedback


def make_evaluator(system_name, scoring_choice, human_feedback_mode="jamais", human_feedback_cb=None,
                    human_feedback_turns=3):
    """Construit `evaluator(candidate, example) -> (score, feedback)`, attendu par `optimize_anything`.

    `human_feedback_turns` : pour le mode "début puis auto", nombre d'appels où l'humain intervient avant
    de basculer automatiquement en "jamais". Sans ce compteur, "début puis auto" se comportait exactement
    comme "toujours" (l'humain était sollicité à chaque appel, sans jamais s'arrêter) — repéré en pratique.
    """
    runner = SYSTEM_RUNNERS[system_name]
    calls_made = {"n": 0}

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

        calls_made["n"] += 1
        intervene = human_feedback_mode == "toujours" or (
            human_feedback_mode == "début puis auto" and calls_made["n"] <= human_feedback_turns
        )
        if intervene and human_feedback_cb is not None:
            if human_feedback_mode == "début puis auto":
                print(f"\n(intervention {calls_made['n']}/{human_feedback_turns}, puis passage en automatique)", flush=True)
            feedback = human_feedback_cb(candidate, value, feedback, note, example["question"]) or feedback
        elif human_feedback_mode == "début puis auto" and calls_made["n"] == human_feedback_turns + 1:
            print(f"\n(bascule en automatique : {human_feedback_turns} interventions faites, feedback non édité désormais)\n", flush=True)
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


def run_optimization(optim_config: OptimConfig, system="équipe faits", max_metric_calls=None,
                      out_dir=Path("resultats_optim"), val_questions=None, human_feedback_turns=3,
                      human_feedback_cb=None):
    """Lance GEPA sur les cibles de `optim_config`. Renvoie `(result, best_idx, payload)` ; écrit `results.json`.

    `val_questions` : numéros de questions tenues à part pour la validation (mode « Generalization » de GEPA,
    cf. doc de `optimize_anything`). Sans ça, `optim_config.questions` sert à la fois d'entraînement ET de
    validation (mode « Multi-Task Search ») — avec 1 seule question, train = val = test, ce qui est exactement
    le biais de « réglage sur le test » que la slide du cours met en garde. `val_questions` corrige ça.

    `human_feedback_cb` : callback optionnel pour la relecture humaine du feedback (point 4). Par défaut
    `default_human_feedback_cb`, basé sur `input()` (terminal). L'UI (`ui.py`, section 7) passe ici son propre
    callback basé sur des files d'attente, pour afficher la demande et la réponse dans le navigateur au lieu
    de bloquer un terminal auquel l'UI n'a pas accès.
    """
    optim_config.validate()
    seed_candidate = {name: get_prompt(name) for name in optim_config.targets if name in PROMPT_REGISTRY}
    if not seed_candidate:
        raise ValueError(
            "Aucune cible de type prompt sélectionnée : GEPA optimise du texte, pas les variables "
            f"numériques ({', '.join(optim_config.targets) or '(aucune)'})."
        )

    dataset = [QUESTIONS[n - 1] for n in optim_config.questions]
    valset = [QUESTIONS[n - 1] for n in val_questions] if val_questions else None
    if human_feedback_cb is None:
        human_feedback_cb = default_human_feedback_cb if optim_config.human_feedback_mode != "jamais" else None
    evaluator = make_evaluator(system, optim_config.scoring, optim_config.human_feedback_mode, human_feedback_cb, human_feedback_turns)

    gepa_config = GEPAConfig(
        engine=EngineConfig(
            parallel=False, max_workers=1,  # le registre de prompts est un état global partagé (voir docstring)
            max_metric_calls=max_metric_calls or max(8, len(dataset) * 4),
            # La barre de progression (tqdm, \r) s'emmêle visuellement avec les print()/input() de la relecture
            # humaine du feedback : désactivée dès que ce mode est actif pour que l'invite reste lisible.
            display_progress_bar=(optim_config.human_feedback_mode == "jamais"),
        ),
        reflection=ReflectionConfig(reflection_lm=REFLECTION_MODEL, reflection_lm_kwargs=REFLECTION_LM_KWARGS),
    )

    start = time.time()
    result = optimize_anything(
        seed_candidate=seed_candidate, evaluator=evaluator, dataset=dataset, valset=valset, config=gepa_config,
    )
    idx = pick_candidate_interactively(result) if optim_config.human_selection_mode == "toujours" else best_index(result)

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": {**optim_config.to_dict(), "val_questions": val_questions},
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


def next_run_dir(results_dir=Path("resultats_optim")):
    """Réserve immédiatement un dossier run_NNN (le crée tout de suite, pas seulement son nom calculé) :
    indispensable pour que deux process lancés en parallèle (ex. une démo interactive + le batch nocturne)
    ne choisissent jamais le même dossier. `Path.mkdir(exist_ok=False)` est atomique au niveau du système de
    fichiers : si un autre process vient de prendre ce numéro, on l'obtient en FileExistsError et on retente
    avec le suivant, au lieu de se fier à un scan (`glob`) qui peut être périmé entre deux process."""
    results_dir.mkdir(parents=True, exist_ok=True)
    next_id = 1
    while True:
        candidate = results_dir / f"run_{next_id:03d}"
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            next_id += 1


def append_index(payload, run_dir, results_dir=Path("resultats_optim"), label=None):
    """Une ligne par run dans resultats_optim/index.jsonl : sert à comparer tous les runs (étape 04, benchmark)
    sans avoir à rouvrir chaque results.json un par un. `label`, quand fourni (run_batch.py), permet de savoir
    quels runs ont déjà réussi pour reprendre un batch interrompu sans repayer les mêmes appels API."""
    entry = {
        "label": label,
        "run_dir": str(run_dir),
        "system": payload["system"],
        "targets": payload["config"]["targets"],
        "scoring": payload["config"]["scoring"],
        "human_feedback_mode": payload["config"]["human_feedback_mode"],
        "human_selection_mode": payload["config"]["human_selection_mode"],
        "questions": payload["config"]["questions"],
        "val_questions": payload["config"].get("val_questions"),
        "seed_score": payload["all_scores"][0] if payload["all_scores"] else None,
        "best_score": payload["best_score"],
        "chosen_by": payload.get("chosen_by", "automatique (meilleur score)"),
        "total_metric_calls": payload["total_metric_calls"],
        "elapsed_seconds": payload["elapsed_seconds"],
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "index.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
