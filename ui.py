"""Étapes 02 et 03 du devoir J6 : interface de configuration ET de lancement de l'optimisation.

Dérivée du guide UI de Trace-Bench (https://github.com/AgentOpt/Trace-Bench/blob/main/docs/ui-guide.md). Couvre :
    1. cible d'optimisation (prompt, variable)
    2. méthode de scoring
    3. méthode de feedback (+ suggestion d'une nouvelle)
    4. intervention humaine pour le feedback (+ saisie du feedback quand nécessaire)
    5. intervention humaine pour la sélection entre candidats
    6. lancement réel de GEPA (étape 03) sur la config ci-dessus

Lancement : `python ui.py` (ouvre sur http://127.0.0.1:7860).
"""

import dataclasses
import json
from pathlib import Path

import gradio as gr

from optim_agent import retrieval
from optim_agent.optimize import SYSTEM_RUNNERS, run_optimization
from optim_agent.targets import (
    FEEDBACK_CATALOG,
    HUMAN_FEEDBACK_MODES,
    HUMAN_SELECTION_MODES,
    SCORING_CATALOG,
    TARGET_CATALOG,
    VARIABLE_TARGETS,
    OptimConfig,
    target_value,
)

CONFIG_DIR = Path("optim_configs")
RESULTS_DIR = Path("resultats_optim")

print("Chargement du corpus (nécessaire avant toute optimisation)...")
retrieval.load_corpus()


def build_config(targets, scoring, feedback, custom_feedback, human_feedback_mode, human_selection_mode, questions_text):
    try:
        questions = [int(n.strip()) for n in questions_text.split(",") if n.strip()]
        feedback_label = feedback if not custom_feedback.strip() else f"personnalisé : {custom_feedback.strip()}"
        cfg = OptimConfig(
            targets=targets or [], scoring=scoring, feedback=feedback_label,
            human_feedback_mode=human_feedback_mode, human_selection_mode=human_selection_mode,
            questions=questions or [1],
        )
        if feedback_label not in FEEDBACK_CATALOG:
            FEEDBACK_CATALOG[feedback_label] = custom_feedback.strip()  # méthode suggérée (point 3), enregistrée pour l'UI
        else:
            cfg.validate()
        payload = cfg.to_dict()
        return json.dumps(payload, ensure_ascii=False, indent=2), gr.update(visible=bool(targets))
    except Exception as error:
        return f"Erreur : {error}", gr.update(visible=False)


def show_target_value(targets):
    if not targets:
        return ""
    lines = []
    for name in targets:
        value = target_value(name)
        lines.append(f"### `{name}`\n```\n{value}\n```")
    return "\n\n".join(lines)


def _next_run_dir():
    """Un dossier par run (resultats_optim/run_001, run_002, ...) pour ne jamais écraser un run précédent."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(p for p in RESULTS_DIR.glob("run_*") if p.is_dir())
    next_id = int(existing[-1].name.split("_")[1]) + 1 if existing else 1
    return RESULTS_DIR / f"run_{next_id:03d}"


def _append_index(payload, run_dir):
    """Une ligne par run dans resultats_optim/index.jsonl : sert à comparer tous les runs à l'étape 04 (benchmark)
    sans avoir à rouvrir chaque results.json un par un."""
    entry = {
        "run_dir": str(run_dir),
        "system": payload["system"],
        "targets": payload["config"]["targets"],
        "scoring": payload["config"]["scoring"],
        "human_feedback_mode": payload["config"]["human_feedback_mode"],
        "human_selection_mode": payload["config"]["human_selection_mode"],
        "questions": payload["config"]["questions"],
        "seed_score": payload["all_scores"][0] if payload["all_scores"] else None,
        "best_score": payload["best_score"],
        "chosen_by": payload.get("chosen_by", "automatique (meilleur score)"),
        "total_metric_calls": payload["total_metric_calls"],
        "elapsed_seconds": payload["elapsed_seconds"],
    }
    with open(RESULTS_DIR / "index.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def save_config(config_json, manual_feedback):
    CONFIG_DIR.mkdir(exist_ok=True)
    try:
        payload = json.loads(config_json)
    except json.JSONDecodeError as error:
        return f"Config invalide, non enregistrée : {error}"
    if manual_feedback.strip():
        payload["human_feedback_text"] = manual_feedback.strip()  # point 4 : saisie du feedback quand le mode l'exige
    existing = sorted(CONFIG_DIR.glob("run_*.json"))
    next_id = int(existing[-1].stem.split("_")[1]) + 1 if existing else 1
    path = CONFIG_DIR / f"run_{next_id:03d}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return f"Enregistré : {path}"


def launch_optimization(targets, scoring, feedback, custom_feedback, human_feedback_mode,
                         human_selection_mode, questions_text, system, budget):
    """Construit la config courante et lance réellement GEPA (étape 03). Bloquant : un seul run à la fois."""
    try:
        questions = [int(n.strip()) for n in questions_text.split(",") if n.strip()]
        feedback_label = feedback if not custom_feedback.strip() else f"personnalisé : {custom_feedback.strip()}"
        cfg = OptimConfig(
            targets=targets or [], scoring=scoring, feedback=feedback_label,
            human_feedback_mode=human_feedback_mode, human_selection_mode=human_selection_mode,
            questions=questions or [1],
        )
        cfg.validate()
    except Exception as error:
        yield f"❌ Config invalide : {error}", gr.update(visible=False), gr.update(visible=False), None
        return

    if cfg.human_feedback_mode != "jamais":
        yield (
            f"⚠️ Ce bouton ne gère que le mode de feedback « jamais » (automatique). Le mode « {cfg.human_feedback_mode} » "
            "demande de relire/éditer le feedback entre chaque appel (via `input()`), ce qui suppose un terminal "
            "interactif — incompatible avec un clic de bouton qui bloque la page pendant tout le run. Pour ce mode, "
            "lance `run_optimization(...)` depuis un script exécuté dans un terminal.",
            gr.update(visible=False), gr.update(visible=False), None,
        )
        return

    yield (
        f"⏳ Optimisation en cours — système « {system} », budget = {int(budget)} appels métrique sur "
        f"{len(cfg.questions)} question(s). Le détail des itérations GEPA s'affiche dans le terminal où "
        "`python ui.py` a été lancé. Ça peut prendre plusieurs minutes, la page reste bloquée pendant ce temps.",
        gr.update(visible=False), gr.update(visible=False), None,
    )

    # Le choix humain du candidat (point 5) se fait après coup via l'UI, pas via input() : sinon ça bloquerait
    # le run côté terminal sans qu'on puisse y répondre depuis le navigateur.
    run_cfg = cfg if cfg.human_selection_mode != "toujours" else dataclasses.replace(cfg, human_selection_mode="jamais")
    run_dir = _next_run_dir()
    try:
        result, idx, payload = run_optimization(run_cfg, system=system, max_metric_calls=int(budget), out_dir=run_dir)
    except Exception as error:
        yield f"❌ Échec de l'optimisation : {error}", gr.update(visible=False), gr.update(visible=False), None
        return

    payload["config"]["human_selection_mode"] = cfg.human_selection_mode
    state = {"result": result, "payload": payload, "run_dir": run_dir}

    if cfg.human_selection_mode == "toujours":
        choices = [f"[{i}] score={s:.3f}" for i, s in enumerate(result.val_aggregate_scores)]
        status = (
            f"✅ Terminé ({run_dir.name}) : {payload['total_metric_calls']} appels métrique, {len(result.candidates)} "
            f"candidats évalués en {payload['elapsed_seconds']:.0f}s. Choisis le candidat à retenir ci-dessous (point 5)."
        )
        yield status, gr.update(choices=choices, value=choices[idx], visible=True), gr.update(visible=True), state
    else:
        _append_index(payload, run_dir)
        name = next(iter(payload["best_candidate"]))
        preview = payload["best_candidate"][name][:400]
        status = (
            f"✅ Terminé ({run_dir.name}) : meilleur score = {payload['best_score']:.3f} sur {payload['total_metric_calls']} "
            f"appels métrique ({payload['elapsed_seconds']:.0f}s).\n\nMeilleur `{name}` :\n```\n{preview}\n```\n\n"
            f"Écrit dans `{run_dir}/results.json` (et résumé ajouté à `{RESULTS_DIR}/index.jsonl`)."
        )
        yield status, gr.update(visible=False), gr.update(visible=False), state


def confirm_pick(choice_label, state):
    if not state or not choice_label:
        return "Aucun résultat à valider : lance d'abord une optimisation."
    idx = int(choice_label.split("]")[0].lstrip("["))
    result = state["result"]
    run_dir = state["run_dir"]
    payload = dict(state["payload"])
    payload["best_candidate"] = result.candidates[idx]
    payload["best_score"] = result.val_aggregate_scores[idx]
    payload["chosen_by"] = "humain (via l'interface)"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _append_index(payload, run_dir)
    name = next(iter(payload["best_candidate"]))
    preview = payload["best_candidate"][name][:400]
    return (f"✅ Candidat {idx} retenu (score={payload['best_score']:.3f}).\n\n`{name}` :\n```\n{preview}\n```\n\n"
            f"`{run_dir}/results.json` mis à jour, résumé ajouté à `{RESULTS_DIR}/index.jsonl`.")


with gr.Blocks(title="Optimisation de l'équipe RAG — configuration") as demo:
    gr.Markdown("# Configurer un run d'optimisation (étape 02 — devoir J6)")
    gr.Markdown("Cette page construit la configuration ; l'optimisation elle-même (GEPA/OpenTrace) est l'étape 03.")

    with gr.Row():
        with gr.Column():
            gr.Markdown("### 1 · Cible(s) d'optimisation")
            all_targets = {**TARGET_CATALOG, **VARIABLE_TARGETS}
            target_choice = gr.CheckboxGroup(
                choices=[(f"{k} — {v}", k) for k, v in all_targets.items()],
                value=["writer_role"], label="Prompts et variables à optimiser",
            )
            target_preview = gr.Markdown()

            gr.Markdown("### 2 · Méthode de scoring")
            scoring_choice = gr.Radio(choices=list(SCORING_CATALOG), value="combiné (moyenne précision + couverture)", label="Score")

            gr.Markdown("### 3 · Méthode de feedback")
            feedback_choice = gr.Radio(choices=list(FEEDBACK_CATALOG), value="texte libre du juge", label="Feedback transmis à l'optimiseur")
            custom_feedback = gr.Textbox(label="Suggérer une nouvelle méthode (laisser vide sinon)", placeholder="ex. : diff entre la note et la meilleure note précédente")

        with gr.Column():
            gr.Markdown("### 4 · Intervention humaine — feedback")
            human_feedback_choice = gr.Radio(choices=list(HUMAN_FEEDBACK_MODES), value="jamais", label="Quand un humain relit/édite le feedback")
            manual_feedback = gr.Textbox(label="Feedback humain (si le mode l'exige)", lines=3, placeholder="Saisir ici la remarque humaine sur le dernier candidat")

            gr.Markdown("### 5 · Intervention humaine — sélection")
            human_selection_choice = gr.Radio(choices=list(HUMAN_SELECTION_MODES), value="jamais", label="Qui choisit le candidat retenu")

            gr.Markdown("### Questions concernées")
            questions_box = gr.Textbox(value="1, 2, 3", label="Numéros de questions (1-11), séparés par des virgules")

            config_preview = gr.Code(label="Configuration (format results.json)", language="json")
            save_btn = gr.Button("Enregistrer cette configuration")
            save_status = gr.Markdown()

    gr.Markdown("---")
    gr.Markdown("### 6 · Lancer l'optimisation (étape 03 — vrais appels à l'API, ça prend du temps)")
    with gr.Row():
        system_choice = gr.Radio(choices=list(SYSTEM_RUNNERS), value="équipe faits", label="Système RAG évalué")
        budget_box = gr.Number(value=12, precision=0, label="Budget (nb d'appels à la fonction de score)")
    gr.Markdown(
        "Repère de coût/temps mesuré sur ce PC : ~8 appels pour 1 question ≈ 10 minutes. "
        "Le budget et le nombre de questions se multiplient directement dans le temps d'attente."
    )
    run_btn = gr.Button("🚀 Lancer l'optimisation", variant="primary")
    run_status = gr.Markdown()
    candidate_picker = gr.Dropdown(label="Candidat à retenir", visible=False)
    confirm_pick_btn = gr.Button("Valider ce candidat", visible=False)
    run_state = gr.State()

    inputs = [target_choice, scoring_choice, feedback_choice, custom_feedback, human_feedback_choice, human_selection_choice, questions_box]
    for component in inputs:
        component.change(build_config, inputs=inputs, outputs=[config_preview, target_preview])
    target_choice.change(show_target_value, inputs=[target_choice], outputs=[target_preview])
    save_btn.click(save_config, inputs=[config_preview, manual_feedback], outputs=[save_status])

    run_btn.click(
        launch_optimization,
        inputs=inputs + [system_choice, budget_box],
        outputs=[run_status, candidate_picker, confirm_pick_btn, run_state],
    )
    confirm_pick_btn.click(confirm_pick, inputs=[candidate_picker, run_state], outputs=[run_status])

    demo.load(build_config, inputs=inputs, outputs=[config_preview, target_preview])
    demo.load(show_target_value, inputs=[target_choice], outputs=[target_preview])


if __name__ == "__main__":
    demo.launch()
