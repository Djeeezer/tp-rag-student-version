"""Étape 02 du devoir J6 : interface de configuration de l'optimisation.

Dérivée du guide UI de Trace-Bench (https://github.com/AgentOpt/Trace-Bench/blob/main/docs/ui-guide.md) : cette
interface ne fait QUE construire et enregistrer une configuration (`OptimConfig`) — elle ne lance pas encore
l'optimisation (étape 03). Elle couvre les 5 points demandés :
    1. cible d'optimisation (prompt, variable)
    2. méthode de scoring
    3. méthode de feedback (+ suggestion d'une nouvelle)
    4. intervention humaine pour le feedback (+ saisie du feedback quand nécessaire)
    5. intervention humaine pour la sélection entre candidats

Lancement : `python ui.py` (ouvre sur http://127.0.0.1:7860).
"""

import json
from pathlib import Path

import gradio as gr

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

    inputs = [target_choice, scoring_choice, feedback_choice, custom_feedback, human_feedback_choice, human_selection_choice, questions_box]
    for component in inputs:
        component.change(build_config, inputs=inputs, outputs=[config_preview, target_preview])
    target_choice.change(show_target_value, inputs=[target_choice], outputs=[target_preview])
    save_btn.click(save_config, inputs=[config_preview, manual_feedback], outputs=[save_status])

    demo.load(build_config, inputs=inputs, outputs=[config_preview, target_preview])
    demo.load(show_target_value, inputs=[target_choice], outputs=[target_preview])


if __name__ == "__main__":
    demo.launch()
