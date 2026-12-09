"""Étapes 02 et 03 du devoir J6 : interface de configuration ET de lancement de l'optimisation.

Dérivée du guide UI de Trace-Bench (https://github.com/AgentOpt/Trace-Bench/blob/main/docs/ui-guide.md). Couvre :
    1. cible d'optimisation (prompt, variable)
    2. méthode de scoring
    3. méthode de feedback (+ suggestion d'une nouvelle)
    4. intervention humaine pour le feedback (+ saisie du feedback quand nécessaire)
    5. intervention humaine pour la sélection entre candidats
    6. lancement réel de GEPA (étape 03) sur la config ci-dessus, en mode automatique (human_*="jamais")
    7. boucle avec feedback humain EN DIRECT dans l'UI (human_feedback_mode="toujours"/"début puis auto")

Lancement : `python ui.py` (ouvre sur http://127.0.0.1:7860).
"""

import dataclasses
import html
import json
import queue
import threading
import time
from pathlib import Path

import gradio as gr

from optim_agent import retrieval
from optim_agent.optimize import SYSTEM_RUNNERS, append_index, next_run_dir, run_optimization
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


def make_ui_feedback_cb(to_ui, from_ui):
    """Callback de feedback humain pour l'UI : remplace `default_human_feedback_cb` (qui utilise `input()`,
    impossible à exposer dans un navigateur). Au lieu de bloquer sur un terminal, pose l'info sur `to_ui`
    (lue par le générateur qui pilote l'UI) et attend la réponse sur `from_ui` (écrite par le bouton
    « Valider ce feedback »). Tourne dans le thread d'arrière-plan de l'optimisation, pas dans celui de Gradio."""
    def cb(candidate, score, feedback, note="", question=""):
        to_ui.put({
            "type": "feedback_request", "candidate": dict(candidate), "score": score,
            "feedback": feedback, "note": note, "question": question,
        })
        answer = from_ui.get()  # bloque CE thread (pas celui de Gradio) jusqu'au clic sur « Valider »
        if answer.strip().lower() == "skip":
            return ""
        return answer.strip() or feedback
    return cb


LIVE_CSS = """
<style>
@keyframes live-pulse { 0% { opacity: 1; } 50% { opacity: .25; } 100% { opacity: 1; } }
.live-dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:8px; vertical-align:middle; }
.live-dot.pulsing { animation: live-pulse 1.1s infinite; }
.live-card { border:1px solid var(--border-color-primary); border-radius:10px; padding:16px; }
.live-card-head {
    display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid var(--border-color-primary);
    padding-bottom:8px; margin-bottom:12px; font-weight:600;
}
.live-timer { font-size:0.85em; color:var(--body-text-color-subdued); font-weight:400; }
/* Non scopé à .live-card : utilisé aussi dans l'historique (render_history), qui est un conteneur séparé.
   white-space:pre-wrap + word-break : le texte complet s'affiche toujours, sans scroll interne ni débordement
   horizontal, même les longues citations/identifiants de documents sans espaces. */
.live-pre {
    background:var(--background-fill-secondary); padding:8px; border-radius:6px; white-space:pre-wrap;
    word-break:break-word; margin:4px 0 12px 0;
}
</style>
"""

_PHASES = {
    "start": ("Démarrage", "#f0ad4e", True),
    "working": ("⏳ L'équipe d'agents travaille", "#f0ad4e", True),
    "waiting_human": ("🧑 En attente de ton feedback", "#5bc0de", True),
    "done": ("✅ Terminé", "#5cb85c", False),
    "error": ("❌ Échec", "#d9534f", False),
}


def render_live_card(phase, elapsed, content_html, step_label=""):
    label, color, pulsing = _PHASES[phase]
    if step_label:
        label = f"{label} — {step_label}"
    dot_class = "live-dot pulsing" if pulsing else "live-dot"
    return (
        f'{LIVE_CSS}<div class="live-card">'
        f'<div class="live-card-head">'
        f'<span><span class="{dot_class}" style="background:{color};"></span>{label}</span>'
        f'<span class="live-timer">⏱ {elapsed:.0f}s</span>'
        f"</div>{content_html}</div>"
    )


def feedback_request_html(item):
    # Texte complet, non tronqué (demandé après coup) : même long, le CSS .live-pre (pre-wrap + break-word)
    # l'affiche en entier sans scroll interne ni débordement horizontal.
    candidate_html = "".join(
        f"<p><b>[{html.escape(name)}]</b></p><pre class='live-pre'>{html.escape(value)}</pre>"
        for name, value in item["candidate"].items()
    )
    return (
        f"<p><b>Question posée :</b> {html.escape(item['question'])}</p>"
        f"<p><b>Score du candidat évalué :</b> {item['score']:.3f}</p>"
        f"{candidate_html}"
        f"<p><b>Note produite par ce candidat :</b></p><pre class='live-pre'>{html.escape(item['note'])}</pre>"
        f"<p><b>Feedback automatique (ce que lira le réflecteur) :</b></p><pre class='live-pre'>{html.escape(item['feedback'])}</pre>"
    )


def render_history(history):
    """Historique dépliable des étapes passées — demandé après coup : sans ça, valider un feedback ne donnait
    aucune confirmation visible immédiate, et il était impossible de revoir une étape précédente une fois la
    suivante arrivée. Chaque étape reste consultable (repliée), la dernière est dépliée par défaut."""
    if not history:
        return ""
    n = len(history)
    blocks = []
    for h in history:
        answered = h["human_feedback"] is not None
        status = "✅ répondu" if answered else "⏳ en attente de ta réponse"
        fb_shown = html.escape(h["human_feedback"]) if answered else "<i>(pas encore répondu)</i>"
        open_attr = " open" if h["step"] == n else ""
        blocks.append(
            f'<details{open_attr} style="margin-bottom:8px; border:1px solid var(--border-color-primary); '
            f'border-radius:8px; padding:6px 12px;">'
            f'<summary style="cursor:pointer; font-weight:600;">Étape {h["step"]} — score {h["score"]:.3f} — {status}</summary>'
            f'<div style="margin-top:8px;">{h["content_html"]}'
            f"<p><b>Feedback humain envoyé :</b></p><pre class='live-pre'>{fb_shown}</pre></div>"
            f"</details>"
        )
    return LIVE_CSS + '<div style="margin-top:14px;">' + "".join(blocks) + "</div>"


def launch_optimization(targets, scoring, feedback, custom_feedback, human_feedback_mode, human_selection_mode,
                         questions_text, val_questions_text, system, budget, turns):
    """Lance GEPA (étape 03) dans un thread à part et streame la progression vers l'UI, quel que soit le mode
    choisi : un seul chemin pour les 4 combinaisons de human_feedback_mode x human_selection_mode (avant,
    deux interfaces séparées faisaient la même chose avec les mêmes paramètres — fusionné sur remarque de
    l'utilisateur). En automatique, on voit quand même la progression (battements de cœur + historique) ; si
    le feedback humain est actif, l'UI demande une réponse au bon moment ; si la sélection humaine est
    active, un sélecteur de candidat apparaît à la fin au lieu de finaliser tout seul.

    Le contenu affiché (question/candidat/note/feedback) est conservé dans `content_html` et réaffiché à
    CHAQUE yield, y compris les battements de cœur entre deux événements réels — sans ça, le battement de
    cœur (qui ne sert qu'à faire vivre le minuteur) écraserait le contenu que l'utilisateur est en train de
    lire/éditer, après seulement 2 secondes."""
    try:
        questions = [int(n.strip()) for n in questions_text.split(",") if n.strip()] or [1]
        val_questions = [int(n.strip()) for n in val_questions_text.split(",") if n.strip()] or None
        feedback_label = feedback if not custom_feedback.strip() else f"personnalisé : {custom_feedback.strip()}"
        cfg = OptimConfig(
            targets=targets or [], scoring=scoring, feedback=feedback_label,
            human_feedback_mode=human_feedback_mode, human_selection_mode=human_selection_mode,
            questions=questions,
        )
        cfg.validate()
    except Exception as error:
        yield (
            render_live_card("error", 0, f"<pre class='live-pre'>{html.escape(str(error))}</pre>"), "",
            gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), None,
        )
        return
    if not cfg.targets:
        yield (
            render_live_card("error", 0, "<p>Choisis au moins une cible.</p>"), "",
            gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), None,
        )
        return

    to_ui, from_ui = queue.Queue(), queue.Queue()
    run_dir = next_run_dir(RESULTS_DIR)
    outcome = {}
    # La sélection humaine (point 5) se gère après coup via l'UI (sélecteur affiché une fois le run terminé),
    # jamais via l'input() bloquant de pick_candidate_interactively : on force donc "jamais" pour l'appel
    # interne, et on garde cfg.human_selection_mode (la vraie valeur choisie) pour décider quoi afficher.
    run_cfg = cfg if cfg.human_selection_mode != "toujours" else dataclasses.replace(cfg, human_selection_mode="jamais")

    def worker():
        try:
            result, idx, payload = run_optimization(
                run_cfg, system=system, max_metric_calls=int(budget), out_dir=run_dir, val_questions=val_questions,
                human_feedback_turns=int(turns), human_feedback_cb=make_ui_feedback_cb(to_ui, from_ui),
            )
            outcome.update(result=result, idx=idx, payload=payload)
            to_ui.put({"type": "done"})
        except Exception as error:
            to_ui.put({"type": "error", "error": repr(error)})

    threading.Thread(target=worker, daemon=True).start()
    state = {"from_ui": from_ui, "waiting_for_human": False, "history": []}

    phase = "start"
    content_html = (
        f"<p>Système « {html.escape(system)} » · scoring « {html.escape(scoring)} » · "
        f"feedback humain « {html.escape(human_feedback_mode)} » · sélection humaine « {html.escape(human_selection_mode)} » · "
        f"budget={int(budget)}.</p><p>La progression s'affiche ici au fur et à mesure.</p>"
    )
    phase_start = time.time()
    yield (
        render_live_card(phase, 0, content_html), "",
        gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), state,
    )

    while True:
        try:
            item = to_ui.get(timeout=2)
        except queue.Empty:
            # Rien de nouveau : on rafraîchit quand même le minuteur, mais le contenu (content_html) reste
            # affiché à l'identique — sans ça, le battement de cœur écraserait le contenu que l'utilisateur
            # est en train de lire/éditer. On ne touche pas non plus à la visibilité de la zone de feedback
            # (gr.update() sans argument = aucun changement), au cas où l'utilisateur est en train d'y répondre.
            if state["waiting_for_human"]:
                phase = "waiting_human"
            elif phase in ("waiting_human", "start"):
                phase = "working"  # premier appel, ou l'utilisateur vient de valider : ça travaille
                phase_start = time.time()
            step_label = f"étape {len(state['history'])}/~{int(budget)}" if state["history"] else ""
            yield (
                render_live_card(phase, time.time() - phase_start, content_html, step_label), render_history(state["history"]),
                gr.update(), gr.update(), gr.update(), gr.update(), state,
            )
            continue

        if item["type"] == "feedback_request":
            phase = "waiting_human"
            state["waiting_for_human"] = True
            content_html = feedback_request_html(item)
            state["history"].append({
                "step": len(state["history"]) + 1, "score": item["score"],
                "content_html": content_html, "human_feedback": None,
            })
            phase_start = time.time()
            step_label = f"étape {len(state['history'])}/~{int(budget)} (budget approximatif, GEPA peut le dépasser un peu)"
            yield (
                render_live_card(phase, 0, content_html, step_label), render_history(state["history"]),
                gr.update(value="", visible=True, interactive=True), gr.update(visible=True, interactive=True),
                gr.update(visible=False), gr.update(visible=False), state,
            )

        elif item["type"] == "done":
            result, idx, payload = outcome["result"], outcome["idx"], outcome["payload"]
            payload["config"]["human_selection_mode"] = cfg.human_selection_mode
            if cfg.human_selection_mode == "toujours":
                choices = [f"[{i}] score={s:.3f}" for i, s in enumerate(result.val_aggregate_scores)]
                state["outcome"] = {"result": result, "payload": payload, "run_dir": run_dir}
                content_html = (
                    f"<p>{payload['total_metric_calls']} appels métrique, {len(result.candidates)} candidats évalués "
                    f"({len(state['history'])} étape(s) de feedback humain). Choisis le candidat à retenir ci-dessous (point 5).</p>"
                )
                yield (
                    render_live_card("done", time.time() - phase_start, content_html), render_history(state["history"]),
                    gr.update(visible=False), gr.update(visible=False),
                    gr.update(choices=choices, value=choices[idx], visible=True), gr.update(visible=True), state,
                )
            else:
                append_index(payload, run_dir, RESULTS_DIR)
                name = next(iter(payload["best_candidate"]))
                preview = payload["best_candidate"][name]
                content_html = (
                    f"<p><b>Meilleur score :</b> {payload['best_score']:.3f} sur {payload['total_metric_calls']} appels métrique "
                    f"({len(state['history'])} étape(s) de feedback humain).</p>"
                    f"<p><b>Meilleur <code>{html.escape(name)}</code> :</b></p><pre class='live-pre'>{html.escape(preview)}</pre>"
                    f"<p>Écrit dans <code>{run_dir}/results.json</code> (résumé ajouté à <code>{RESULTS_DIR}/index.jsonl</code>).</p>"
                )
                yield (
                    render_live_card("done", time.time() - phase_start, content_html), render_history(state["history"]),
                    gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), state,
                )
            return

        elif item["type"] == "error":
            content_html = f"<pre class='live-pre'>{html.escape(item['error'])}</pre>"
            yield (
                render_live_card("error", time.time() - phase_start, content_html), render_history(state["history"]),
                gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), state,
            )
            return


def confirm_pick(choice_label, state):
    """Clic sur « Valider ce candidat » (point 5) : finalise le choix humain parmi les candidats proposés."""
    if not state or not choice_label or "outcome" not in state:
        return "Aucun résultat à valider : lance d'abord une optimisation.", ""
    idx = int(choice_label.split("]")[0].lstrip("["))
    outcome = state["outcome"]
    result, run_dir = outcome["result"], outcome["run_dir"]
    payload = dict(outcome["payload"])
    payload["best_candidate"] = result.candidates[idx]
    payload["best_score"] = result.val_aggregate_scores[idx]
    payload["chosen_by"] = "humain (via l'interface)"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    append_index(payload, run_dir, RESULTS_DIR)
    name = next(iter(payload["best_candidate"]))
    preview = payload["best_candidate"][name]
    content_html = (
        f"<p><b>Candidat {idx} retenu</b> (score={payload['best_score']:.3f}).</p>"
        f"<p><b><code>{html.escape(name)}</code> :</b></p><pre class='live-pre'>{html.escape(preview)}</pre>"
        f"<p><code>{run_dir}/results.json</code> mis à jour, résumé ajouté à <code>{RESULTS_DIR}/index.jsonl</code>.</p>"
    )
    return render_live_card("done", 0, content_html), render_history(state.get("history", []))


def submit_live_feedback(text, state):
    """Clic sur « Valider ce feedback » : débloque le thread d'optimisation en attente sur `from_ui.get()`, et
    donne une confirmation IMMÉDIATE (zone grisée + historique mis à jour) — repéré en pratique : sans ça, rien
    ne montrait que le clic avait eu un effet avant la prochaine mise à jour du générateur (jusqu'à 2s de lag)."""
    if not state or "from_ui" not in state:
        return gr.update(), "", gr.update()
    shown = text.strip() or "(Entrée — feedback automatique gardé tel quel)"
    if state.get("history"):
        state["history"][-1]["human_feedback"] = shown
    state["waiting_for_human"] = False
    state["from_ui"].put(text)
    return (
        gr.update(value="✓ Feedback envoyé — en attente de la prochaine étape...", interactive=False),
        render_history(state["history"]),
        gr.update(interactive=False),
    )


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
    gr.Markdown(
        "### 6 · Lancer l'optimisation (étape 03 — vrais appels à l'API, ça prend du temps)\n"
        "Un seul bouton pour toutes les combinaisons choisies ci-dessus (points 1 à 5) : en automatique "
        "(« jamais » / « jamais »), la progression s'affiche quand même en direct ; si le feedback humain "
        "(point 4) est activé, l'UI demandera ta réponse au moment voulu ; si la sélection humaine (point 5) "
        "est activée, un sélecteur de candidat apparaîtra à la fin au lieu de finaliser tout seul."
    )
    with gr.Row():
        system_choice = gr.Radio(choices=list(SYSTEM_RUNNERS), value="équipe faits", label="Système RAG évalué")
        budget_box = gr.Number(value=12, precision=0, label="Budget (nb d'appels à la fonction de score)")
        turns_box = gr.Number(value=2, precision=0, label="Interventions avant auto (si feedback = « début puis auto »)")
    val_questions_box = gr.Textbox(
        value="", label="Question(s) de validation (laisser vide si aucune — idéalement distinctes des questions d'entraînement ci-dessus)",
    )
    gr.Markdown(
        "Repère de coût/temps mesuré sur ce PC : ~8 appels pour 1 question ≈ 10 minutes. "
        "Le budget et le nombre de questions se multiplient directement dans le temps d'attente."
    )
    run_btn = gr.Button("🚀 Lancer l'optimisation", variant="primary")
    run_status = gr.HTML()
    run_feedback_box = gr.Textbox(label="Éditer le feedback (vide = garder tel quel, 'skip' = l'ignorer)", lines=3, visible=False)
    run_submit_btn = gr.Button("✅ Valider ce feedback", visible=False)
    candidate_picker = gr.Dropdown(label="Candidat à retenir (point 5)", visible=False)
    confirm_pick_btn = gr.Button("Valider ce candidat", visible=False)
    run_state = gr.State()
    gr.Markdown("#### Historique des étapes")
    run_history = gr.HTML()

    inputs = [target_choice, scoring_choice, feedback_choice, custom_feedback, human_feedback_choice, human_selection_choice, questions_box]
    for component in inputs:
        component.change(build_config, inputs=inputs, outputs=[config_preview, target_preview])
    target_choice.change(show_target_value, inputs=[target_choice], outputs=[target_preview])
    save_btn.click(save_config, inputs=[config_preview, manual_feedback], outputs=[save_status])

    run_btn.click(
        launch_optimization,
        inputs=inputs + [val_questions_box, system_choice, budget_box, turns_box],
        outputs=[run_status, run_history, run_feedback_box, run_submit_btn, candidate_picker, confirm_pick_btn, run_state],
    )
    run_submit_btn.click(
        submit_live_feedback, inputs=[run_feedback_box, run_state],
        outputs=[run_feedback_box, run_history, run_submit_btn],
    )
    confirm_pick_btn.click(confirm_pick, inputs=[candidate_picker, run_state], outputs=[run_status, run_history])

    demo.load(build_config, inputs=inputs, outputs=[config_preview, target_preview])
    demo.load(show_target_value, inputs=[target_choice], outputs=[target_preview])


if __name__ == "__main__":
    demo.launch()
