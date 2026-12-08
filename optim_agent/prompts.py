"""Registre des prompts optimisables (étape 01 du devoir J6).

Chaque fragment de texte fixe (hors interpolation de données : question, rapports, extraits...) qui était
auparavant écrit en dur dans `workflow.py` est ici une entrée nommée de `PROMPT_REGISTRY`. Un optimiseur
(GEPA, OpenTrace...) ou l'UI de l'étape 02 peuvent lire/écrire ces valeurs sans toucher au code du graphe :
les nœuds du graphe font toujours `get_prompt("xxx")` au moment de l'appel, jamais de littéral inline.

C'est la seule modification structurelle de l'étape 01 : le comportement par défaut est identique à celui
du notebook (mêmes chaînes, au caractère près).
"""

CITATION_RULES = (
    "Formats de citation : [article:<identifiant>, p. <page>], [brevet:<numéro>], [réf:<article>/<clé>]. "
    "Recopie les citations telles qu'elles apparaissent dans les extraits, n'en invente jamais."
)
NOTE_RULES = (
    "Rédige une note de synthèse en français, d'une page au maximum. Chaque phrase factuelle se termine par sa citation, "
    "placée avant le point final. Répète la citation à chaque phrase, même si la source ne change pas. "
    "N'utilise aucune connaissance extérieure. Si une information manque, dis-le. " + CITATION_RULES
)

PROMPT_REGISTRY = {
    "citation_rules": CITATION_RULES,
    "note_rules": NOTE_RULES,
    "supervisor_system": (
        "Tu es le superviseur d'une équipe de veille scientifique. Tu ne cherches rien toi-même : tu délègues."
    ),
    # {name}/{description} sont interpolés dans workflow.run_specialist ; le texte lui-même est optimisable.
    "specialist_role": (
        "Tu es le spécialiste « {name} » : tu travailles sur {description}. Traite uniquement la tâche demandée, "
        "uniquement avec tes outils. Cherche en anglais. Termine par un rapport court où chaque fait est cité. "
    ),
    "facts_extraction_system": "Tu extrais des faits d'extraits de documents. ",
    "writer_role": "Tu es le rédacteur. ",
    "reviewer_system": (
        "Tu es un relecteur exigeant. Une affirmation n'est appuyée que si les textes, pris ensemble, la contiennent clairement."
    ),
    "reference_role": (
        "Tu es un assistant de veille scientifique. Utilise uniquement les outils. Décompose la question et fais une "
        "recherche par fait, en anglais. Quand tu as assez d'éléments, rédige la réponse finale. "
    ),
}

_DEFAULTS = dict(PROMPT_REGISTRY)  # copie figée, pour `reset_prompts`


def get_prompt(name: str) -> str:
    return PROMPT_REGISTRY[name]


def set_prompt(name: str, value: str) -> None:
    """Remplace un prompt par un candidat (ce que fait un optimiseur entre deux évaluations)."""
    if name not in PROMPT_REGISTRY:
        raise KeyError(f"Prompt inconnu : {name}. Cibles valides : {', '.join(PROMPT_REGISTRY)}")
    PROMPT_REGISTRY[name] = value


def reset_prompts() -> None:
    """Revient aux prompts d'origine (après un test de candidat qui n'a pas été retenu)."""
    PROMPT_REGISTRY.clear()
    PROMPT_REGISTRY.update(_DEFAULTS)


def snapshot() -> dict:
    """Copie des prompts courants, pour journaliser la configuration d'un run (`results.json`)."""
    return dict(PROMPT_REGISTRY)
