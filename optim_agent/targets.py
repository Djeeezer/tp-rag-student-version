"""Étape 02 du devoir J6 : catalogues (cibles, scoring, feedback, intervention humaine) et configuration d'un run
d'optimisation. Ce module ne lance rien — il décrit les choix que l'UI (`ui.py`) propose, sous une forme que
l'étape 03 (GEPA / OpenTrace) pourra consommer directement comme `seed_candidate` / `eval_kwargs`.
"""

from dataclasses import dataclass, field

from . import config as cfg
from .prompts import PROMPT_REGISTRY

# --- 1. Cibles d'optimisation sélectionnables -----------------------------------------------------------

TARGET_CATALOG = {
    "supervisor_system": "Prompt du superviseur (comment il décompose la question en tâches)",
    "specialist_role": "Prompt de rôle des spécialistes (gabarit commun aux 3 spécialistes)",
    "facts_extraction_system": "Instruction d'extraction de faits (mode de transmission « faits »)",
    "writer_role": "Prompt de rôle du rédacteur",
    "note_rules": "Règles de rédaction de la note (citations, longueur, style)",
    "reviewer_system": "Prompt du relecteur (sévérité du jugement de support)",
    "reference_role": "Prompt de rôle de l'agent de référence (système à un seul agent)",
}

# Cibles « variables » (pas des prompts, mais des réglages numériques du graphe) : utile pour le bonus
# (« stratégie de trace ») et pour montrer que l'optimisation ne se limite pas aux prompts.
VARIABLE_TARGETS = {
    "MAX_CALLS": "Budget total d'appels LLM par question",
    "SPECIALIST_STEPS": "Tours d'outils autorisés par spécialiste",
    "REF_STEPS": "Tours d'outils de l'agent de référence",
    "MAX_CHECKS": "Phrases vérifiées par le relecteur",
}


def target_value(name: str):
    """Valeur actuelle d'une cible, qu'elle soit un prompt (`prompts.py`) ou une variable (`config.py`)."""
    if name in TARGET_CATALOG:
        return PROMPT_REGISTRY[name]
    if name in VARIABLE_TARGETS:
        return getattr(cfg, name)
    raise KeyError(f"Cible inconnue : {name}")


# --- 2. Méthodes de scoring sélectionnables --------------------------------------------------------------

def _precision_only(note, facts):
    from . import scoring
    precision, _ = scoring.citation_precision(note)
    return precision


def _coverage_only(note, facts):
    from . import scoring
    return scoring.fact_coverage(note, facts)


def _combined(note, facts):
    from . import scoring
    value, _ = scoring.score(note, facts)
    return value


SCORING_CATALOG = {
    "précision des citations": _precision_only,
    "couverture des faits": _coverage_only,
    "combiné (moyenne précision + couverture)": _combined,
}

# --- 3. Méthodes de feedback sélectionnables --------------------------------------------------------------

FEEDBACK_CATALOG = {
    "score seul": "Seule la valeur numérique est transmise à l'optimiseur (pas de texte).",
    "citations rejetées": "Le détail des citations jugées non supportées, avec la raison du juge.",
    "texte libre du juge": "Le texte complet renvoyé par `scoring.score` (score + citations rejetées).",
}

# --- 4 et 5. Politique d'intervention humaine --------------------------------------------------------------

HUMAN_FEEDBACK_MODES = {
    "jamais": "Le feedback de l'évaluateur est transmis tel quel à l'optimiseur, sans relecture humaine.",
    "début puis auto": "Un humain valide/édite le feedback des premières itérations, puis le mode « jamais » prend le relais.",
    "toujours": "Chaque feedback est présenté à un humain avant transmission ; il peut l'éditer ou le compléter.",
}

HUMAN_SELECTION_MODES = {
    "jamais": "L'optimiseur choisit seul le candidat retenu (meilleur score).",
    "toujours": "Un humain choisit le candidat retenu parmi ceux proposés par l'optimiseur, score à l'appui.",
}


@dataclass
class OptimConfig:
    """Une configuration de run d'optimisation : ce que l'UI construit et que l'étape 03 consomme.
    Sérialisable telle quelle en JSON (`results.json`), comme le routage `eval_kwargs` de Trace-Bench."""

    targets: list = field(default_factory=lambda: ["writer_role"])
    scoring: str = "combiné (moyenne précision + couverture)"
    feedback: str = "texte libre du juge"
    human_feedback_mode: str = "jamais"
    human_selection_mode: str = "jamais"
    questions: list = field(default_factory=lambda: [1, 2, 3])

    def validate(self):
        unknown_targets = [t for t in self.targets if t not in TARGET_CATALOG and t not in VARIABLE_TARGETS]
        if unknown_targets:
            raise ValueError(f"Cibles inconnues : {unknown_targets}")
        if self.scoring not in SCORING_CATALOG:
            raise ValueError(f"Méthode de scoring inconnue : {self.scoring}")
        if self.feedback not in FEEDBACK_CATALOG:
            raise ValueError(f"Méthode de feedback inconnue : {self.feedback}")
        if self.human_feedback_mode not in HUMAN_FEEDBACK_MODES:
            raise ValueError(f"Mode de feedback humain inconnu : {self.human_feedback_mode}")
        if self.human_selection_mode not in HUMAN_SELECTION_MODES:
            raise ValueError(f"Mode de sélection humaine inconnu : {self.human_selection_mode}")
        return self

    def to_dict(self):
        return {
            "targets": self.targets, "scoring": self.scoring, "feedback": self.feedback,
            "human_feedback_mode": self.human_feedback_mode, "human_selection_mode": self.human_selection_mode,
            "questions": self.questions,
            "current_values": {t: target_value(t) for t in self.targets},
        }

    def scoring_fn(self):
        return SCORING_CATALOG[self.scoring]
