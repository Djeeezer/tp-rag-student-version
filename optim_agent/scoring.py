"""Évaluation : citations, couverture des faits. Sert aussi de fonction de score pour l'optimisation (étape 03)."""

import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from . import llm, retrieval

CITATION = re.compile(r"\[(article|brevet|réf)\s*:\s*([^\]]+)\]")


class Support(BaseModel):
    reason: str = Field(description="Justification en une phrase")
    supported: bool = Field(description="true si le texte source appuie l'affirmation")


class Presence(BaseModel):
    present: bool = Field(description="true si la note contient cette information, même formulée autrement")


def tidy_citations(text):
    """Remet avant le point les citations placées après (sinon `extract_citations` les rattache à la phrase suivante),
    puis ne garde que la dernière occurrence d'une citation répétée dans une même phrase."""
    text = re.sub(r"([.!?])((?:[ \t]*\[(?:article|brevet|réf)\s*:[^\]]*\])+)\.?", r"\2\1", text)
    pieces = re.split(r"((?<=[.!?])\s+(?![^\[]*\])|\n+)", text)  # les séparateurs sont conservés
    return "".join(re.sub(r"[ \t]*(\[(?:article|brevet|réf)\s*:[^\]]*\])(?=.*\1)", "", piece) for piece in pieces)


def uncited_sentences(note):
    """Phrases de la note sans aucune citation : `citation_precision` ne les voit pas."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?![^\[]*\])|\n+", note)]
    return [s for s in sentences if len(s) > 40 and not s.startswith(("#", "Aucun")) and not CITATION.search(s)]


def extract_citations(note):
    """Liste de (phrase, type, cible) pour chaque citation de la note."""
    found = []
    for sentence in re.split(r"(?<=[.!?])\s+(?![^\[]*\])|\n+", note):  # sans couper à l'intérieur d'une citation
        for kind, target in CITATION.findall(sentence):
            found.append((re.sub(r"\s+([.,;!?])", r"\1", CITATION.sub("", sentence)).strip(), kind, target.strip()))
    return found


def citation_precision(note):
    """Proportion des citations dont la source appuie la phrase ; détail par citation. Un juge indépendant par citation,
    lancés en parallèle (ce sont des appels API indépendants, plus de GPU partagé à ménager)."""
    def judge(citation):
        claim, kind, target = citation
        source = retrieval.cited_text(kind, target, claim)
        if source is None:
            return {"phrase": claim, "citation": f"{kind}:{target}", "supported": False, "reason": "source introuvable"}
        verdict = llm.generate_structured([{"role": "user", "content": (
            f"Texte source :\n{source[:6000]}\n\nAffirmation : {claim}\n\nLe texte source appuie-t-il cette affirmation ?"
        )}], Support, agent="juge")
        return {"phrase": claim, "citation": f"{kind}:{target}", "supported": verdict.supported, "reason": verdict.reason}

    citations = extract_citations(note)
    with ThreadPoolExecutor(max_workers=max(1, len(citations))) as pool:
        rows = list(pool.map(judge, citations))
    detail = pd.DataFrame(rows, columns=["phrase", "citation", "supported", "reason"])
    return (detail["supported"].mean() if len(detail) else 0.0), detail


def fact_coverage(note, facts):
    """Un juge indépendant par fait, lancé en parallèle (mêmes raisons que `citation_precision`)."""
    if not facts:
        return float("nan")

    def judge(fact):
        return llm.generate_structured(
            [{"role": "user", "content": f"Note :\n{note}\n\nInformation : {fact}\n\nLa note contient-elle cette information ?"}],
            Presence, agent="juge",
        ).present

    with ThreadPoolExecutor(max_workers=max(1, len(facts))) as pool:
        present = list(pool.map(judge, facts))
    return float(np.mean(present))


def score(note, facts):
    """Score agrégé `(valeur, détail)` prêt à l'emploi comme fonction d'évaluation GEPA/OpenTrace
    (`evaluate(candidate, example) -> (score, feedback)`)."""
    precision, detail = citation_precision(note)
    coverage = fact_coverage(note, facts)
    value = float(np.nanmean([precision, coverage]))
    feedback_lines = [f"précision citations={precision:.2f}", f"couverture faits={coverage:.2f}"]
    rejected = detail[~detail["supported"]] if len(detail) else detail
    for row in rejected.itertuples():
        feedback_lines.append(f"citation rejetée « {row.phrase[:100]} » [{row.citation}] : {row.reason}")
    return value, "\n".join(feedback_lines)
