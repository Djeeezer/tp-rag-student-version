"""Protocole d'évaluation : cache disque par run, répétitions versionnées (v1, v2...). Identique au notebook."""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import corpus, llm, scoring
from .questions import QUESTIONS
from .workflow import run_single, run_team

SYSTEMS = {
    "référence": run_single,
    "équipe faits": lambda q: run_team(q, transmission="faits"),
    "équipe brut": lambda q: run_team(q, transmission="brut"),
}
ABLATED, ABLATION = "équipe faits", "faits sans relecteur"
LABELS = [*SYSTEMS, ABLATION]


def next_version(results_dir=Path("resultats")):
    """Première version locale sans resultats.csv complet : ne jamais écraser ni reprendre un run interrompu."""
    return next(v for v in (f"v{i}" for i in itertools.count(1)) if not (results_dir / v / "resultats.csv").exists())


def result_path(results_dir, question, label, kind):
    key = hashlib.md5(question["question"].encode()).hexdigest()[:8]
    return results_dir / f"{key}_{label.replace(' ', '_')}_{kind}.json"


def _load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def without_reviewer(run):
    """Ce qu'aurait rendu l'équipe sans relecteur : l'état au moment de la première note du rédacteur."""
    end = next(i for i, e in enumerate(run["trace"]) if e["agent"] == "rédacteur" and e["event"] == "note")
    first = run["trace"][end]
    cut = next(i for i, u in enumerate(run["usage"]) if u["agent"] == "rédacteur") + 1
    return {**run, "note": first["detail"], "consulted": first["consulted"], "trace": run["trace"][:end + 1], "usage": run["usage"][:cut]}


def cached_run(results_dir, question, label, system):
    path = result_path(results_dir, question, label, "run")
    if path.exists():
        return _load(path)
    llm.USAGE.clear()
    output = system(question["question"])
    run = {
        "question": question["question"], "note": output["note"], "consulted": sorted(output["consulted"]),
        "trace": output["trace"], "usage": output["usage"],
    }
    _save(path, run)
    return run


def evaluate(results_dir, question, label, run):
    path = result_path(results_dir, question, label, "eval")
    verdicts = _load(path)
    if verdicts.get("note") != run["note"]:
        verdicts = {"note": run["note"], "facts": {}}
    if "citations" not in verdicts:
        precision, detail = scoring.citation_precision(run["note"])
        verdicts["precision"] = float(precision)
        verdicts["citations"] = [
            {"phrase": r.phrase, "citation": r.citation, "supported": bool(r.supported), "reason": r.reason} for r in detail.itertuples()
        ]
        _save(path, verdicts)
    for fact in question["facts"]:
        if fact not in verdicts["facts"]:
            verdicts["facts"][fact] = bool(scoring.fact_coverage(run["note"], [fact]) == 1)
            _save(path, verdicts)
    return verdicts


def source_recall(expected, consulted):
    found = 0
    for source in expected:
        kind, name = source.split(":", 1)
        found += f"{kind}:{name if kind == 'brevet' else corpus.find_article(name)}" in consulted
    return found / len(expected)


def run_protocol(results_dir, numbers=None):
    """Exécute et évalue les questions demandées (toutes par défaut), système par système."""
    for number in numbers or range(1, len(QUESTIONS) + 1):
        question = QUESTIONS[number - 1]
        for name, system in SYSTEMS.items():
            try:
                runs = {name: cached_run(results_dir, question, name, system)}
                if name == ABLATED:
                    runs[ABLATION] = without_reviewer(runs[name])
                    _save(result_path(results_dir, question, ABLATION, "run"), runs[ABLATION])
                for label, run in runs.items():
                    verdicts = evaluate(results_dir, question, label, run)
                    minutes = sum(u["seconds"] for u in run["usage"]) / 60
                    coverage = np.mean([verdicts["facts"][f] for f in question["facts"]])
                    print(f"Q{number} {label:22} précision {verdicts['precision']:.2f} | couverture {coverage:.2f} | {minutes:.1f} min de LLM")
            except Exception as error:
                print(f"ÉCHEC Q{number} {name} : {type(error).__name__} : {str(error)[:300]}")


def results(results_dir):
    """Une ligne par question et par système, pour les évaluations terminées."""
    rows = []
    for number, question in enumerate(QUESTIONS, start=1):
        for label in LABELS:
            run, verdicts = _load(result_path(results_dir, question, label, "run")), _load(result_path(results_dir, question, label, "eval"))
            done = run and verdicts.get("note") == run["note"] and "citations" in verdicts
            if not done or any(f not in verdicts["facts"] for f in question["facts"]):
                continue
            rows.append({
                "n": number, "type": question["type"], "système": label,
                "précision": verdicts["precision"],
                "couverture": float(np.mean([verdicts["facts"][f] for f in question["facts"]])),
                "rappel_sources": source_recall(question["sources"], run["consulted"]),
                "citations": len(verdicts["citations"]),
                "sans_citation": len(scoring.uncited_sentences(run["note"])),
                "appels": len(run["usage"]),
                "tokens_lus": sum(u["prompt_tokens"] for u in run["usage"]),
                "tokens_générés": sum(u["new_tokens"] for u in run["usage"]),
                "secondes": sum(u["seconds"] for u in run["usage"]),
            })
    return pd.DataFrame(rows)


def summary(results_dir):
    """Compare les systèmes sur les seules questions terminées pour tous, et écrit les résultats en CSV."""
    table = results(results_dir)
    if table.empty:
        print("Aucun résultat complet.")
        return table
    table.to_csv(results_dir / "resultats.csv", index=False)
    counts = table.groupby("n")["système"].nunique()
    numbers = [int(n) for n in counts[counts == len(LABELS)].index]
    if numbers:
        common = table[table["n"].isin(numbers)]
        print(f"Comparaison sur les questions terminées pour tous les systèmes : {numbers}")
        scores = ["précision", "couverture", "rappel_sources"]
        print(common.groupby("système")[scores].mean().round(2).to_string())
    return table
