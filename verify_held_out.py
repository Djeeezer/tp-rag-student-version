"""Vérifie si les meilleurs candidats trouvés pendant le batch généralisent sur Q7-Q8, jamais vues par GEPA
(ni en train, ni en val). Sans ça, un gain mesuré sur le valset (2 questions seulement) pourrait n'être
qu'un surapprentissage sur ces 2 questions précises — exactement le biais de « réglage sur le test » évoqué
dans la slide du cours.

Ne reteste que les runs avec un delta (best_score - seed_score) supérieur à DELTA_THRESHOLD : les deltas plus
petits sont probablement du bruit statistique (2 questions de validation seulement) et ne valent pas la peine
d'être vérifiés avec du crédit API.

Lancement : .venv/bin/python verify_held_out.py
"""

import json
from pathlib import Path

import numpy as np

from optim_agent import retrieval, scoring
from optim_agent.optimize import SYSTEM_RUNNERS, _apply_candidate, _restore
from optim_agent.questions import QUESTIONS

INDEX_PATH = Path("resultats_optim/index.jsonl")
TEST_QUESTIONS = [7, 8]
DELTA_THRESHOLD = 0.03


def score_candidate(candidate, system, questions):
    """Score combiné (précision + couverture) moyenné sur `questions`, pour un candidat donné."""
    runner = SYSTEM_RUNNERS[system]
    scores = []
    previous = _apply_candidate(candidate)
    try:
        for q in questions:
            output = runner(q["question"])
            note = output["note"]
            precision, _ = scoring.citation_precision(note)
            coverage = scoring.fact_coverage(note, q["facts"])
            scores.append(float(np.nanmean([precision, coverage])))
    finally:
        _restore(previous)
    return sum(scores) / len(scores), scores


OUT_PATH = Path("resultats_optim/test_verification.jsonl")


def already_done():
    """Labels déjà vérifiés : reprise possible après une coupure (panne, crash...) sans refaire les appels
    déjà payés."""
    if not OUT_PATH.exists():
        return set()
    return {json.loads(line)["label"] for line in open(OUT_PATH, encoding="utf-8")}


def main():
    print("Chargement du corpus...", flush=True)
    retrieval.load_corpus()
    test_examples = [QUESTIONS[n - 1] for n in TEST_QUESTIONS]

    entries = [json.loads(line) for line in open(INDEX_PATH, encoding="utf-8")]
    to_check = [e for e in entries if e["best_score"] - e["seed_score"] > DELTA_THRESHOLD]
    done = already_done()
    print(f"{len(to_check)} run(s) avec un delta > {DELTA_THRESHOLD} à vérifier sur Q7-Q8 "
          f"({len(done)} déjà fait(s), sauté(s)) :", flush=True)
    for e in to_check:
        print(f"  - {e.get('label') or e['run_dir']} (delta val = {e['best_score'] - e['seed_score']:+.3f})", flush=True)
    print(flush=True)

    for e in to_check:
        run_dir = Path(e["run_dir"])
        label = e.get("label") or run_dir.name
        if label in done:
            print(f"=== {label} : déjà fait, sauté ===\n", flush=True)
            continue
        payload = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
        print(f"=== {label} ({e['system']}) ===", flush=True)

        seed_test, seed_detail = score_candidate(payload["seed_candidate"], e["system"], test_examples)
        best_test, best_detail = score_candidate(payload["best_candidate"], e["system"], test_examples)
        val_delta = e["best_score"] - e["seed_score"]
        test_delta = best_test - seed_test
        if test_delta > 0.02:
            verdict = "généralise"
        elif test_delta < -0.02:
            verdict = "overfit (ne généralise pas)"
        else:
            verdict = "neutre/incertain"

        print(f"  val (Q{e.get('questions')}/{e.get('val_questions')}) : seed={e['seed_score']:.3f} best={e['best_score']:.3f} (delta={val_delta:+.3f})", flush=True)
        print(f"  test (Q7-8, jamais vues)                 : seed={seed_test:.3f} best={best_test:.3f} (delta={test_delta:+.3f})", flush=True)
        print(f"  -> {verdict}\n", flush=True)

        result = {
            "label": label, "system": e["system"], "val_delta": val_delta, "test_delta": test_delta,
            "seed_val": e["seed_score"], "best_val": e["best_score"],
            "seed_test": seed_test, "best_test": best_test,
            "seed_test_detail": seed_detail, "best_test_detail": best_detail, "verdict": verdict,
        }
        with open(OUT_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")

    print(f"Terminé. Résultats dans {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
