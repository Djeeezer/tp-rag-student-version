#!/usr/bin/env python
"""Point d'entrée en ligne de commande : charge le corpus et lance le protocole d'évaluation.

Usage :
    python run_baseline.py                  # toutes les questions, nouvelle version (v1, v2, ...)
    python run_baseline.py --questions 1 2  # un sous-ensemble, utile pour valider rapidement
    python run_baseline.py --version v8     # relance une version existante (reprend via le cache)
"""

import argparse
from pathlib import Path

from optim_agent import retrieval
from optim_agent.baseline import next_version, run_protocol, summary


def main():
    parser = argparse.ArgumentParser(description="Lance le protocole d'évaluation du mini-projet RAG.")
    parser.add_argument("--questions", type=int, nargs="*", default=None, help="Numéros de questions (1-11) ; toutes par défaut.")
    parser.add_argument("--version", default=None, help="Dossier resultats/<version> à utiliser ; auto-incrémenté par défaut.")
    parser.add_argument("--results-dir", default="resultats", help="Dossier racine des résultats.")
    args = parser.parse_args()

    results_root = Path(args.results_dir)
    n_pages, n_chunks, n_patents, n_patent_chunks, n_refs = retrieval.load_corpus()
    print(f"{n_pages} pages ({n_chunks} chunks), {n_patents} brevets ({n_patent_chunks} chunks), {n_refs} références")

    version = args.version or next_version(results_root)
    results_dir = results_root / version
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"Version : {version} -> {results_dir}")

    run_protocol(results_dir, args.questions)
    summary(results_dir)


if __name__ == "__main__":
    main()
