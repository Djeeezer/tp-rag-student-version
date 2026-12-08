"""Constantes et paramètres partagés : modèle, chemins, budgets du graphe."""

from pathlib import Path

import torch
from dotenv import load_dotenv
from transformers import set_seed

load_dotenv()  # charge OPENROUTER_API_KEY depuis le fichier .env (ignoré par git)
set_seed(42)

DATA = Path("data")
CHROMA_PATH = "chroma_db"

MODEL_NAME = "qwen/qwen4-35b-a3b"  # inkling-2-mini boucle sur les outils meme en fin de budget (cf. resultats/v1)
EMBEDDING_MODEL = "google/embeddinggemma-2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # classification, plus rapide que le reranker generatif Qwen
DEVICE = "cpu"  # la GTX 1070 (Pascal, sm_61) n'a plus de noyaux CUDA dans les builds torch recents
DTYPE = torch.float32

# Budgets du graphe d'agents
MAX_CALLS = 40            # budget global d'appels au LLM pour une question (équipe)
MAX_TASKS = 4             # délégations du superviseur
MAX_REVISION_TASKS = 2    # délégations supplémentaires après relecture
SPECIALIST_STEPS = 3      # tours d'outils par tâche
REF_STEPS = 12            # tours d'outils de l'agent unique
NOTE_TOKENS = 1200        # longueur maximale d'une réponse
MAX_CHECKS = 12           # phrases vérifiées par le relecteur
CHECK_UNCITED = True      # le relecteur rejette aussi les phrases sans citation
MAX_TOOL_CHARS = 4500     # taille maximale d'un résultat d'outil
MAX_REPORT_CHARS = 5000   # taille maximale d'un rapport en extraits bruts
