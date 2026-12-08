"""Embedder, reranker, index Chroma persistant, et les 9 outils remis aux spécialistes."""

from collections import Counter

import chromadb
import numpy as np
import pandas as pd
from sentence_transformers import CrossEncoder, SentenceTransformer

from . import config, corpus

embedder = SentenceTransformer(
    config.EMBEDDING_MODEL, device=config.DEVICE,
    model_kwargs={"dtype": config.DTYPE}, config_kwargs={"vision_config": None, "audio_config": None},
)
reranker = CrossEncoder(config.RERANKER_MODEL, device=config.DEVICE)

chroma = chromadb.PersistentClient(path=config.CHROMA_PATH)  # persiste sur disque : pas de ré-indexation si on relance


def embed_passages(texts, titles):
    formatted = [f"title: {title or 'none'} | text: {text}" for text, title in zip(texts, titles)]
    return embedder.encode(formatted, normalize_embeddings=True, convert_to_numpy=True)


def embed_query(query):
    return embedder.encode(f"task: question answering | query: {query}", normalize_embeddings=True, convert_to_numpy=True)


def build_collection(name, chunks, titles, batch_size=2000):
    """Indexe des chunks `{"id", "text", métadonnées...}` ; `titles` donne le titre de chaque chunk.
    Réutilise la collection persistée sur disque si elle contient déjà le bon nombre de chunks."""
    existing = next((c for c in chroma.list_collections() if c.name == name), None)
    if existing is not None and existing.count() == len(chunks):
        return existing
    if existing is not None:
        chroma.delete_collection(name)
    collection = chroma.create_collection(name, configuration={"hnsw": {"space": "cosine"}})
    for start in range(0, len(chunks), batch_size):
        batch, batch_titles = chunks[start:start + batch_size], titles[start:start + batch_size]
        collection.add(
            ids=[c["id"] for c in batch],
            embeddings=np.concatenate([  # par paquets de 64 : le LLM n'est plus sur ce GPU (il est sur OpenRouter)
                embed_passages([c["text"] for c in batch[i:i + 64]], batch_titles[i:i + 64]) for i in range(0, len(batch), 64)
            ]),
            documents=[c["text"] for c in batch],
            metadatas=[{k: v for k, v in c.items() if k not in ("id", "text")} for c in batch],
        )
    return collection


def vector_search(query, k=5, where=None, index=None):
    return corpus.vector_search(query, embed_query, k=k, where=where, index=index)


def rerank_search(query, k=5, n_candidates=20, where=None):
    candidates = vector_search(query, n_candidates, where=where)
    scores = reranker.predict([(query, c["text"]) for c in candidates])
    order = np.argsort(scores)[::-1][:k]
    return [{**candidates[i], "score": float(scores[i])} for i in order]


def cited_text(kind, target, claim):
    return corpus.cited_text(kind, target, claim, embed_query)


def search_articles(query: str, source: str = "") -> str:
    """Recherche des extraits d'articles scientifiques (en anglais) sur UN fait précis. Pour plusieurs faits, faire plusieurs recherches.

    Args:
        query: La question ou les mots-clés à rechercher, de préférence en anglais.
        source: Identifiant d'article pour restreindre la recherche (facultatif).
    """
    source = source.strip()
    if source and source not in corpus.TITLES:
        return f"Article « {source} » introuvable. Identifiants valides : {', '.join(sorted(corpus.TITLES))}"
    results = rerank_search(query, 4, where={"source": source} if source else None)
    return corpus.format_context(results) if results else "Aucun extrait trouvé."


def list_articles() -> str:
    """Liste tous les articles du corpus avec leur identifiant et leur nombre de pages."""
    n_pages = Counter(p["source"] for p in corpus.pages)
    return "\n".join(f"{source} : {n} pages" for source, n in sorted(n_pages.items()))


def read_page(source: str, page: str) -> str:
    """Lit le texte complet d'une page d'un article, par exemple pour obtenir le contexte autour d'un extrait.

    Args:
        source: Identifiant de l'article.
        page: Numéro de la page.
    """
    source = source.strip()
    n_pages = Counter(p["source"] for p in corpus.pages)
    if source not in n_pages:
        return f"Article « {source} » introuvable. Utilisez list_articles pour voir les identifiants valides."
    try:
        number = int(page)
    except (TypeError, ValueError):
        return f"Numéro de page invalide : « {page} ». Donnez un entier."
    found = next((p for p in corpus.pages if p["source"] == source and p["page"] == number), None)
    if found is None:
        return f"Page {number} introuvable : l'article {source} a {n_pages[source]} pages (de 1 à {n_pages[source]})."
    return found["text"]


def search_patents(query: str, patent: str = "") -> str:
    """Recherche des extraits de brevets européens (en anglais) sur UN fait précis.

    Args:
        query: La question ou les mots-clés à rechercher, de préférence en anglais.
        patent: Numéro du brevet (par exemple EP0608223) pour restreindre la recherche (facultatif).
    """
    where = None
    if patent:
        found = corpus.find_patent(patent)
        if found is None:
            return f"Brevet inconnu : {patent}. Utilise list_patents."
        where = {"source": found}
    results = vector_search(query, 4, where=where, index=corpus.patent_index)
    return "\n\n".join(
        f"[{i}] ({c['source']}, {c['part']}{' ' + str(c['page']) if c['page'] else ''})\n{c['text']}" for i, c in enumerate(results, start=1)
    )


def list_patents() -> str:
    """Liste les brevets du corpus : numéro, date de publication, titre, nombre de revendications."""
    return "\n".join(f"- {p['id']} ({p['date']}) : {p['title']} [{len(p['claims'])} revendications]" for p in corpus.PATENTS.values())


def read_claims(patent: str, first: str = "1", last: str = "3") -> str:
    """Lit les revendications d'un brevet (ce qu'il protège). La revendication 1 est la plus générale.

    Args:
        patent: Numéro du brevet (par exemple EP0608223) ou fragment de son titre.
        first: Numéro de la première revendication à lire.
        last: Numéro de la dernière revendication à lire.
    """
    found = corpus.find_patent(patent)
    if found is None:
        return f"Brevet inconnu : {patent}. Utilise list_patents."
    claims = corpus.PATENTS[found]["claims"][int(first) - 1:int(last)]
    if not claims:
        return f"Aucune revendication {first}-{last} pour {found} ({len(corpus.PATENTS[found]['claims'])} au total)."
    return "\n\n".join(f"Revendication {n} : {c}" for n, c in enumerate(claims, start=int(first)))


def search_references(query: str, article: str = "") -> str:
    """Recherche des références bibliographiques (titre, auteurs) citées par les articles du corpus.

    Args:
        query: Mots-clés (titre, nom d'auteur, sujet), en anglais.
        article: Identifiant ou fragment du titre de l'article dont on cherche les références (facultatif).
    """
    scores = pd.Series(corpus.ref_bm25.get_scores(corpus.tokenize(query)), index=corpus.REFERENCES.index)
    if article:
        found = corpus.find_article(article)
        if found is None:
            return f"Article inconnu : {article}. Utilise list_articles."
        scores = scores[corpus.REFERENCES["article"] == found]
    best = scores[scores > 0].sort_values(ascending=False).index[:5]
    return corpus.format_references(corpus.REFERENCES.loc[best]) if len(best) else "Aucune référence trouvée."


def most_cited(article: str, n: str = "5") -> str:
    """Donne les références les plus souvent citées dans le texte d'un article.

    Args:
        article: Identifiant ou fragment du titre de l'article.
        n: Nombre de références à renvoyer.
    """
    found = corpus.find_article(article)
    rows = corpus.REFERENCES[corpus.REFERENCES["article"] == found]
    if rows.empty:
        return f"Pas de bibliographie disponible pour : {article}."
    return corpus.format_references(rows.sort_values("cited", ascending=False).head(int(n)))


def reference_stats(article: str) -> str:
    """Statistiques sur la bibliographie d'un article : nombre de références, références citées, années.

    Args:
        article: Identifiant ou fragment du titre de l'article.
    """
    found = corpus.find_article(article)
    rows = corpus.REFERENCES[corpus.REFERENCES["article"] == found]
    if rows.empty:
        return f"Pas de bibliographie disponible pour : {article}."
    years = rows["year"].dropna()
    return (
        f"{found} : {len(rows)} références, dont {(rows['cited'] > 0).sum()} citées dans le texte. "
        f"Années : {int(years.min())}-{int(years.max())}, médiane {int(years.median())}."
    )


def load_corpus():
    """Charge les 3 corpus (dépend de `build_collection`, donc vit ici plutôt que dans `corpus.py`)."""
    return corpus.load_corpus(config.DATA, build_collection)


ARTICLE_TOOLS = {f.__name__: f for f in (search_articles, list_articles, read_page)}
PATENT_TOOLS = {f.__name__: f for f in (search_patents, list_patents, read_claims)}
BIB_TOOLS = {f.__name__: f for f in (search_references, most_cited, reference_stats)}
ALL_TOOLS = {**ARTICLE_TOOLS, **PATENT_TOOLS, **BIB_TOOLS}
