"""Chargement des trois corpus (articles, brevets, bibliographies) et résolution des citations."""

import difflib
import html
import re
from collections import Counter

import numpy as np
import pandas as pd
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

from . import config


def load_pages(path):
    pages = []
    for number, page in enumerate(PdfReader(path).pages, start=1):
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", page.extract_text() or "")
        pages.append({"source": path.stem, "page": number, "text": re.sub(r"\s+", " ", text).strip()})
    return pages


def chunk_text(text, size=1000, overlap=200):
    chunks, current = [], []
    for word in text.split():
        if current and len(" ".join(current + [word])) > size:
            chunks.append(" ".join(current))
            while current and (len(" ".join(current)) > overlap or len(" ".join(current + [word])) > size):
                current.pop(0)
        current.append(word)
    return chunks + ([" ".join(current)] if current else [])


def format_context(results):
    return "\n\n".join(f"[{i}] ({c['source']}, page {c['page']})\n{c['text']}" for i, c in enumerate(results, start=1))


def format_references(rows):
    return "\n".join(
        f"- {r.article} / {r.key} ({int(r.year) if pd.notna(r.year) else 'année ?'}) : {r.title[:200]} ; {r.author[:80] or 'auteurs ?'} [cité {r.cited} fois]"
        for r in rows.itertuples()
    )


def strip_tags(text):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text))).strip()


def load_patent(path):
    patent = {"id": None, "date": None, "title": path.stem, "description": "", "claims": []}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 8:
            continue
        _, number, _, date, _, kind, _, text = parts[:8]
        patent["id"], patent["date"] = f"EP{number}", date
        if kind == "TITLE":
            patent["title"] = text.strip()
        elif kind == "DESCR":
            patent["description"] += strip_tags(text)
        elif kind == "CLAIM":
            patent["claims"] += [strip_tags(c) for c in re.findall(r"<claim-text>(.*?)</claim>", text, re.DOTALL)]
    return patent


def clean_latex(text):
    text = re.sub(r"\\[a-zA-Z]+\*?", " ", text)
    return re.sub(r"\s+", " ", re.sub(r"[{}~\\$]", " ", text)).strip()


def bib_field(body, name):
    match = re.search(rf"\b{name}\s*=\s*[{{\"](.+?)[}}\"]\s*,?\s*\n", body + "\n", re.IGNORECASE | re.DOTALL)
    return clean_latex(match.group(1)) if match else ""


def find_article(name):
    """Identifiant d'article le plus proche d'un nom approximatif (fragment, titre...)."""
    norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower().replace("&", "and")).strip()
    exact = [a for a in TITLES if norm(name) and norm(name) in norm(a)]
    if len(exact) == 1:
        return exact[0]
    best = max(TITLES, key=lambda a: difflib.SequenceMatcher(None, norm(name), norm(a)).ratio())
    return best if difflib.SequenceMatcher(None, norm(name), norm(best)).ratio() > 0.5 else None


def find_patent(name):
    name = name.strip()
    if name.upper().replace(" ", "") in PATENTS:
        return name.upper().replace(" ", "")
    matches = [i for i, p in PATENTS.items() if name.lower() in p["title"].lower()]
    return matches[0] if len(matches) == 1 else None


def load_bibliography(bib_path):
    article = find_article(bib_path.stem)
    tex_path = bib_path.with_suffix(".tex")
    tex = tex_path.read_text(encoding="utf-8", errors="ignore") if tex_path.exists() else ""
    cited = Counter(
        key.strip() for keys in re.findall(r"\\\w*cite\w*\*?(?:\[[^\]]*\])*\{([^}]*)\}", tex) for key in keys.split(",")
    )
    text = bib_path.read_text(encoding="utf-8", errors="ignore")
    entries = []
    for match in re.finditer(r"^[ \t]*@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)(?=^[ \t]*@\w+\s*\{|\Z)", text, re.MULTILINE | re.DOTALL):
        kind, key, body = match.groups()
        if kind.lower() in {"string", "comment", "preamble"}:
            continue
        year = bib_field(body, "year") or next(iter(re.findall(r"\b(19\d\d|20\d\d)\b", body)[-1:]), "")
        entries.append({
            "article": article, "key": key, "title": bib_field(body, "title"), "author": bib_field(body, "author"),
            "year": int(year[:4]) if year[:4].isdigit() else None, "cited": cited.get(key, 0),
        })
    return entries


def vector_search(query, embed_query_fn, k=5, where=None, index=None):
    index = collection if index is None else index
    result = index.query(query_embeddings=[embed_query_fn(query)], n_results=k, where=where)
    rows = zip(result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0])
    return [{"id": i, "text": text, "score": 1 - distance, **meta} for i, text, meta, distance in rows]


def cited_text(kind, target, claim, embed_query_fn):
    """Le texte auquel renvoie une citation (ou None si elle ne désigne rien)."""
    if kind == "article":
        name, _, page = target.partition(", p.")
        source = find_article(name)
        if source is None:
            return None
        if page.strip().isdigit():
            return next((p["text"] for p in pages if p["source"] == source and p["page"] == int(page)), None)
        return format_context(vector_search(claim, embed_query_fn, 3, where={"source": source}))
    if kind == "brevet":
        patent = find_patent(target.split(",")[0])
        return None if patent is None else "\n\n".join(
            c["text"] for c in vector_search(claim, embed_query_fn, 3, where={"source": patent}, index=patent_index)
        )
    article, _, key = target.partition("/")
    rows = REFERENCES[(REFERENCES["article"] == find_article(article)) & (REFERENCES["key"] == key.strip())]
    return None if rows.empty else format_references(rows)


def load_corpus(data_dir=None, build_collection=None):
    """Charge les 3 corpus et construit leurs index. `build_collection(name, chunks, titles)` vient de `retrieval.py`
    (dépend de l'embedder) ; on l'injecte ici pour éviter un import circulaire."""
    global DATA, pdf_paths, patent_paths, bib_paths, TITLES, pages, chunks, collection
    global PATENTS, patent_chunks, patent_index, REFERENCES, tokenize, ref_bm25

    DATA = data_dir or config.DATA
    pdf_paths = sorted((DATA / "arxiv").glob("*.pdf"))
    patent_paths = sorted((DATA / "patents").glob("*.txt"))
    bib_paths = sorted((DATA / "latex").glob("*.bib"))
    assert pdf_paths and patent_paths and bib_paths, "Corpus introuvable."

    TITLES = {path.stem: path.stem.replace("_", " ") for path in pdf_paths}
    pages = [page for path in pdf_paths for page in load_pages(path)]
    chunks = [
        {"id": f"{p['source']}-p{p['page']}-{i}", "source": p["source"], "page": p["page"], "text": text}
        for p in pages for i, text in enumerate(chunk_text(p["text"]))
    ]
    collection = build_collection("articles", chunks, [TITLES[c["source"]] for c in chunks])

    PATENTS = {p["id"]: p for p in map(load_patent, patent_paths)}
    patent_chunks = []
    for p in PATENTS.values():
        for i, text in enumerate(chunk_text(p["description"])):
            patent_chunks.append({"id": f"{p['id']}-d{i}", "source": p["id"], "page": 0, "part": "description", "text": text})
        for n, claim in enumerate(p["claims"], start=1):
            for i, text in enumerate(chunk_text(claim)):
                patent_chunks.append({"id": f"{p['id']}-c{n}-{i}", "source": p["id"], "page": n, "part": "revendication", "text": text})
    patent_index = build_collection("brevets", patent_chunks, [PATENTS[c["source"]]["title"] for c in patent_chunks])

    REFERENCES = pd.DataFrame([entry for path in bib_paths for entry in load_bibliography(path)])
    tokenize = lambda text: re.findall(r"\w+", str(text).lower())
    ref_bm25 = BM25Okapi([tokenize(f"{r.title} {r.author} {r.key}") for r in REFERENCES.itertuples()])
    return len(pages), collection.count(), len(PATENTS), patent_index.count(), len(REFERENCES)
