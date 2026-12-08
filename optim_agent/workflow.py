"""L'équipe d'agents : superviseur, spécialistes, rédacteur, relecteur. Graphe LangGraph.

Comportement identique au notebook. Seule différence (étape 01 du devoir) : les prompts fixes viennent de
`prompts.get_prompt(...)` au lieu d'être écrits en dur, pour pouvoir être substitués par un optimiseur.
"""

import operator
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from . import config, llm, retrieval, scoring
from .prompts import get_prompt

CALL_RE = re.compile(r"<tool_call>\s*<function=(.*?)>(.*?)(?:</function>|</tool_call>)", re.DOTALL)  # une seule des deux fermetures suffit
PARAM_RE = re.compile(r"<parameter=(.*?)>(.*?)</parameter>", re.DOTALL)


def parse_tool_calls(text):
    return [
        {"name": name.strip(), "arguments": {key.strip(): value.strip() for key, value in PARAM_RE.findall(body)}}
        for name, body in CALL_RE.findall(text)
    ]


def execute(call, tools):
    """Exécute un appel avec les seuls outils de l'agent ; une erreur est renvoyée au modèle."""
    name = call["name"]
    if name not in tools:
        content = f"Erreur : outil inconnu « {name} ». Outils disponibles : {', '.join(tools)}."
    else:
        try:
            content = str(tools[name](**call["arguments"]))
        except Exception as error:
            content = f"Erreur lors de l'appel à {name} : {error}"
    return {"role": "tool", "name": name, "content": content}


def label_evidence(call, content):
    """Ajoute à un résultat d'outil les citations au format imposé, pour que le LLM n'ait qu'à les recopier."""
    name, args = call["name"], call["arguments"]
    if name == "search_articles":
        return re.sub(r"\[\d+\] \(([^,()]+), page (\d+)\)", r"[article:\1, p. \2]", content)
    if name == "read_page" and any(p["text"] == content for p in retrieval.corpus.pages):
        return f"[article:{args['source'].strip()}, p. {args['page'].strip()}]\n{content}"
    if name == "search_patents":
        return re.sub(r"\[\d+\] \((EP\d+), [^)]*\)", r"[brevet:\1]", content)
    if name == "list_patents":
        return re.sub(r"^- (EP\d+) ", r"- [brevet:\1] ", content, flags=re.MULTILINE)
    if name == "read_claims" and content.startswith("Revendication "):
        return f"[brevet:{retrieval.corpus.find_patent(args['patent'])}]\n{content}"
    if name in ("search_references", "most_cited"):
        return re.sub(r"^- (\S+) / (\S+) \(", r"- [réf:\1/\2] (", content, flags=re.MULTILINE)
    return content


def consulted_sources(content):
    """Sources (« type:identifiant ») présentes dans un résultat d'outil."""
    return {f"{kind}:{name.strip()}" for kind, name in re.findall(r"\[(article|brevet|réf):([^\],/]+)", content)}


def tool_loop(system, task, tools, max_steps, agent):
    """Alterne LLM et outils, au plus `max_steps` tours, puis force une conclusion sans outil."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": task}]
    evidence, consulted, events, seen = [], set(), [], set()
    for step in range(max_steps + 1):
        last = step == max_steps
        if last:
            messages[0] = {"role": "system", "content": system + " Budget épuisé : conclus maintenant, sans appeler d'outil."}
        answer = llm.generate(messages, max_new_tokens=config.NOTE_TOKENS, tools=None if last else list(tools.values()), agent=agent)
        messages.append({"role": "assistant", "content": answer})
        calls = parse_tool_calls(answer)
        if last or not calls:
            break
        for call in calls:
            name = call["name"]
            key = (name, tuple(sorted(call["arguments"].items())))
            if key in seen:  # garde-fou contre les boucles, gardé dans la trace
                result = {"role": "tool", "name": name, "content": "Appel déjà effectué : change de requête ou conclus."}
                events.append({"agent": agent, "event": "appel répété", "detail": str(call)})
            else:
                seen.add(key)
                result = execute(call, tools)
                if name not in tools:
                    events.append({"agent": agent, "event": "outil hors rôle", "detail": str(call)})
                else:
                    result["content"] = label_evidence(call, result["content"])[:config.MAX_TOOL_CHARS]
                    found = consulted_sources(result["content"])
                    if found or name in ("reference_stats", "list_articles"):
                        evidence.append(result["content"])
                    if not name.startswith("list_"):  # lister un corpus n'est pas le consulter
                        consulted |= found
                    events.append({"agent": agent, "event": "outil", "detail": f"{name}({call['arguments']})"})
            messages.append(result)
    return answer, evidence, consulted, events


def trim(evidence, limit):
    """Partage la place disponible entre les extraits, pour ne pas perdre entièrement les derniers."""
    if not evidence:
        return ""
    share = limit // len(evidence)
    return "\n\n".join(e[:share] for e in evidence)


def ask_json(system, user, schema, example, agent, max_new_tokens=600, retries=2):
    """Sortie JSON validée par `schema`, avec un exemple de format. None en cas d'échec."""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"{user}\n\nRéponds uniquement avec un objet JSON de cette forme :\n{example}"},
    ]
    for attempt in range(retries):
        sampling = {"do_sample": True, "temperature": 0.7} if attempt else {}
        raw = llm.generate(messages, max_new_tokens=max_new_tokens, agent=agent, **sampling)
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        try:
            return schema.model_validate_json(match.group(0) if match else raw)
        except Exception:
            pass
    return None


# --- État et schémas ---

class Task(BaseModel):
    agent: Literal["articles", "brevets", "bibliographie"]
    tache: str


class Plan(BaseModel):
    taches: list[Task]


class Fact(BaseModel):
    fait: str
    citation: str


class Facts(BaseModel):
    faits: list[Fact]


class Verdict(BaseModel):
    raison: str
    appuyee: bool


class TeamState(TypedDict):
    question: str
    transmission: str
    with_reviewer: bool
    start: int
    tasks: list
    reports: Annotated[list, operator.add]
    consulted: Annotated[list, operator.add]
    note: str
    problems: list
    revisions: int
    trace: Annotated[list, operator.add]


def calls_left(state):
    return config.MAX_CALLS - (len(llm.USAGE) - state["start"])


SPECIALISTS = {
    "articles": (retrieval.ARTICLE_TOOLS, "les synthèses scientifiques (en anglais)"),
    "brevets": (retrieval.PATENT_TOOLS, "les brevets européens (en anglais)"),
    "bibliographie": (retrieval.BIB_TOOLS, "les bibliographies des synthèses : références, auteurs, nombre de citations"),
}


def supervisor_node(state):
    roles = "\n".join(f"- {name} : {description}" for name, (_, description) in SPECIALISTS.items())
    plan = ask_json(
        get_prompt("supervisor_system"),
        f"Question : {state['question']}\n\nSpécialistes disponibles :\n{roles}\n\n"
        f"Décompose la question en {config.MAX_TASKS} tâches au maximum. Chaque tâche doit se comprendre seule, "
        "car le spécialiste ne voit pas la question. Ne délègue pas deux fois la même chose.",
        Plan, '{"taches": [{"agent": "articles|brevets|bibliographie", "tache": "..."}]}', agent="superviseur",
    )
    if plan and plan.taches:
        tasks = [t.model_dump() for t in plan.taches[:config.MAX_TASKS]]
        events = [{"agent": "superviseur", "event": "délégation", "detail": f"{t['agent']} : {t['tache']}"} for t in tasks]
        if len(plan.taches) > config.MAX_TASKS:
            events.append({"agent": "superviseur", "event": "tâches ignorées", "detail": str(plan.taches[config.MAX_TASKS:])})
    else:
        tasks = [{"agent": name, "tache": state["question"]} for name in SPECIALISTS]
        events = [{"agent": "superviseur", "event": "plan invalide", "detail": "question transmise à tous"}]
    return {"tasks": tasks, "trace": events}


def run_specialist(task, transmission, max_steps):
    """Exécute une tâche et renvoie (rapport, sources consultées, événements)."""
    name = task["agent"]
    tools, description = SPECIALISTS[name]
    system = get_prompt("specialist_role").format(name=name, description=description) + get_prompt("citation_rules")
    answer, evidence, consulted, events = tool_loop(system, task["tache"], tools, max_steps, agent=name)
    if not any(e["event"] == "outil" for e in events):
        events.append({"agent": name, "event": "aucun outil appelé", "detail": answer})
    if transmission == "brut":
        content = trim(evidence, config.MAX_REPORT_CHARS)
    elif transmission == "résumé":
        content = answer
    else:  # faits structurés
        extracts = trim(evidence, 8000)
        facts = ask_json(
            get_prompt("facts_extraction_system") + get_prompt("citation_rules"),
            f"Tâche : {task['tache']}\n\nExtraits :\n{extracts}\n\nDonne au plus 5 faits utiles à la tâche, en français.",
            Facts, '{"faits": [{"fait": "...", "citation": "[...]"}]}', agent=name, max_new_tokens=700,
        ) if extracts else None
        lines = []
        for fact in facts.faits if facts else []:
            citation = f"[{fact.citation.strip(' []')}]"
            if citation in extracts:
                lines.append(f"- {fact.fait.strip().rstrip(' .')} {citation}.")
            else:
                events.append({"agent": name, "event": "fait rejeté (citation absente des extraits)", "detail": f"{fact.fait} {citation}"})
        content = "\n".join(lines)
    content = content or "Aucune information trouvée."
    events.append({"agent": name, "event": "rapport", "detail": content})
    return f"### {name} : {task['tache']}\n{content}", sorted(consulted), events


def specialists_node(state):
    # Plus de GPU unique a se disputer (LLM sur OpenRouter) : les specialistes tournent en parallele.
    reports, consulted, events = [], [], []
    runnable, reserved = [], 0
    for task in state["tasks"]:
        steps = min(config.SPECIALIST_STEPS, calls_left(state) - 3 - reserved)
        if steps < 1:
            events.append({"agent": task["agent"], "event": "budget épuisé", "detail": task["tache"]})
            continue
        reserved += steps
        runnable.append((task, steps))

    with ThreadPoolExecutor(max_workers=max(1, len(runnable))) as pool:
        futures = [pool.submit(run_specialist, task, state["transmission"], steps) for task, steps in runnable]
        results = [f.result() for f in futures]

    for report, sources, task_events in results:
        reports.append(report)
        consulted += sources
        events += task_events
    return {"reports": reports, "consulted": consulted, "trace": events}


def writer_node(state):
    reports = [r for r in state["reports"] if not r.endswith("Aucune information trouvée.")]
    request = f"Question : {state['question']}\n\nRapports des spécialistes :\n\n" + "\n\n".join(reports)
    if state["problems"]:
        request += (
            f"\n\nTa note précédente :\n{state['note']}\n\nLe relecteur a rejeté ces points. Pour chacun, corrige la phrase "
            "et cite-la à partir des rapports, ou supprime-la :\n"
            + "\n".join(f"- {p}" for p in state["problems"])
        )
    note = llm.generate(
        [{"role": "system", "content": get_prompt("writer_role") + get_prompt("note_rules")}, {"role": "user", "content": request}],
        max_new_tokens=config.NOTE_TOKENS, agent="rédacteur",
    )
    note = scoring.tidy_citations(note)
    event = {"agent": "rédacteur", "event": "note", "detail": note, "consulted": sorted(set(state["consulted"]))}
    return {"note": note, "trace": [event]}


def reviewer_node(state):
    """Relit les sources citées et renvoie au travail si besoin."""
    cited = {}
    for claim, kind, target in scoring.extract_citations(state["note"]):
        cited.setdefault(claim, {})[(kind, target)] = None
    problems, tasks, events = [], [], []
    if not cited:
        problems.append("La note ne contient aucune citation au format imposé.")
    if config.CHECK_UNCITED:
        problems += [f"Phrase sans citation : « {s} »" for s in scoring.uncited_sentences(state["note"])]
    checks = max(0, min(config.MAX_CHECKS, calls_left(state)))
    if len(cited) > checks:
        events.append({"agent": "relecteur", "event": "phrases non vérifiées", "detail": str(list(cited)[checks:])})
    for claim, citations in list(cited.items())[:checks]:
        sources = [retrieval.cited_text(kind, target, claim) for kind, target in citations]
        labels = ", ".join(f"{kind}:{target}" for kind, target in citations)
        if None in sources:
            reason = "une source citée n'existe pas"
        else:
            extracts = "\n\n".join(s[:6000 // len(sources)] for s in sources)
            verdict = ask_json(
                get_prompt("reviewer_system"),
                f"Textes sources :\n{extracts}\n\nAffirmation : {claim}",
                Verdict, '{"raison": "une phrase", "appuyee": true ou false}', agent="relecteur", max_new_tokens=200, retries=1,
            )
            if verdict is None:
                events.append({"agent": "relecteur", "event": "verdict illisible", "detail": claim})
                continue
            if verdict.appuyee:
                continue
            reason = verdict.raison
        problems.append(f"« {claim} » [{labels}] : {reason}")
        for kind, target in citations:
            specialist = {"article": "articles", "brevet": "brevets", "réf": "bibliographie"}[kind]
            task = {"agent": specialist, "tache": f"Vérifie dans le corpus et corrige si nécessaire : « {claim} » (source citée : {target})."}
            if task not in tasks and len(tasks) < config.MAX_REVISION_TASKS:
                tasks.append(task)
    events += [{"agent": "relecteur", "event": "rejet", "detail": p} for p in problems]
    if not problems:
        events.append({"agent": "relecteur", "event": "note acceptée", "detail": f"{len(cited)} phrases citées"})
    return {"problems": problems, "tasks": tasks, "revisions": state["revisions"] + 1, "trace": events}


def after_writer(state) -> Literal["relecteur", "fin"]:
    return "relecteur" if state["with_reviewer"] and state["revisions"] == 0 else "fin"


def after_reviewer(state) -> Literal["specialistes", "fin"]:
    return "specialistes" if state["problems"] and calls_left(state) > 0 else "fin"


def build_graph():
    builder = StateGraph(TeamState)
    builder.add_node("superviseur", supervisor_node)
    builder.add_node("specialistes", specialists_node)
    builder.add_node("redacteur", writer_node)
    builder.add_node("relecteur", reviewer_node)
    builder.add_edge(START, "superviseur")
    builder.add_edge("superviseur", "specialistes")
    builder.add_edge("specialistes", "redacteur")
    builder.add_conditional_edges("redacteur", after_writer, {"relecteur": "relecteur", "fin": END})
    builder.add_conditional_edges("relecteur", after_reviewer, {"specialistes": "specialistes", "fin": END})
    return builder.compile()


team = build_graph()


def run_team(question, transmission="faits", with_reviewer=True):
    assert transmission in ("brut", "résumé", "faits"), "transmission inconnue"
    start_time, start = time.time(), len(llm.USAGE)
    state = team.invoke({
        "question": question, "transmission": transmission, "with_reviewer": with_reviewer, "start": start,
        "tasks": [], "reports": [], "consulted": [], "note": "", "problems": [], "revisions": 0, "trace": [],
    })
    return {
        "note": state["note"], "consulted": set(state["consulted"]), "trace": state["trace"],
        "usage": llm.USAGE[start:], "seconds": time.time() - start_time,
    }


def run_single(question):
    """La référence : un seul agent, les neuf outils."""
    start_time, start = time.time(), len(llm.USAGE)
    system = get_prompt("reference_role") + get_prompt("note_rules")
    note, _, consulted, events = tool_loop(system, question, retrieval.ALL_TOOLS, config.REF_STEPS, agent="référence")
    note = scoring.tidy_citations(note)
    return {
        "note": note, "consulted": consulted, "trace": events + [{"agent": "référence", "event": "note", "detail": note}],
        "usage": llm.USAGE[start:], "seconds": time.time() - start_time,
    }


def show_trace(output, width=300):
    """Qui a fait quoi, dans l'ordre."""
    for i, e in enumerate(output["trace"], start=1):
        detail = e["detail"].replace("\n", " ")
        print(f"{i:>2}. [{e['agent']}] {e['event']} : {detail[:width]}")
