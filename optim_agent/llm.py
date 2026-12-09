"""Client OpenRouter : function-calling natif, sorties structurées, suivi d'usage."""

import inspect
import json
import os
import re
import time

import pandas as pd
from openai import OpenAI
from pydantic import ValidationError

from . import config

client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])

USAGE = []  # un enregistrement par appel au LLM


def function_to_tool(func):
    """Construit le schéma OpenAI (function calling) d'un outil à partir de sa signature et de sa docstring."""
    sig = inspect.signature(func)
    doc = inspect.getdoc(func) or ""
    description = doc.split("\n\n")[0].strip()
    arg_docs = dict(re.findall(r"^\s*(\w+):\s*(.+)$", doc, re.MULTILINE))
    properties, required = {}, []
    for name, param in sig.parameters.items():
        properties[name] = {"type": "string", "description": arg_docs.get(name, "")}
        if param.default is inspect.Parameter.empty:
            required.append(name)
    return {"type": "function", "function": {"name": func.__name__, "description": description,
                                              "parameters": {"type": "object", "properties": properties, "required": required}}}


def tool_calls_to_text(tool_calls):
    """Reconstruit le format texte `<tool_call><function=...>` attendu par `parse_tool_calls`, a partir des tool_calls
    structures (fiables) renvoyes par l'API en function-calling natif."""
    blocks = []
    for call in tool_calls:
        try:
            args = json.loads(call.function.arguments or "{}")
        except json.JSONDecodeError:
            # Le modèle a coupé les arguments en plein milieu (max_tokens atteint avant la fin de la chaîne JSON).
            # Un appel sans paramètres (qui échouera proprement côté outil) vaut mieux qu'un crash qui ferait perdre
            # tout un run GEPA déjà payé en appels API (observé en pratique : plusieurs runs du batch perdus ainsi).
            args = {}
        params = "".join(f"<parameter={k}>{v}</parameter>" for k, v in args.items())
        blocks.append(f"<tool_call>\n<function={call.function.name}>{params}</function>\n</tool_call>")
    return "\n".join(blocks)


def generate(messages, max_new_tokens=300, tools=None, enable_thinking=False, agent="?", model=None, **gen_kwargs):
    """Génère la réponse de l'assistant via l'API OpenRouter et enregistre son coût dans USAGE.

    `model` est optionnel : par défaut `config.MODEL_NAME`, mais peut être surchargé pour comparer des modèles
    sans toucher au reste du pipeline.
    """
    start = time.time()
    # role="tool" exige un tool_call_id en API (pas dans le gabarit local) : on le repasse en "user" pour l'appel.
    api_messages = [{**m, "role": "user"} if m.get("role") == "tool" else m for m in messages]
    kwargs = {
        "model": model or config.MODEL_NAME, "messages": api_messages, "max_tokens": max_new_tokens,
        "extra_body": {"reasoning": {"enabled": False, "exclude": True}},  # sinon le budget part dans un canal caché
    }
    if tools:
        # function-calling natif de l'API : bien plus fiable que lui demander de reproduire un format texte invente,
        # que les modeles distants ne respectent pas de façon constante (balises manquantes, syntaxe improvisee...).
        kwargs["tools"] = [function_to_tool(t) for t in tools]
    kwargs["temperature"] = gen_kwargs.get("temperature", 0.7) if gen_kwargs.get("do_sample") else 0
    response = client.chat.completions.create(**kwargs)
    message = response.choices[0].message
    if message.tool_calls:
        text = tool_calls_to_text(message.tool_calls)
    else:
        text = message.content or ""
        if not text.strip():  # certains modeles renvoient le brouillon dans `reasoning` si le contenu final est vide
            text = getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None) or text
    usage = response.usage
    USAGE.append({
        "agent": agent, "prompt_tokens": usage.prompt_tokens if usage else 0,
        "new_tokens": usage.completion_tokens if usage else 0, "seconds": time.time() - start,
    })
    return text.strip()


def generate_structured(messages, schema, max_retries=3, agent="?", max_new_tokens=600, model=None):
    """Génère une réponse JSON validée par le modèle Pydantic `schema`."""
    fields = "\n".join(f"- {n} ({f.annotation.__name__}) : {f.description}" for n, f in schema.model_fields.items())
    instruction = (
        f"\n\nRéponds uniquement avec un objet JSON contenant les champs, sans aucun texte avant ou après, "
        f"et sans développer au-delà de ce qui est demandé :\n{fields}"
    )
    messages = messages[:-1] + [{**messages[-1], "content": messages[-1]["content"] + instruction}]
    for attempt in range(max_retries):
        raw = generate(messages, max_new_tokens=max_new_tokens, agent=agent, model=model,
                        **({"do_sample": True, "temperature": 0.7} if attempt else {}))
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        try:
            return schema.model_validate_json(match.group(0) if match else raw)
        except ValidationError:
            pass
    raise ValueError(f"Pas de JSON valide après {max_retries} tentatives : {raw}")


def usage_summary(records=None):
    """Coût par agent : nombre d'appels, tokens lus et générés, secondes."""
    frame = pd.DataFrame(records if records is not None else USAGE)
    if frame.empty:
        return frame
    summary = frame.groupby("agent").agg(
        appels=("seconds", "size"), tokens_lus=("prompt_tokens", "sum"), tokens_générés=("new_tokens", "sum"), secondes=("seconds", "sum"),
    )
    return summary.sort_values("secondes", ascending=False).round(1)
