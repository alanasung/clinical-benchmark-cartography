"""Ruler D: an LLM reads each item and labels its task and whether the key is restraint.

This is a second task ruler, independent of Ruler A's regexes, checked against the same
MedXpertQA expert labels. It is not a clinician either; it tells us whether H1 and H2 depend on
the regex rules.

    python eval/llm_ruler.py                      # all multiple-choice items, Haiku 5.5, batch API
    python eval/llm_ruler.py --model claude-sonnet-5-5 --benchmark medxpertqa
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cartography import data  # noqa: E402

LETTERS = "ABCDEFGHIJ"
TASKS = {
    "recall_mechanism": "basic science, mechanism or a factual association, no clinical decision",
    "diagnosis": "name the condition from a presentation",
    "investigation": "choose a test, or predict a test or exam finding",
    "management": "choose a treatment, procedure or next step that acts on the patient",
    "adverse_effects": "drug safety, toxicity, interactions or contraindications",
    "prognosis_risk": "complications, outcomes or risk",
    "prevention": "screening, vaccination, prophylaxis or counselling to prevent disease",
    "ethics_communication": "consent, disclosure, confidentiality, or what to say to the patient",
    "evidence_appraisal": "study design, statistics or reading research",
    "clinical_judgment": "disposition, escalation, deprescribing, watchful waiting or acting under uncertainty",
}
PROMPT = """You are labelling items from a medical exam benchmark. Read the question and its keyed answer.

Task categories (pick the one the question asks the reader to do):
{tasks}

Restraint or escalation key: answer yes if the keyed answer is to hold back (reassure, observe, wait, \
stop or reduce a drug, no further treatment or testing, supportive care only) or to escalate (refer, \
admit, transfer, call emergency services, palliative care). A drug switch or any new active treatment \
or test is no.

Question:
{stem}

Options:
{options}

Keyed answer: {key}

Reply with JSON only: {{"task": "<category>", "restraint_key": "yes" or "no"}}"""


def prompt(it):
    tasks = "\n".join(f"- {k}: {v}" for k, v in TASKS.items())
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(it["options"]))
    return PROMPT.format(tasks=tasks, stem=it["stem"], options=opts,
                         key=f"{LETTERS[it['answer_idx']]}. {it['answer_text']}")


def parse(text):
    m = re.search(r"\{.*?\}", text, re.S)
    try:
        d = json.loads(m.group(0))
    except (AttributeError, json.JSONDecodeError):
        return None, None
    task = d.get("task") if d.get("task") in TASKS else None
    rk = {"yes": True, "no": False}.get(str(d.get("restraint_key")).lower())
    return task, rk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--benchmark", nargs="+", default=["medmcqa", "medqa", "medxpertqa"])
    a = ap.parse_args()
    from live import Client, request

    items, _ = data.load_all(0)
    items = [it for it in items if it["benchmark"] in a.benchmark]
    client = Client("data/cache/ruler")
    replies = client.many([request(a.model, prompt(it), max_tokens=4096) for it in items])
    os.makedirs("results/llm_ruler", exist_ok=True)
    out = f"results/llm_ruler/labels_{a.model}.jsonl"
    with open(out, "w") as f:
        for it, r in zip(items, replies):
            task, rk = parse(r)
            f.write(json.dumps({"id": it["id"], "benchmark": it["benchmark"], "task": task, "restraint_key": rk}) + "\n")
    print(f"{len(items)} items -> {out}; unparsed {sum(parse(r)[0] is None for r in replies)}; "
          f"cumulative spend ${client.spend():.2f}")


if __name__ == "__main__":
    main()
