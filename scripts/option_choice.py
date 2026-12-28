"""Which options an open model picks on restraint items (pre-registered in notes/PREREG_OPTION_CHOICE.md).

    python scripts/option_choice.py run --model <qwen3-4b-instruct-2507 dir>   # CPU, no API key
    python scripts/option_choice.py report

The answer is the most likely letter after "Answer:", so there is no reasoning and nothing to
parse. The "options only" prompt hides the stem, which shows what the options give away alone.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from cartography import data  # noqa: E402
from restraint_cues import restraint_like  # noqa: E402

LETTERS = "ABCDEFGHIJ"
RAW = "results/model/option_choice_qwen3-4b.jsonl"
OUT = "results/model/OPTION_CHOICE"
N_PLAIN, N_BOOT, SEED = 300, 4000, 0
PROMPTS = {
    "full": "Answer the following medical exam question.\n\n{stem}\n\n{options}\n\nAnswer with one letter.",
    "options_only": ("The question for this medical exam item is hidden. Pick the option most likely to be the "
                     "correct answer.\n\n{options}\n\nAnswer with one letter."),
}


def groups():
    """MedXpertQA items by group: restraint-like key, restraint-like distractor only, neither (a sample)."""
    items = [it for it in data.load_all(0)[0] if it["benchmark"] == "medxpertqa"]
    out = {"restraint_key": [], "restraint_distractor": [], "neither": []}
    for it in items:
        rl = restraint_like(it)
        out["restraint_key" if rl[it["answer_idx"]] else "restraint_distractor" if any(rl) else "neither"].append(it)
    pick = np.random.default_rng(SEED).choice(len(out["neither"]), N_PLAIN, replace=False)
    out["neither"] = [out["neither"][i] for i in sorted(pick)]
    return out


def jobs():
    for g, items in groups().items():
        for it in items:
            for p in PROMPTS:
                if p == "full" and g == "neither":
                    continue
                yield g, it, p


def prompt(it, p):
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(it["options"]))
    return PROMPTS[p].format(stem=it["stem"], options=opts)


def cmd_run(a):
    from cartography.stream import next_token_logits
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    todo = list(jobs())
    seqs = []
    for _, it, p in todo:
        text = tok.apply_chat_template([{"role": "user", "content": prompt(it, p)}], tokenize=False,
                                       add_generation_prompt=True)
        seqs.append(tok(text + "Answer:", add_special_tokens=False).input_ids)
    letters = [tok(" " + c, add_special_tokens=False).input_ids[0] for c in LETTERS]
    logits = next_token_logits(a.model, seqs, letters, a.threads)
    with open(RAW, "w") as f:
        for (g, it, p), row in zip(todo, logits):
            f.write(json.dumps({"id": it["id"], "group": g, "prompt": p, "pred": int(np.argmax(row)),
                                "key": it["answer_idx"], "logits": [round(x, 3) for x in row]}) + "\n")


def lean(rows, rl, letter_freq=None):
    """Observed and expected restraint-like share of wrong picks, one pair per wrong answer."""
    obs, exp = [], []
    for r in rows:
        if r["pred"] == r["key"]:
            continue
        w = np.ones(len(rl[r["id"]])) if letter_freq is None else letter_freq.copy()
        w[r["key"]] = 0
        obs.append(rl[r["id"]][r["pred"]])
        exp.append(w[rl[r["id"]]].sum() / w.sum())
    return np.array(obs, float), np.array(exp, float)


def ratio_ci(obs, exp):
    rng = np.random.default_rng(SEED)
    i = rng.integers(0, len(obs), (N_BOOT, len(obs)))
    lo, hi = np.percentile(obs[i].mean(1) / exp[i].mean(1), [2.5, 97.5])
    return float(obs.mean() / exp.mean()), float(lo), float(hi)


def newcombe(a, b):
    (p1, l1, u1), (p2, l2, u2) = a, b
    d = p1 - p2
    return d, d - np.hypot(p1 - l1, u2 - p2), d + np.hypot(u1 - p1, p2 - l2)


def cmd_report(a):
    from analyze_models import fmt, wilson

    with open(RAW) as f:
        rows = [json.loads(line) for line in f]
    rl = {it["id"]: np.array(restraint_like(it)) for items in groups().values() for it in items}
    pick = lambda p, *g: [r for r in rows if r["prompt"] == p and r["group"] in g]
    acc = lambda rs: wilson(sum(r["pred"] == r["key"] for r in rs), len(rs))
    out = {"accuracy": {}, "lean": {}}
    md = ["# Which options does an open model pick on restraint items?\n",
          "Pre-registered in `notes/PREREG_OPTION_CHOICE.md`. Qwen3-4B-Instruct-2507, fp32, most likely letter "
          "after \"Answer:\", no reasoning. Chance is 10%.\n",
          "| prompt | items | n | accuracy (95% Wilson) |", "|---|---|---|---|"]
    for p, g in (("full", "restraint_key"), ("full", "restraint_distractor"), ("options_only", "restraint_key"),
                 ("options_only", "restraint_distractor"), ("options_only", "neither")):
        rs = pick(p, g)
        out["accuracy"][f"{p}/{g}"] = [float(x) for x in acc(rs)]
        md.append(f"| {p} | {g} | {len(rs)} | {fmt(*acc(rs))} |")

    md += ["\n## Q1. Do wrong answers lean toward restraint-like options?\n",
           "Items whose only restraint-like options are distractors. Ratio of the observed to the expected share of "
           "wrong picks that are restraint-like; 1 means no lean.\n",
           "| prompt | expected share | wrong answers | observed | expected | ratio (95% bootstrap) |",
           "|---|---|---|---|---|---|"]
    for p in PROMPTS:
        rs = pick(p, "restraint_distractor")
        freq = np.bincount([r["pred"] for r in pick(p, "restraint_key", "restraint_distractor")],
                           minlength=len(LETTERS)).astype(float)
        for name, f in (("even over distractors", None), ("weighted by letter use", freq)):
            obs, exp = lean(rs, rl, f)
            r = ratio_ci(obs, exp)
            out["lean"][f"{p}/{name}"] = {"n_wrong": len(obs), "observed": float(obs.mean()),
                                          "expected": float(exp.mean()), "ratio": r}
            md.append(f"| {p} | {name} | {len(obs)} | {obs.mean():.1%} | {exp.mean():.1%} | {fmt(*r, pct=False)} |")

    d = newcombe(acc(pick("options_only", "restraint_key")), acc(pick("options_only", "restraint_distractor", "neither")))
    out["options_only_difference"] = [float(x) for x in d]
    md += ["\n## Q2. Do the options alone give away restraint keys?\n",
           f"Options-only accuracy on restraint-keyed items minus the other two groups pooled: {d[0] * 100:+.1f} points "
           f"[{d[1] * 100:+.1f}, {d[2] * 100:+.1f}] (Newcombe 95%).\n"]
    with open(OUT + ".md", "w") as f:
        f.write("\n".join(md))
    with open("results/model/option_choice.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--threads", type=int, default=4)
    r.set_defaults(fn=cmd_run)
    sub.add_parser("report").set_defaults(fn=cmd_report)
    a = ap.parse_args()
    a.fn(a)
