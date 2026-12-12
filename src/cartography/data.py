"""Download public medical QA benchmarks and normalise them to one schema.

Every item becomes a dict:
    id, benchmark, stem, options (list[str]), answer_idx (int or None), answer_text, meta (dict)

The canonical copies of these datasets live on the Hugging Face Hub. The mirrors below are
public GitHub copies, used because they are reachable from restricted networks. Checksums of
what was downloaded are written to data/MANIFEST.json so a run can be checked against another.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import random
import subprocess
import urllib.request

RAW = os.path.join("data", "raw")

SOURCES = {
    "medqa": "https://raw.githubusercontent.com/gersteinlab/MedAgents/main/datasets/MedQA/test.jsonl",
    "medxpertqa": "https://raw.githubusercontent.com/TsinghuaC3I/MedXpertQA/main/eval/data/medxpertqa/input/medxpertqa_text_input.jsonl",
    "pubmedqa": "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json",
    # MedMCQA train split, re-shared as one JSON file per subject/topic.
    "medmcqa_repo": "https://github.com/zenineasa/MedMCQASplit.git",
}

BENCHMARKS = ["medmcqa", "medqa", "medxpertqa", "pubmedqa"]
MEDMCQA_SAMPLE = 2000  # items analysed; the rest of MedMCQA train becomes the shortcut corpus


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch() -> dict:
    os.makedirs(RAW, exist_ok=True)
    manifest = {}
    for name in ("medqa", "medxpertqa", "pubmedqa"):
        ext = ".json" if name == "pubmedqa" else ".jsonl"
        path = os.path.join(RAW, name + ext)
        if not os.path.exists(path):
            print(f"downloading {name}")
            urllib.request.urlretrieve(SOURCES[name], path)
        manifest[name] = {"url": SOURCES[name], "sha256": _sha(path)}
    repo = os.path.join(RAW, "MedMCQASplit")
    if not os.path.exists(repo):
        print("cloning MedMCQA split (~140 MB)")
        subprocess.run(["git", "clone", "--depth", "1", "-q", SOURCES["medmcqa_repo"], repo], check=True)
    sha = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    manifest["medmcqa"] = {"url": SOURCES["medmcqa_repo"], "commit": sha}
    with open(os.path.join("data", "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def _load_medqa():
    out = []
    with open(os.path.join(RAW, "medqa.jsonl")) as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            keys = sorted(r["options"])
            opts = [r["options"][k] for k in keys]
            out.append(dict(id=f"medqa-{i}", benchmark="medqa", stem=r["question"], options=opts,
                            answer_idx=keys.index(r["answer_idx"]), answer_text=r["answer"],
                            meta={"step": r.get("meta_info")}))
    return out


def _load_medxpertqa():
    out = []
    with open(os.path.join(RAW, "medxpertqa.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            stem = r["question"].split("\nAnswer Choices:")[0].strip()
            letters = [o["letter"] for o in r["options"]]
            opts = [o["content"] for o in r["options"]]
            gold = r["label"][0] if isinstance(r["label"], list) else r["label"]
            idx = letters.index(gold)
            out.append(dict(id=f"medxpertqa-{r['id']}", benchmark="medxpertqa", stem=stem, options=opts,
                            answer_idx=idx, answer_text=opts[idx],
                            meta={"expert_task": r["medical_task"], "expert_system": r["body_system"],
                                  "question_type": r["question_type"]}))
    return out


def _load_pubmedqa():
    with open(os.path.join(RAW, "pubmedqa.json")) as f:
        d = json.load(f)
    out = []
    for pmid, r in d.items():
        opts = ["yes", "no", "maybe"]
        context = " ".join(r["CONTEXTS"])
        out.append(dict(id=f"pubmedqa-{pmid}", benchmark="pubmedqa", stem=r["QUESTION"], options=opts,
                        answer_idx=opts.index(r["final_decision"]), answer_text=r["final_decision"],
                        meta={"context": context, "mesh": r.get("MESHES", []), "year": r.get("YEAR")}))
    return out


def _medmcqa_all():
    rows = []
    for path in sorted(glob.glob(os.path.join(RAW, "MedMCQASplit", "Data", "train", "*", "*.json"))):
        with open(path) as f:
            rows.extend(json.load(f))
    rows.sort(key=lambda r: r["id"])  # deterministic order regardless of filesystem
    return rows


def load_medmcqa(seed: int = 0):
    """Returns (sampled benchmark items, remaining rows used as the shortcut corpus)."""
    rows = _medmcqa_all()
    rng = random.Random(seed)
    # only single-answer items with a valid key
    pool = [r for r in rows if r.get("choice_type") == "single" and r.get("cop") in (1, 2, 3, 4)]  # cop is 1-indexed in this release
    sample = rng.sample(pool, MEDMCQA_SAMPLE)
    sampled_ids = {r["id"] for r in sample}
    items = []
    for r in sample:
        opts = [r["opa"], r["opb"], r["opc"], r["opd"]]
        items.append(dict(id=f"medmcqa-{r['id']}", benchmark="medmcqa", stem=r["question"], options=opts,
                          answer_idx=r["cop"] - 1, answer_text=opts[r["cop"] - 1],
                          meta={"subject": r.get("subject_name"), "topic": r.get("topic_name")}))
    corpus = [r for r in rows if r["id"] not in sampled_ids]
    return items, corpus


def load_all(seed: int = 0):
    medmcqa, corpus = load_medmcqa(seed)
    items = medmcqa + _load_medqa() + _load_medxpertqa() + _load_pubmedqa()
    return items, corpus


def item_text(item: dict, with_options: bool = True) -> str:
    """Text a ruler sees. Options are included because they carry the concepts being tested."""
    parts = [item["stem"]]
    if with_options and item["benchmark"] != "pubmedqa":
        parts += item["options"]
    return " \n".join(parts)
