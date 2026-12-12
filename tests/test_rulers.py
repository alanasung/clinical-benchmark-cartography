import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cartography import blueprint as bp  # noqa: E402
from cartography import coverage as cv  # noqa: E402


def item(stem, answer="X", bench="medqa"):
    return {"benchmark": bench, "stem": stem, "answer_text": answer, "options": [answer, "Y"]}


def test_task_lead_ins():
    v = "A 54-year-old man presents with chest pain. "
    assert bp.classify_task(item(v + "Which of the following is the most likely diagnosis?")) == "diagnosis"
    assert bp.classify_task(item(v + "What is the mechanism of action of the drug given?")) == "recall_mechanism"
    assert bp.classify_task(item(v + "Which of the following is the most appropriate next step in management?",
                                 "Start aspirin")) == "management"
    assert bp.classify_task(item(v + "Which of the following is the most appropriate next step in management?",
                                 "Reassurance")) == "clinical_judgment"
    assert bp.classify_task(item(v + "Which of the following is the most appropriate next step?",
                                 "CT angiography of the chest")) == "investigation"


def test_restraint_excludes_switches_and_referred_pain():
    assert bp.gold_is_restraint(item("q", "Observation"))
    assert bp.gold_is_restraint(item("q", "No further testing is needed"))
    assert not bp.gold_is_restraint(item("q", "Discontinue methimazole, start propylthiouracil"))
    assert not bp.gold_is_restraint(item("q", "Referred pain in the right lower quadrant"))


def test_population():
    assert bp.classify_population(item("A 3-week-old boy is brought in.")) == "pediatric"
    assert bp.classify_population(item("A 30-year-old woman at 20 weeks' gestation")) == "pregnant"
    assert bp.classify_population(item("A 70-year-old man")) == "older_adult"
    assert bp.classify_population(item("Drug of choice for absence seizure is")) == "no_patient"


def test_coverage_metrics():
    uniform = np.ones(4) / 4
    assert abs(cv.effective_number(uniform) - 4) < 1e-9
    assert cv.effective_number(np.array([1.0, 0, 0, 0])) == 1
    assert cv.jsd(uniform, uniform) < 1e-12
    assert cv.novel_mass(np.array([0.5, 0.5]), np.array([1.0, 0.0])) == 0.5


def test_competency_gap_coverage():
    rng = np.random.default_rng(0)
    a = rng.random((50, 20))
    b = rng.random((50, 20))
    a[:, 0] = 0
    b[:, 0] = 0          # feature 0 never activates -> missing
    a[:, 1] *= 10        # feature 1 heavily used -> over-represented
    out = cv.competency_gap_coverage({"a": a, "b": b})
    assert out["missing"][0] and not out["missing"][1]
    assert out["over"][1]


def test_blindspot_delta_direction():
    ref = np.ones((100, 3)) + np.random.default_rng(0).normal(0, 0.1, (100, 3))
    bench = ref.copy()
    bench[:, 0] += 1     # exaggerated
    bench[:, 1] -= 1     # suppressed
    d = cv.blindspot_delta(bench, ref)
    assert d[0] > 0.9 and d[1] < 0.1 and 0.3 < d[2] < 0.7
