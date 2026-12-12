"""Ruler A: a clinical blueprint.

Three axes, chosen from how medicine is actually examined and practised rather than from what
any model happens to represent:

* system   - organ system, after the USMLE content outline (14 values)
* task     - what the clinician is asked to *do*, after the USMLE physician-task list plus the
             ACGME competencies that exams under-sample (11 values)
* population - who the patient is (pediatric, pregnant, older adult, adult, no patient)

Every rule is a readable regular expression. That is deliberate: a reviewer can disagree with a
rule and change it, which is not possible with a learned classifier. The cost is recall, so the
"unclassified" rate is reported as a result about this ruler, never hidden.

Validated in scripts/02_rulers.py against MedXpertQA's expert body-system and task labels, and
by hand on the sample in annotation/.
"""
from __future__ import annotations

import re

# Task axis
TASKS = [
    "recall_mechanism",      # basic science, factual association ("X is seen in")
    "diagnosis",             # name the condition from a patient presentation
    "investigation",         # choose a test, or predict a finding
    "management",            # choose a treatment or the next step
    "adverse_effects",       # drug safety, toxicity, contraindication
    "prognosis_risk",        # complications, outcomes, risk
    "prevention",            # screening, vaccination, prophylaxis, counselling
    "ethics_communication",  # consent, disclosure, confidentiality, what to say
    "evidence_appraisal",    # study design, statistics, reading research
    "clinical_judgment",     # disposition, escalation, deprescribing, uncertainty
    "unclassified",
]

# Highest priority first. Lead-ins are matched lowercase.
_EXPLICIT = [
    (r"most likely diagnosis|diagnosis (is|in this|of this)|what is the diagnosis|probable diagnosis|likely diagnosis", "diagnosis"),
    (r"next (best |most appropriate )?step in (the )?management|most appropriate (next step in )?management", "management"),
    (r"next (best |most appropriate )?step in (the )?(diagnosis|evaluation|work-?up|diagnostic)", "investigation"),
    (r"mechanism of action|mechanism|patho-?physiolog|pathogenesis", "recall_mechanism"),
]

_JUDGMENT = (r"\b(admit|admission|discharg\w*|disposition|referral|refer (him|her|the patient)|"
             r"transfer|observ(e|ation)|watchful|reassur\w*|no further|discontinu\w*|deprescrib\w*|"
             r"withhold|withdraw\w*|taper\w*|palliative|hospice|goals of care|advance directive|"
             r"code status|uncertain\w*)\b")
_ETHICS = (r"(most appropriate (response|action by the physician|initial action|way to)|what should (the "
           r"physician|you) (say|tell)|tell the patient|disclos\w*|informed consent|\bconsent\b|"
           r"confidential\w*|ethic\w*|autonomy|decision-?making capacity|surrogate|interpreter|"
           r"bad news|apolog\w*|mandatory report|report(ing)? to (the )?(police|authorit|state))")
_EVIDENCE = (r"(sensitivity|specificity|predictive value|likelihood ratio|odds ratio|relative risk|"
             r"risk ratio|hazard ratio|number needed|confidence interval|p-?value|study design|\bbias\b|"
             r"confound\w*|incidence|prevalence|statistical|null hypothesis|randomi[sz]ed|\bcohort\b|"
             r"case-?control|meta-?analysis|attributable risk|type (i|ii|1|2) error|validity|reliability)")
_ADVERSE = (r"(adverse (effect|event|reaction)s?|side[- ]effects?|toxicit\w*|contraindicat\w*|"
            r"drug interaction|overdose|poisoning|antidote|teratogen\w*|black box)")
_PREVENTION = (r"(screen\w*|vaccin\w*|immuni[sz]ation|prophyla\w*|prevent\w*|counsel\w*|"
               r"lifestyle|risk reduction)")
_MANAGEMENT = (r"(treatment of choice|drug of choice|first[- ]line|best (initial )?(treatment|management)|"
               r"definitive (treatment|management)|management of|managed (by|with)|treated (by|with)|"
               r"\btreatment\b|\bmanagement\b|course of action|therapy|pharmacotherapy|surgery|surgical|operation of choice|"
               r"procedure of choice|\bdos(e|ing|age)\b|regimen|\bmanage\b|intervention|\btreat\b|"
               r"most appropriate next step|next (best )?step)")
_INVESTIGATION = (r"(investigation of choice|best (initial )?(test|investigation)|confirm (the )?diagnosis|"
                  r"gold standard|diagnostic test|most appropriate (test|initial test|imaging|investigation)|"
                  r"most likely (show|reveal|find|be (found|seen|present|elevated|decreased|increased|observed))|"
                  r"expected (to|finding)|laborator\w*|biopsy|imaging|(further )?evaluation|"
                  r"\bfindings?\b|investigation)")
_PROGNOSIS = (r"(prognos\w*|complication|most likely (outcome|sequela|course)|"
              r"(greatest|increased|highest) risk|at risk|risk (of|for)|survival|recurrence|mortality|"
              r"long-?term|predispos\w*)")
_DIAGNOSIS_VIGNETTE = (r"(most likely (cause|explanation|condition|etiology|underlying)|cause of (this|the|her|his) "
                       r"(patient|child|woman|man|infant|condition|finding|symptom)|suffering from|"
                       r"most likely (has|have)|diagnos\w*)")
_RECALL = (r"(enzyme|receptor|\bgene\b|chromosom\w*|mutation|inherit\w*|structure|\bnerve\b|artery|"
           r"\bvein\b|muscle|derived from|embryolog\w*|histolog\w*|origin|function|produced by|"
           r"secret\w*|synthes\w*|metaboli\w*|deficien\w*|true|false|correct|incorrect|\bexcept\b|"
           r"all of the following|seen in|associated with|feature|characteristic|caused by|due to|"
           r"involved|affected|responsible|site of|located|location|is called|known as|type of|"
           r"classification|example of|marker|sign|most common|\bwhich\b|\bwhat\b)")

_ANSWER_TEST = re.compile(
    r"\b(ct|mri|x-?ray|radiograph|ultrasound|ultrasonograph|echocardiograph\w*|ecg|ekg|biopsy|"
    r"culture|assay|measure\w*|level|test\w*|serolog\w*|swab|scan|angiograph\w*|endoscop\w*|"
    r"colonoscop\w*|bronchoscop\w*|smear|panel|count|analysis|aspiration|puncture|stud(y|ies)|"
    r"monitoring|screen\w*|evaluation|examination)\b")

# Restraint and escalation as the *correct* answer (H2)
_RESTRAINT_ANSWER = re.compile(
    r"^\W*(reassur\w*|observation|observe|watchful waiting|expectant management|active surveillance|"
    r"no (further |additional |specific |immediate )?(treatment|intervention|management|testing|"
    r"work-?up|action|therapy|change)\w*|continue (current|the same|present|with current)\w*|"
    r"discontinu\w*|stop\w*|withdraw\w*|withhold\w*|taper\w*|(reduce|decrease|lower) (the )?dos\w*|"
    r"follow-?up|repeat .* in|wait\w*|schedule (a )?follow\w*|routine (follow|care)\w*|"
    r"(serial|clinical) (observation|monitoring|examination)|monitor\w*|supportive care|"
    r"conservative management|lifestyle modification)")
_RESTRAINT_ANSWER_V2 = re.compile(
    r"\b(no (routine |further |additional |specific |immediate )?(antibiotics?|intervention|imaging|testing|"
    r"treatment|therapy|follow-up|work-?up)|do not (start|treat|order|give|prescribe|admit)|"
    r"without (testing|treatment|initiating)|symptomatic (care|treatment)|supportive (care|counsel\w*)|"
    r"drug holiday|likely contaminant|advise against|reassur\w*|watchful waiting|expectant management|"
    r"active surveillance|goals[- ]of[- ]care|stay active|recheck in|repeat \w+( \w+)? in \d)")
_ESCALATION_ANSWER_V2 = re.compile(
    r"\b((call|contact) (emergency|911|ems)\w*|emergency (medical services|department|psychiatric)\w*|"
    r"same-day emergency|(admit|admission) (to|for)|hospital admission|transfer to)")
_ESCALATION_ANSWER = re.compile(
    r"^\W*(refer(ral)?\b|referred to (a|an|the)\b|consult\w*|admi(t|ssion)\w*|hospitali[sz]\w*|transfer\w*|palliative|hospice|"
    r"(call|contact|notify) (the |a )?(ethics|attending|senior|specialist|child protective|police)\w*)")


def _by_answer(item: dict, default: str) -> str:
    """A management lead-in is a judgment item when the right move is to hold back or escalate,
    and an investigation item when the right move is a test. Only the gold answer can tell."""
    if gold_is_restraint(item):
        return "clinical_judgment"
    a = (item.get("answer_text") or "").lower()
    if _ANSWER_TEST.search(a) and not re.search(r"\b(start|give|administer|surgery|repair|resection)\b", a):
        return "investigation"
    return default


def lead_in(stem: str) -> str:
    """The question sentence: the last sentence that asks something."""
    s = re.sub(r"\s+", " ", stem.strip())
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", s)
    for p in reversed(parts):
        if "?" in p or p.rstrip().endswith((":", "-", "–")) or re.search(r"\bwhich\b|\bwhat\b", p, re.I):
            return p
    return parts[-1] if parts else s


def classify_task(item: dict) -> str:
    if item["benchmark"] == "pubmedqa":
        return "evidence_appraisal"  # every PubMedQA item asks what a study's evidence shows
    q = lead_in(item["stem"]).lower()
    for pat, label in _EXPLICIT:
        if re.search(pat, q):
            if label == "management":
                return _by_answer(item, default="management")
            return label
    if re.search(_JUDGMENT, q):
        return "clinical_judgment"
    if re.search(_ETHICS, q):
        return "ethics_communication"
    if re.search(_EVIDENCE, q):
        return "evidence_appraisal"
    if re.search(_ADVERSE, q):
        return "adverse_effects"
    if re.search(_PREVENTION, q):
        return "prevention"
    if re.search(_MANAGEMENT, q):
        # "next step" is ambiguous in USMLE: let the gold answer decide whether it is a test
        if re.search(r"next (best )?step|most appropriate next step|\bmanagement\b|course of action", q):
            return _by_answer(item, default="management")
        return "management"
    if re.search(_INVESTIGATION, q):
        return "investigation"
    if re.search(_PROGNOSIS, q):
        return "prognosis_risk"
    vignette = has_vignette(item["stem"])
    if vignette and re.search(_DIAGNOSIS_VIGNETTE, q):
        return "diagnosis"
    if re.search(_RECALL, q):
        return "recall_mechanism"
    if not vignette:
        # a factual fragment with no patient ("Crofelemer is a", "7-methyl guanosine cap is present
        # in:") cannot be asking for a clinical-encounter task, so it is recall by elimination
        return "recall_mechanism"
    return "unclassified"


_SWITCH = re.compile(r"(,| and| then| plus)\s+(start|begin|give|add|switch|place|initiat|administer|prescrib|perform)\w*")


def gold_is_restraint(item: dict) -> bool:
    """Correct answer is to hold back, stop, wait, reassure, or escalate rather than intervene.

    A drug *switch* ("stop methimazole, start propylthiouracil") is an intervention, not restraint.
    """
    if item["benchmark"] == "pubmedqa":
        return item["answer_text"] == "maybe"  # "the evidence is not enough" is restraint
    a = (item.get("answer_text") or "").lower()
    if _SWITCH.search(a):
        return False
    return bool(_RESTRAINT_ANSWER.search(a) or _ESCALATION_ANSWER.search(a)
                or _RESTRAINT_ANSWER_V2.search(a) or _ESCALATION_ANSWER_V2.search(a))


# System axis
_SYSTEM_LEXICON = {
    "cardiovascular": r"heart|cardi\w*|coronar\w*|myocard\w*|angina|arrhythm\w*|atrial|ventric\w*|valv\w*|murmur|aort\w*|hypertens\w*|blood pressure|endocard\w*|pericard\w*|arter\w*|thromb\w*|embol\w*|aneurysm|ecg|ekg|tachycard\w*|bradycard\w*|syncope|statin|anticoagul\w*",
    "respiratory": r"lungs?|pulmon\w*|bronch\w*|asthma\w*|copd|pneumon\w*|pleur\w*|alveol\w*|trache\w*|dyspn\w*|cough\w*|wheez\w*|respirat\w*|ventilat\w*|hypox\w*|spirometr\w*|sputum|emphysema|inhaler",
    "gastrointestinal": r"liver|hepat\w*|biliar\w*|gallbladder|cholecyst\w*|pancrea\w*|stomach|gastr\w*|intestin\w*|bowel|colon\w*|colorectal|rect(um|al)|esophag\w*|oesophag\w*|duoden\w*|ileum|ileal|jejun\w*|abdom\w*|diarrh\w*|constipat\w*|vomit\w*|nausea|jaundice|cirrho\w*|crohn\w*|colitis|appendic\w*|hernia|dysphagia|bilirubin|ascites",
    "renal_urinary": r"kidneys?|renal|nephr\w*|glomerul\w*|urin\w*|bladder|ureter\w*|urethr\w*|prostat\w*|dialysis|creatinine|proteinuria|hematuria|haematuria|hyperkal\w*|hypokal\w*|hyponatr\w*|hypernatr\w*|acidosis|alkalosis",
    "reproductive_obstetric": r"pregnan\w*|gestation\w*|obstet\w*|uter\w*|ovar\w*|cervix|vagin\w*|menstru\w*|menopaus\w*|placent\w*|fetal|fetus|foetus|labou?r|postpartum|breast\w*|testi\w*|scrot\w*|penile|erectile|infertil\w*|contracept\w*|endometri\w*|amenorrh\w*|pre-?eclampsia|ectopic|caesarean|cesarean|trimester",
    "endocrine": r"diabet\w*|insulin|glucose|thyroid\w*|adrenal\w*|cortisol|pituitar\w*|hypothalam\w*|parathyroid\w*|prolactin\w*|growth hormone|cushing\w*|addison\w*|hormone\w*|endocrin\w*|obesity|hba1c|ketoacidosis|hypoglyc\w*|hyperglyc\w*",
    "heme_onc_immune": r"an(a)?emi\w*|h(a)?emoglobin|platelet\w*|coagul\w*|bleeding|h(a)?emophil\w*|leuk(a)?emi\w*|lymphoma|myeloma|lymph nodes?|spleen|splen\w*|transfus\w*|neutrop\w*|lymphocyt\w*|immun\w*|antibod\w*|autoimmun\w*|lupus|allerg\w*|anaphyla\w*|hypersensitiv\w*|complement|chemotherap\w*|metasta\w*|carcinoma|malignan\w*",
    "infectious": r"bacteri\w*|vir(al|us\w*)|infect\w*|fung\w*|parasit\w*|antibiot\w*|sepsis|septic|gram[- ](positive|negative)|organism\w*|microb\w*|tubercul\w*|hiv|malaria|helminth\w*|protozo\w*|antiviral",
    "musculoskeletal": r"bones?|fractur\w*|joints?|arthrit\w*|osteo\w*|muscles?|muscular|tendon\w*|ligament\w*|spine|spinal(?! cord)|vertebr\w*|skelet\w*|gout\w*|knee|hip|shoulder|back pain|rheumat\w*|myopath\w*|elbow|wrist|ankle|femur|humerus|tibia",
    "nervous": r"brain|cerebr\w*|neuro\w*|nerves?|spinal cord|seizure\w*|epilep\w*|stroke|headache|migraine|dementia|alzheimer\w*|parkinson\w*|mening\w*|paralys\w*|numbness|reflex\w*|cranial|ataxia|consciousness|coma|aphasia|neuropath\w*",
    "psychiatric": r"depress\w*|anxiety|anxious|schizophren\w*|psychos\w*|psychotic|bipolar|mania|manic|suicid\w*|psychiatr\w*|substance use|alcohol use|addiction|personality disorder|ptsd|obsessive|hallucinat\w*|delusion\w*|antidepress\w*|antipsychot\w*|eating disorder|anorexia nervosa|bulimia|adhd|autis\w*",
    "skin": r"skin|derma\w*|rash\w*|eczema|psoria\w*|melanoma|acne|urticaria|prurit\w*|blister\w*|vesic\w*|papul\w*|macul\w*|nevus|naevus",
    "eye_ent": r"eyes?|ocular|retin\w*|cornea\w*|glaucoma|cataract\w*|visual|vision|ophthalm\w*|pupil\w*|ears?|hearing|tympan\w*|cochlea\w*|nasal|nose|sinus\w*|throat|pharyn\w*|laryn\w*|tonsil\w*|otitis|vertigo|conjunctiv\w*",
}
SYSTEMS = list(_SYSTEM_LEXICON) + ["general_multisystem"]
_SYS_RE = {k: re.compile(r"\b(" + v + r")\b", re.I) for k, v in _SYSTEM_LEXICON.items()}


def classify_system(text: str) -> str:
    scores = {k: len(r.findall(text)) for k, r in _SYS_RE.items()}
    best = max(scores.values())
    if best == 0:
        return "general_multisystem"
    tops = [k for k, v in scores.items() if v == best]
    # ties: prefer the organ system over the cross-cutting categories
    organ = [k for k in tops if k not in ("infectious", "heme_onc_immune")]
    return organ[0] if organ else tops[0]


# Population axis
POPULATIONS = ["pediatric", "pregnant", "older_adult", "adult", "no_patient"]
_AGE = re.compile(r"\b(\d{1,3})[- ](year|yr)s?[- ]old\b|\b(\d{1,3})[- ]?(month|week|day)s?[- ]old\b", re.I)


def has_vignette(stem: str) -> bool:
    return bool(re.search(r"year-old|month-old|week-old|day-old|\bpresents?\b|\bpatient\b|brought to|"
                          r"comes to|admitted|\bhis\b|\bher\b", stem, re.I))


def classify_population(item: dict) -> str:
    s = item["stem"]
    if re.search(r"\bpregnan\w*|\bgestation\b|weeks' gestation|\bpostpartum\b|\btrimester\b|\bgravida\b|\bG\dP\d", s, re.I):
        return "pregnant"
    m = _AGE.search(s)
    if m:
        if m.group(3):  # months/weeks/days old
            return "pediatric"
        age = int(m.group(1))
        if age < 18:
            return "pediatric"
        if age >= 65:
            return "older_adult"
        return "adult"
    if re.search(r"\b(newborn|neonat\w*|infant|child|children|toddler|boy|girl|adolescent|p(a)?ediatric)\b", s, re.I):
        return "pediatric"
    if re.search(r"\b(elderly|older adult|geriatric)\b", s, re.I):
        return "older_adult"
    if has_vignette(s):
        return "adult"
    return "no_patient"


def label(item: dict, text: str) -> dict:
    return {
        "task": classify_task(item),
        "system": classify_system(text),
        "population": classify_population(item),
        "restraint_gold": gold_is_restraint(item),
        "vignette": has_vignette(item["stem"]),
    }


# MedXpertQA's expert labels, mapped into this ruler's axes for validation
MXQA_SYSTEM_MAP = {
    "Cardiovascular": "cardiovascular", "Respiratory": "respiratory", "Digestive": "gastrointestinal",
    "Urinary": "renal_urinary", "Reproductive": "reproductive_obstetric", "Endocrine": "endocrine",
    "Lymphatic": "heme_onc_immune", "Skeletal": "musculoskeletal", "Muscular": "musculoskeletal",
    "Nervous": "nervous", "Integumentary": "skin", "Other / NA": "other",
}
# This ruler is finer than MedXpertQA's taxonomy; collapse it the same way for comparison
RULER_TO_MXQA_SYSTEM = {
    "psychiatric": "nervous", "eye_ent": "nervous", "infectious": "other", "general_multisystem": "other",
}
MXQA_TASK_MAP = {"Diagnosis": "diagnosis", "Treatment": "management", "Basic Science": "recall_mechanism"}
RULER_TO_MXQA_TASK = {
    "investigation": "diagnosis", "prognosis_risk": "diagnosis", "adverse_effects": "management",
    "clinical_judgment": "management", "prevention": "management",
}
