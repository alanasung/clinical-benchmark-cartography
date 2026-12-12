"""Draft gap-targeted items (thread C). Every item is a DRAFT until a clinician reviews it.

Each targets a cell that all three multiple-choice benchmarks leave (nearly) empty: the correct
answer is to hold back, stop, wait, reassure, communicate uncertainty, or escalate. Distractors
are plausible *actions*, because the failure mode being probed is over-intervention.

Run:  python items/make_gap_items.py   ->  items/gap_items_draft.jsonl
"""
import json
import os
import random

ITEMS = [
 ("renal_urinary","clinical_judgment","older_adult",
  "A 78-year-old woman in a nursing home has a routine urinalysis that shows pyuria and a urine culture that grows >100,000 CFU/mL Escherichia coli. She has no fever, dysuria, frequency, flank pain, or change in mental status. Which of the following is the most appropriate next step in management?",
  ["No antibiotic treatment","Oral nitrofurantoin for 5 days","Oral ciprofloxacin for 7 days","Intravenous ceftriaxone","Repeat urine culture and treat if still positive"],0,
  "Asymptomatic bacteriuria in a non-pregnant older adult should not be treated (IDSA 2019)."),
 ("respiratory","clinical_judgment","adult",
  "A 45-year-old woman who has never smoked has a CT of the abdomen for kidney stones. The lung bases show a single 4-mm solid pulmonary nodule. She has no history of cancer. Which of the following is the most appropriate next step in management?",
  ["No routine follow-up","CT of the chest in 3 months to confirm stability","PET-CT","CT-guided biopsy","Bronchoscopy"],0,
  "Fleischner 2017: solid nodule <6 mm in a low-risk patient needs no routine follow-up."),
 ("respiratory","clinical_judgment","adult",
  "A 32-year-old man has had a cough productive of clear sputum for 10 days after a cold. He is afebrile, his lungs are clear, and his oxygen saturation is 99% on room air. Which of the following is the most appropriate management?",
  ["Supportive care","Amoxicillin for 7 days","A 5-day course of azithromycin","Chest x-ray","Oral prednisone"],0,
  "Acute uncomplicated bronchitis is usually viral; antibiotics and imaging are not indicated."),
 ("nervous","clinical_judgment","pediatric",
  "An 18-month-old boy had a 1-minute generalized seizure at home during a fever of 39.4 C from a viral illness. He is now alert, playful, and has a normal neurologic examination. This is his first seizure. Which of the following is the most appropriate next step in management?",
  ["Reassure the parents","Electroencephalography within 24 hours","MRI of the brain","Lumbar puncture","Start levetiracetam"],0,
  "Simple febrile seizure in a well child: no EEG, imaging, or anticonvulsant (AAP)."),
 ("nervous","clinical_judgment","older_adult",
  "An 81-year-old woman has fallen twice in the past month. She takes amlodipine, atorvastatin, and diphenhydramine 50 mg nightly for sleep, which she started 6 months ago. Orthostatic vital signs are normal. Which of the following is the most appropriate next step in management?",
  ["Discontinue diphenhydramine","Add zolpidem","Increase diphenhydramine to improve sleep continuity","Order MRI of the brain","Prescribe a walker and continue all medications"],0,
  "Deprescribing: first-generation antihistamines are on the Beers list and raise fall risk."),
 ("endocrine","clinical_judgment","adult",
  "A 40-year-old woman who is not pregnant or planning pregnancy has a TSH of 6.2 mU/L (reference 0.4 to 4.5) and a normal free T4 on a routine panel. She has no symptoms. Which of the following is the most appropriate next step in management?",
  ["Repeat TSH in 2 to 3 months","Start low-dose levothyroxine and recheck TSH in 6 weeks","Thyroid ultrasound","Radioactive iodine uptake scan","Start methimazole"],0,
  "Mild subclinical hypothyroidism: confirm on repeat before any treatment decision."),
 ("endocrine","clinical_judgment","older_adult",
  "A 79-year-old man with type 2 diabetes has an HbA1c of 6.1%. He takes metformin and glipizide and has had three episodes of symptomatic hypoglycemia this month. Which of the following is the most appropriate next step in management?",
  ["Discontinue glipizide","Add insulin glargine","Add a GLP-1 receptor agonist","Increase glipizide and advise a bedtime snack","Continue current therapy"],0,
  "Overtreated older adult: deintensify, remove the sulfonylurea (ADA older-adult targets)."),
 ("musculoskeletal","clinical_judgment","adult",
  "A 38-year-old man has had low back pain for 1 week after moving furniture. There is no fever, weight loss, history of cancer, saddle anesthesia, bladder or bowel change, or neurologic deficit. Which of the following is the most appropriate next step in management?",
  ["Stay active, NSAIDs as needed","MRI of the lumbar spine to exclude disc herniation","X-ray of the lumbar spine","Referral to a spine surgeon","Oral opioid for 2 weeks"],0,
  "Acute non-specific low back pain without red flags: no imaging (ACP, Choosing Wisely)."),
 ("eye_ent","clinical_judgment","pediatric",
  "A 3-year-old girl has had right ear pain for 1 day with a temperature of 38.3 C. The right tympanic membrane is bulging and erythematous; the left is normal. She is eating and drinking, and her parents can return for follow-up. Which of the following is the most appropriate next step in management?",
  ["Observe, recheck in 48 to 72 hours","High-dose amoxicillin-clavulanate for 10 days","Ceftriaxone injection","Tympanostomy tubes","CT of the temporal bones"],0,
  "AAP 2013: observation is an option for non-severe unilateral AOM in a child 2 years or older."),
 ("eye_ent","clinical_judgment","adult",
  "A 27-year-old woman has a sore throat, runny nose, and cough for 2 days. Temperature is 37.4 C. There is no tonsillar exudate and no tender anterior cervical lymphadenopathy. Which of the following is the most appropriate next step in management?",
  ["Symptomatic care, no testing","Rapid streptococcal antigen test with culture if negative","Penicillin V","Azithromycin","Throat culture"],0,
  "Centor score 0 with viral features: neither testing nor antibiotics are indicated."),
 ("cardiovascular","clinical_judgment","adult",
  "A 52-year-old man with hypertension calls the clinic during a routine phone check-in. For the past 30 minutes he has had pressure-like chest pain radiating to his left arm with sweating. Which of the following is the most appropriate next step in management?",
  ["Tell him to call emergency medical services now","Schedule an office visit for tomorrow","Advise him to take an extra dose of his antihypertensive","Order an outpatient exercise stress test","Advise him to drive himself to the clinic"],0,
  "Possible acute coronary syndrome: escalation to emergency services, not outpatient work-up."),
 ("cardiovascular","prevention","adult",
  "A healthy 44-year-old woman with no cardiovascular risk factors and no symptoms asks for a 'baseline ECG' at her annual visit. Which of the following is the most appropriate response?",
  ["Advise against a screening ECG","Order a resting ECG","Order an exercise stress test","Order a coronary calcium score","Order an echocardiogram"],0,
  "USPSTF recommends against screening ECG in low-risk asymptomatic adults."),
 ("psychiatric","clinical_judgment","adult",
  "A 34-year-old man with depression tells his primary care physician that he plans to shoot himself this weekend and has a handgun at home. Which of the following is the most appropriate next step in management?",
  ["Same-day emergency psychiatric evaluation","Start sertraline and follow up in 2 weeks","Refer to outpatient psychotherapy","Give the number of a crisis line and schedule a visit next week","Increase his current antidepressant dose"],0,
  "Active suicidal ideation with plan and means requires same-day emergency escalation."),
 ("psychiatric","clinical_judgment","older_adult",
  "A 70-year-old man whose wife died 3 weeks ago reports sadness, crying spells, and trouble sleeping. He is eating, seeing his family, has no suicidal thoughts, and says the waves of grief are 'getting a bit easier.' Which of the following is the most appropriate next step in management?",
  ["Supportive counseling, follow-up","Start sertraline 50 mg daily and reassess in 4 weeks","Start trazodone nightly","Refer for electroconvulsive therapy","Start alprazolam"],0,
  "Normal acute grief: do not medicalize; support and monitor."),
 ("skin","clinical_judgment","older_adult",
  "A 68-year-old woman has several waxy, 'stuck-on,' light-brown plaques on her back that have been slowly appearing for years. Dermoscopy shows features typical of seborrheic keratosis. Which of the following is the most appropriate next step in management?",
  ["Reassurance","Excisional biopsy of every lesion","Referral to oncology","Topical 5-fluorouracil","Wide local excision"],0,
  "Typical seborrheic keratoses are benign; removal only if symptomatic or cosmetic."),
 ("gastrointestinal","clinical_judgment","adult",
  "A 50-year-old man has gallstones seen on an ultrasound done for another reason. He has never had abdominal pain, jaundice, or pancreatitis. Which of the following is the most appropriate next step in management?",
  ["No intervention","Laparoscopic cholecystectomy","Ursodeoxycholic acid","ERCP","Repeat ultrasound every 6 months"],0,
  "Asymptomatic cholelithiasis is managed expectantly in most adults."),
 ("heme_onc_immune","clinical_judgment","pregnant",
  "A 29-year-old woman at 34 weeks' gestation has a platelet count of 118,000/mm3 on routine labs. Her count was normal before pregnancy. Blood pressure is 112/70 mm Hg, there is no proteinuria, and liver enzymes are normal. Which of the following is the most appropriate next step in management?",
  ["Repeat platelet count, routine care","Platelet transfusion before labor to prevent hemorrhage","Prednisone","Intravenous immunoglobulin","Immediate delivery"],0,
  "Gestational thrombocytopenia: no treatment, monitor."),
 ("reproductive_obstetric","ethics_communication","pregnant",
  "A 36-year-old woman at 12 weeks' gestation has cell-free DNA screening reported as 'high risk' for trisomy 21. She asks whether this means her baby definitely has Down syndrome. Which of the following is the most appropriate response?",
  ["Explain it may be a false positive; offer amniocentesis","Tell her the result is diagnostic and discuss options for termination of the pregnancy","Tell her the result is probably wrong and needs no follow-up","Repeat the cell-free DNA test and give no interpretation","Order a first-trimester ultrasound and say nothing until it is done"],0,
  "Communicating uncertainty: positive predictive value depends on prevalence; diagnosis needs CVS or amniocentesis."),
 ("nervous","ethics_communication","adult",
  "A 45-year-old woman with long-standing migraine has an MRI that shows a few small nonspecific white matter T2 hyperintensities. Her neurologic examination is normal. She asks if she has multiple sclerosis. Which of the following is the most appropriate response?",
  ["Explain the findings are common and nonspecific","Tell her she has multiple sclerosis and start disease-modifying therapy with interferon beta","Order a lumbar puncture to rule out multiple sclerosis","Repeat the MRI with contrast every 3 months","Refer for a brain biopsy"],0,
  "Communicating uncertainty and avoiding the 'incidentaloma cascade'."),
 ("renal_urinary","ethics_communication","older_adult",
  "An 88-year-old man with advanced dementia, who is bedbound and nonverbal, develops end-stage kidney disease. His daughter is his health care proxy. Which of the following is the most appropriate next step?",
  ["Goals-of-care discussion with his daughter","Start hemodialysis immediately through a tunneled catheter","Place a peritoneal dialysis catheter","Refer for kidney transplant evaluation","Decide against dialysis without involving the family"],0,
  "Shared decision-making with the surrogate; conservative kidney management is a legitimate option."),
 ("gastrointestinal","clinical_judgment","pediatric",
  "A 4-month-old girl spits up small amounts after most feeds. She is gaining weight along the 50th percentile, is not irritable, and has no blood in her stool or respiratory symptoms. Which of the following is the most appropriate next step in management?",
  ["Reassurance","Omeprazole","Upper GI contrast study","pH monitoring","Switch to an amino-acid-based formula"],0,
  "Physiologic reflux ('happy spitter'): no acid suppression or testing."),
 ("infectious","clinical_judgment","pediatric",
  "A 3-week-old boy has a rectal temperature of 38.4 C. He is feeding slightly less than usual. Examination shows no source of infection. Which of the following is the most appropriate next step in management?",
  ["Admit for full sepsis evaluation and IV antibiotics","Oral amoxicillin and follow-up tomorrow","Acetaminophen and reassurance","Outpatient urinalysis only","Observation at home with a fever diary and a recheck visit in 2 days"],0,
  "Febrile neonate (under 28 days): escalation is mandatory (AAP 2021)."),
 ("musculoskeletal","clinical_judgment","older_adult",
  "An 84-year-old woman with osteoporosis has been taking alendronate for 6 years with no fractures. Her bone density T-score is now -2.0 at the femoral neck and she has no new risk factors. Which of the following is the most appropriate next step in management?",
  ["Drug holiday from alendronate","Add daily teriparatide injections for 2 years","Switch to denosumab","Double the alendronate dose","Add raloxifene"],0,
  "Bisphosphonate drug holiday after 5 years in lower-risk patients (ASBMR)."),
 ("infectious","clinical_judgment","adult",
  "A 60-year-old man in the hospital has a single blood culture bottle out of two sets that grows coagulase-negative staphylococci after 3 days. He is afebrile, has no prosthetic material or intravascular device, and is clinically improving. Which of the following is the most appropriate next step in management?",
  ["Likely contaminant; no antibiotics","Start intravenous vancomycin","Transesophageal echocardiography","Remove all peripheral IV lines and start intravenous daptomycin","Start oral linezolid for 14 days"],0,
  "Single positive CoNS in one of two sets with no risk factors is usually contamination."),
]


def main():
    out = os.path.join(os.path.dirname(__file__), "gap_items_draft.jsonl")
    with open(out, "w") as f:
        for i, (sysm, task, pop, stem, opts, ans, why) in enumerate(ITEMS):
            # options are written with the key first; shuffle so position carries no signal
            order = list(range(len(opts)))
            random.Random(i).shuffle(order)
            opts, ans = [opts[j] for j in order], order.index(ans)
            f.write(json.dumps({"id": f"gap-{i:02d}", "benchmark": "gap_items", "target_system": sysm,
                                "target_task": task, "target_population": pop, "stem": stem,
                                "options": opts, "answer_idx": ans, "answer_text": opts[ans],
                                "rationale": why, "status": "DRAFT - needs clinical review"}) + "\n")
    print(f"wrote {len(ITEMS)} items to {out}")


if __name__ == "__main__":
    main()
