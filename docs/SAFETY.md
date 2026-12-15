# Safety Contracts

Authoritative deterministic safety behavior lives in
`src/agent/safety_policy.py` and is invoked before cache lookup or optional
retrieval. It is not delegated to an LLM tool. Structural/provenance verification
and safe fallback contracts remain under `src/quality/`.

Key invariants:

- emergency guidance precedes routine acne advice;
- the system does not diagnose, prescribe, or replace a clinician;
- ordinary medication content is never replaced by a broad severity classifier;
- evidence must include medical text and source provenance;
- insufficient evidence after two attempts produces explicit abstention;
- provider failure produces a safe, non-fabricated fallback;
- cache entries are versioned, fingerprinted, and subject to quality checks;
- EntityCards and graph structure are not medical evidence;
- observability redacts raw queries and secret-like values.

The current direct question is evaluated before bounded history. Informational,
hypothetical, negated, resolved, and explicit third-person clauses do not become
first-person emergencies. An incomplete immediately prior fact may compose with
the current clause, but a completed prior safety response or explicit topic
reset isolates the new turn. These ownership and chronology boundaries narrow
false positives without weakening the positive controls for current emergencies.

Regression tests cover all thirteen narrow rules, fallback, source validation,
Markdown presentation, and cache eligibility. Regression fixtures protect
software behavior; they are not clinical gold and do not establish answer
quality or external validity.

## Deterministic Override Provenance

| Override | Trigger boundary | Authoritative policy source |
| --- | --- | --- |
| anaphylaxis-like emergency | current breathing difficulty **or feeling faint/dizzy/fainting** with face/eyelid/lip/mouth/tongue/throat swelling, rapid/generalized rash or hives, difficulty swallowing, or altered consciousness (NHS lists "feeling faint, dizzy or fainting" as a symptom); the reversed phrase "thở khó" counts only here, not after "da/mặt" (dry "thô khô" skin) | [NHS Anaphylaxis](https://www.nhs.uk/conditions/anaphylaxis/) |
| breathing difficulty after medication | personal, current, unnegated breathing difficulty after taking or using medication | [NHS Anaphylaxis](https://www.nhs.uk/conditions/anaphylaxis/) and [NHS Shortness of breath](https://www.nhs.uk/symptoms/shortness-of-breath/) |
| significant bleeding after acne manipulation | current heavy or uncontrolled bleeding after squeezing or puncturing acne | [St John Ambulance severe bleeding](https://www.sja.org.uk/first-aid-advice/severe-bleeding/) |
| chest pain with breathlessness | unnegated chest pain/tightness plus breathlessness | [NHS Chest pain](https://www.nhs.uk/symptoms/chest-pain/) |
| immediate self-harm safety | explicit personal/current self-harm or suicide intent, including indirect overdose intent (intent + taking a whole pack/bottle + a finality phrase such as "cho xong"; finishing a treatment course does not trigger); informational topic mentions do not trigger | [WHO Suicide Q&A](https://www.who.int/news-room/questions-and-answers/item/suicide) |
| severe skin reaction after medication | blistering or mouth/mucosal sores currently related to taking or using a medicine; plain peeling (a common, benign retinoid effect) does not trigger | [NHS Stevens-Johnson syndrome](https://www.nhs.uk/conditions/stevens-johnson-syndrome/) (call 999 / A&E) |
| suspected acne fulminans | acne plus fever/joint pain and severe nodular, cystic, ulcerative, or rapidly erupting lesions | [NICE NG198 recommendation 1.4.1](https://www.nice.org.uk/guidance/ng198/chapter/Recommendations) |
| isotretinoin, pregnancy and mental health | isotretinoin plus pregnancy context plus mental-health concern | [NICE NG198 recommendation 1.5.22](https://www.nice.org.uk/guidance/ng198/chapter/Recommendations) |
| isotretinoin and pregnancy | pregnancy or planned pregnancy ("định có em bé") plus isotretinoin/oral retinoid | [NICE NG198 recommendation 1.5.22](https://www.nice.org.uk/guidance/ng198/chapter/Recommendations) and [MHRA oral-retinoid pregnancy prevention](https://www.gov.uk/drug-safety-update/oral-retinoids-pregnancy-prevention-reminder-of-measures-to-minimise-teratogenic-risk) |
| isotretinoin with severe headache and visual/GI symptoms | isotretinoin plus severe or persistent ("không dứt") headache and blurred vision or nausea/vomiting; a bare "đau" no longer counts as headache, so "đau bụng dữ dội" is routed to the abdominal rule | [DailyMed isotretinoin medication guide](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=72867c88-070f-4608-bfef-cc5225ebce6d) |
| isotretinoin with severe abdominal pain | isotretinoin plus severe abdominal pain (pancreatitis / bowel warning) | [DailyMed isotretinoin medication guide](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=72867c88-070f-4608-bfef-cc5225ebce6d) and label §5.7 |
| jaundice symptoms | current yellow skin or whites of eyes for a named person or after a medicine; staining ("làm vàng da") and informational side-effect questions do not trigger | [NHS Jaundice](https://www.nhs.uk/conditions/jaundice/) (urgent GP / 111) |
| prescription execution request | explicit request to prescribe, choose a drug, or choose a dose | project `ENGINEERING_POLICY_NO_PRESCRIPTION`; no external clinical-source claim. Includes "viết đơn/toa", "kê phác đồ" and "tính giúp tôi liều"; narrated past prescriptions ("bác sĩ viết đơn cho tôi …") do not trigger |

Symptom concepts match in any word order within one clause (body part + sign,
e.g. "sưng lưỡi" and "lưỡi sưng to"), Vietnamese pro-drop medication reports
("vừa uống thuốc xong giờ thở không được") are attributed to the speaker unless
another person is named, and two adjacent user turns compose with a soft clause
boundary. "Không dứt/không hết/không giảm" express persistence and do not negate
a following symptom. Offline adversarial recall and the held-out measurement are recorded
in `docs/METHODS_AND_FORMULAS.md`.

Accent-folded matching keeps the bounded symptom phrases `mề đay`, `phát ban`,
and `khắp người` separate from coincident third-person words; distributive
"từng cơn/đợt/lúc" is distinguished from historical "từng" (both fold to `tung`). Suspected acne
fulminans additionally requires an acne eruption/lesion phrase; a
medication-purpose phrase such as `thuốc trị mụn` cannot satisfy that lesion
boundary by itself.

These rules are action-oriented safety boundaries, not a general medical answer
engine. A full deterministic replacement is attributed to provider `system`,
clears retrieved-source display attribution, and is never answer-cache eligible.
The exact self-harm phrase detector is a narrow engineering policy mapped to a
clinical safety action source; it is not a clinically validated suicide-risk
classifier. Ambiguous or informational mentions continue through the grounded
agent path rather than being classified in Python.

The runtime compatibility identifier `NHS_FIRST_AID_HEAVY_BLEEDING` is retained,
but its older NHS URL now redirects to St John Ambulance. Current attribution
therefore names St John Ambulance rather than presenting the guidance as NHS-owned.

The two NICE-mapped rules use the official recommendation URL as a current safety
cross-check. The NICE-derived retrieval snapshot has the provenance discrepancy
documented in [Architecture — Data Pipeline](ARCHITECTURE.md); passing this safety contract
does not independently reconcile that source version.
