# Redrob Candidate Ranker — JD-Aware Edition

> An AI candidate ranking pipeline built for **INDIA RUNS — Track 1: The Data & AI Challenge**.
> Goes beyond keyword filters by cross-checking every claimed skill against real evidence in a candidate's experience.

---

## The Problem

Traditional resume screening ranks candidates by keyword overlap: if "Python" appears on the resume, the candidate gets credit for "Python" — regardless of whether it shows up once in a skills list or is backed by three years of shipped production code. This rewards keyword-stuffing over substance and buries the candidates who quietly did the work but didn't optimize their resume for an ATS.

This pipeline is built around a different premise: **a skill only counts if it's demonstrated, not just declared.**

## How It Works

```
Job Description (.txt)              Resumes (.txt)
        │                                  │
        ▼                                  ▼
┌───────────────────┐          ┌───────────────────────┐
│  JD Deconstruction │          │   Resume Extraction    │
│  ─────────────────│          │   ───────────────────  │
│  • hard_requirements│         │  • skills (declared)   │
│  • preferred_reqs   │         │  • evidence_bullets    │
│  • key_skills        │         │    (from real          │
└─────────┬──────────┘          │     experience)        │
          │                     └───────────┬────────────┘
          │                                 │
          └───────────────┬─────────────────┘
                           ▼
              ┌────────────────────────────┐
              │   Evidence-Checked Scoring   │
              │   ─────────────────────────  │
              │   Facet A: Experience (30)   │
              │   Facet B: Skill match (40)  │
              │     evidenced   → full credit│
              │     listed-only → 25% credit │
              │   Facet C: Hard reqs   (20)  │
              │   Facet D: Education   (10)  │
              └─────────────┬───────────────┘
                             ▼
              ┌────────────────────────────┐
              │  Justification Generation   │
              │  2-3 auditable bullets per  │
              │  candidate, citing real     │
              │  evidence — not generic     │
              │  praise                     │
              └─────────────┬───────────────┘
                             ▼
                  ranked_candidates.json
```

## Core Innovation: The Anti-Keyword-Stuffing Gate

Every candidate skill goes through one question: **does it appear anywhere in this person's actual experience bullets, or only in their skills line?**

| Scenario | Example | Scoring |
|---|---|---|
| **Evidenced** | Lists "Pydantic" *and* a bullet says "used Pydantic for schema validation" | Full credit (8 pts/skill) |
| **Listed only** | Lists "Pydantic" but no experience bullet ever mentions it | Partial credit (2 pts/skill) |
| **Not listed** | Skill never appears anywhere | 0 pts |

This directly targets the failure mode the challenge brief calls out: candidates whose true potential is lost in the noise, and candidates who look good on paper but can't back it up.

## Features

- **Dynamic JD Deconstruction** — parses any raw job description into structured hard requirements, preferred requirements, and key skills. No hardcoded target keyword list.
- **Evidence-Checked Skill Matching** — the anti-keyword-stuffing gate described above.
- **Auditable Scoring Breakdown** — every candidate's `composite_score` is decomposed into `experience`, `skill_match`, `hard_requirements`, and `education` sub-scores, plus explicit lists of which hard requirements were met vs. missing.
- **Justification Bullets** — 2-3 short, evidence-cited bullets per candidate explaining *why* they ranked where they did, so the output is explainable to a human recruiter, not a black-box number.
- **Secure by default** — API key loaded from `.env`, never hardcoded; `.gitignore` included.

## Tech Stack

| Layer | Choice |
|---|---|
| LLM Engine | `llama-3.3-70b-versatile` via Groq API (OpenAI-compatible client) |
| Data Validation | Pydantic v2 |
| Config / Secrets | `python-dotenv` |
| Output | Structured JSON (ranked candidates + JD breakdown) |

## Project Structure

```
.
├── main.py                      # Pipeline entrypoint
├── requirements.txt
├── .env.example                 # Template — copy to .env and add your key
├── .gitignore
└── data/
    ├── job_description.txt      # Input: the role being hired for
    └── resumes/
        ├── candidate1.txt
        └── candidate2.txt
```

## Quick Start

**1. Install dependencies**
```bash
pip install -r requirements.txt --break-system-packages
```

**2. Configure your API key**
```bash
cp .env.example .env
# then edit .env and set:
# GROQ_API_KEY=your_actual_key_here
```

**3. Add a job description**
```bash
mkdir -p ./data
cat << 'EOF' > ./data/job_description.txt
Role: Senior AI Data Engineer
Requirements:
- Must have at least 3 years of hands-on experience with Python.
- Must have built production-grade AI or LLM applications.
- Preferred experience with data pipelines and pydantic orchestration frameworks.
- Key skills: Python, AI, LLM, Pipeline orchestration, Pydantic, Git
EOF
```

**4. Add resumes** (one `.txt` file per candidate) to `./data/resumes/`

**5. Run the pipeline**
```bash
python3 main.py --jd ./data/job_description.txt --resumes ./data/resumes/
```

**6. Check the output**
```bash
cat ranked_candidates.json
```

## Sample Output

```json
{
  "job_requirements": {
    "role_title": "Senior AI Data Engineer",
    "hard_requirements": [
      "At least 3 years of hands-on experience with Python",
      "Built production-grade AI or LLM applications"
    ],
    "key_skills": ["Python", "AI", "LLM", "Pipeline orchestration", "Pydantic", "Git"]
  },
  "candidates": [
    {
      "name": "Priya Sharma",
      "composite_score": 94.0,
      "hard_requirements_met": [
        "At least 3 years of hands-on experience with Python",
        "Built production-grade AI or LLM applications"
      ],
      "hard_requirements_missing": [],
      "justification": [
        "Deployed a production LLM pipeline using Python and Pydantic for schema validation.",
        "Owned end-to-end pipeline orchestration across three internal ML products."
      ]
    },
    {
      "name": "Rohan Mehta",
      "composite_score": 38.5,
      "hard_requirements_met": [],
      "hard_requirements_missing": [
        "At least 3 years of hands-on experience with Python",
        "Built production-grade AI or LLM applications"
      ],
      "justification": [
        "Lists Python, AI, LLM, and Pydantic as skills, but no experience bullet mentions building or using them.",
        "Background is project coordination, not hands-on AI engineering."
      ]
    }
  ]
}
```

Same declared skill list, very different scores — because one candidate's claims are backed by evidence and the other's aren't. That gap *is* the product.

## Design Decisions & Trade-offs

- **Why Groq + Llama 3.3 70B, not a larger frontier model?** Fast inference at low cost, sufficient for structured extraction tasks at this scope. Swappable via the `MODEL` constant in `main.py`.
- **Why JSON mode + Pydantic instead of free-form generation?** Guarantees a parseable, schema-valid structure every time, so scoring logic can trust its inputs.
- **Why partial (not zero) credit for listed-only skills?** A skill with no evidence isn't proof of dishonesty — some real skills genuinely don't come up in bullet-point achievements. Zeroing them out entirely would be too punitive; discounting them is a fairer signal.
- **What this doesn't do (yet):** no vector/hybrid retrieval across large candidate pools, no cross-encoder reranking, no bias auditing. These are natural next steps for scaling beyond a shortlist-sized batch — noted as future work rather than over-engineered into the MVP.

## Roadmap / Future Work

- [ ] Hybrid retrieval (BM25 + embeddings) for scaling beyond a few dozen resumes
- [ ] Pairwise LLM tournament reranking for close-call top candidates
- [ ] Structured PDF/DOCX resume ingestion (currently `.txt` only)
- [ ] Bias probes across scoring facets

## Security

- API keys are loaded exclusively from environment variables via `.env` (see `.env.example`).
- `.env` is git-ignored by default — never commit real credentials.
- If a key is ever accidentally exposed, rotate it immediately in the Groq console.

---

Built for **INDIA RUNS — Redrob AI × Hack2skill**, Track 1: The Data & AI Challenge.