"""
Redrob Candidate Ranker — JD-Aware Edition
============================================
Builds on the original single-shot extraction pipeline, adding:

  1. JD-aware scoring        — requirements are pulled from an actual job
                                description instead of a hardcoded keyword list.
  2. Evidence-checked skills  — a skill only counts if it shows up in the
                                candidate's actual experience/achievements,
                                not just because it was listed in a "skills"
                                line. This directly guards against the
                                keyword-stuffing trap ("lists AI keywords as
                                skills but title is Marketing Manager").
  3. Justification bullets   — 2-3 short, evidence-cited bullets per
                                candidate explaining WHY they ranked where
                                they did, so the ranking is auditable rather
                                than a black-box number.

Run:
    python main.py
        --jd ./data/job_description.txt
        --resumes ./data/resumes/

Environment:
    Put your Groq key in a .env file (see .env.example) — never hardcode it.
"""

import os
import json
import argparse
from typing import Optional, List
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# =====================================================================
# STAGE 1: DATA SHAPING SCHEMAS
# =====================================================================

class CandidateProfile(BaseModel):
    name: str
    email: str
    skills: List[str] = Field(default_factory=list)
    experience_years: float
    education: str
    # Verbatim bullets/sentences describing what the candidate actually did.
    # This is what we check skill claims AGAINST, so a skill on the resume's
    # "skills" line doesn't count unless it's backed up here.
    evidence_bullets: List[str] = Field(default_factory=list)


class JobRequirements(BaseModel):
    role_title: str
    hard_requirements: List[str] = Field(default_factory=list)   # must-haves
    preferred_requirements: List[str] = Field(default_factory=list)  # nice-to-haves
    key_skills: List[str] = Field(default_factory=list)          # for skill-matching facet


class RankedCandidate(BaseModel):
    name: str
    email: str
    skills: List[str]
    experience_years: float
    education: str
    composite_score: float
    hard_requirements_met: List[str]
    hard_requirements_missing: List[str]
    justification: List[str]
    origin_file: str


# =====================================================================
# STAGE 2: GROQ CLIENT SETUP
# =====================================================================

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY not found. Copy .env.example to .env and add your key. "
        "Never hardcode API keys in source files."
    )

client = OpenAI(api_key=GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")
MODEL="llama-3.1-8b-instant"

def _call_json(system_prompt: str, user_prompt: str) -> dict:
    """Shared helper: one JSON-mode Groq call, parsed to a dict."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.0,
    )
    raw = response.choices[0].message.content.strip()
    return json.loads(raw)


# =====================================================================
# STAGE 3: JD DECONSTRUCTION (JD-AWARE SCORING INPUT)
# =====================================================================

JD_SYSTEM_PROMPT = """You are a senior technical recruiter. Decompose the job
description into requirements.

Rules:
- hard_requirements: things a candidate MUST have (signaled by "must",
  "required", "minimum X years"). Quote or closely paraphrase, keep each short.
- preferred_requirements: "nice to have", "bonus", "a plus".
- key_skills: 5-10 concrete, checkable technical skills central to the role
  (for matching against candidate evidence — not vague traits).
- Do not invent requirements that aren't implied by the text.

Respond ONLY with raw JSON matching:
{
  "role_title": "string",
  "hard_requirements": ["string", ...],
  "preferred_requirements": ["string", ...],
  "key_skills": ["string", ...]
}
No markdown, no commentary."""


def extract_job_requirements(jd_text: str) -> Optional[JobRequirements]:
    try:
        data = _call_json(JD_SYSTEM_PROMPT, f"Job description:\n\n{jd_text}")
        return JobRequirements(**data)
    except Exception as e:
        print(f"   [Error parsing job description]: {e}")
        return None


# =====================================================================
# STAGE 4: RESUME EXTRACTION (WITH EVIDENCE BULLETS)
# =====================================================================

RESUME_SYSTEM_PROMPT = """You are a professional hiring system. Analyze the raw
resume text and extract a JSON object matching this schema:

{
  "name": "Full string name",
  "email": "email address string",
  "skills": ["skill1", "skill2", ...],
  "experience_years": float_number,
  "education": "degree attained string",
  "evidence_bullets": ["verbatim or lightly cleaned achievement/experience line", ...]
}

Rules for evidence_bullets:
- Pull directly from the experience/projects sections — actual sentences
  describing what the candidate built, owned, or achieved.
- Do NOT copy the skills list itself into evidence_bullets. Evidence must
  come from experience/project descriptions, not a bare skills line.
- If a listed skill never appears in any real experience description,
  that is expected and fine — do not fabricate evidence to fill the gap.

Respond ONLY with the raw JSON object. No markdown, no extra text."""


def extract_candidate_data(resume_content: str) -> Optional[CandidateProfile]:
    try:
        data = _call_json(
            RESUME_SYSTEM_PROMPT,
            f"Parse and extract the details from this profile text:\n\n{resume_content}",
        )
        return CandidateProfile(**data)
    except Exception as e:
        print(f"   [Error calling Groq API]: {e}")
        return None


# =====================================================================
# STAGE 4.5: HARD-REQUIREMENT VERIFICATION (LLM-GROUNDED, NOT WORD-OVERLAP)
# =====================================================================
# Naive word-overlap between a requirement sentence and an evidence bullet
# is unreliable: "built a production LLM pipeline" and "built production-
# grade LLM applications" clearly mean the same thing to a human, but share
# almost no exact word tokens. Instead, we ask the LLM to judge each
# requirement directly against the candidate's evidence — the same way a
# human recruiter would read it — and require it to cite the specific
# bullet it's relying on, so it can't just wave through a"yes".

REQUIREMENT_CHECK_SYSTEM_PROMPT = """You verify hiring requirements against a
candidate's evidence bullets. Be strict but sensible — this is not a keyword
match, it's a judgment call a good recruiter would make.

For EACH requirement, decide if it is satisfied using ONLY the evidence
bullets provided (not general skills, not assumptions, not the candidate's
job title alone).

Rules:
- satisfied = true only if some bullet(s) genuinely demonstrate the
  requirement, even if the wording differs from the requirement text.
- satisfied = false if the bullets are silent on it, or only tangentially
  related (e.g. "coordinated timelines" does NOT satisfy "built LLM
  applications").
- evidence must be a real phrase drawn from the bullets given — never invent
  evidence that isn't there.
- Preserve each requirement's exact text in your output.

Respond ONLY with raw JSON:
{"results": [{"requirement": "string", "satisfied": true/false, "evidence": "string or NONE"}, ...]}
No markdown, no commentary."""


def verify_hard_requirements(profile: "CandidateProfile", job: "JobRequirements") -> List[dict]:
    if not job.hard_requirements:
        return []
    user_prompt = (
        "Requirements:\n"
        + "\n".join(f"- {r}" for r in job.hard_requirements)
        + "\n\nCandidate evidence bullets:\n"
        + ("\n".join(f"- {b}" for b in profile.evidence_bullets) or "(none provided)")
    )
    try:
        data = _call_json(REQUIREMENT_CHECK_SYSTEM_PROMPT, user_prompt)
        return data.get("results", [])
    except Exception as e:
        print(f"   [Warning] Could not verify hard requirements: {e}")
        # Fail safe: treat unverifiable requirements as unmet rather than
        # silently granting credit.
        return [{"requirement": r, "satisfied": False, "evidence": "NONE"} for r in job.hard_requirements]


# =====================================================================
# STAGE 5: JD-AWARE, EVIDENCE-CHECKED SCORING
# =====================================================================

def _is_evidenced(skill: str, evidence_bullets: List[str]) -> bool:
    """A skill only 'counts' if it's actually backed up by an experience
    bullet, not just present in the skills list. This is the core guard
    against keyword-stuffing."""
    skill_lower = skill.lower()
    return any(skill_lower in bullet.lower() for bullet in evidence_bullets)


def compute_score(profile: CandidateProfile, job: JobRequirements, hard_check_results: List[dict]) -> dict:
    """Returns a dict with composite_score plus a breakdown so the ranking
    is auditable, not a black box. `hard_check_results` comes from
    verify_hard_requirements() — an LLM judgment per requirement, not a
    word-overlap heuristic."""

    # --- Facet A: Experience scaling (max 30) ---
    experience_score = min(profile.experience_years * 4.0, 30.0)

    # --- Facet B: Evidenced skill match against JD key_skills (max 40) ---
    candidate_skills_lower = {s.lower() for s in profile.skills}
    evidenced_matches = []
    listed_only_matches = []  # present in skills list, but NOT backed by evidence
    for jd_skill in job.key_skills:
        jd_skill_lower = jd_skill.lower()
        listed = any(jd_skill_lower in s for s in candidate_skills_lower)
        evidenced = _is_evidenced(jd_skill, profile.evidence_bullets)
        if listed and evidenced:
            evidenced_matches.append(jd_skill)
        elif listed and not evidenced:
            listed_only_matches.append(jd_skill)

    skill_score = 0.0
    if job.key_skills:
        # Evidenced matches count fully; list-only ("keyword stuffed") matches
        # count at a fraction, so stuffing the skills line without backing it
        # up in experience cannot reach a top score.
        skill_score = min(
            (len(evidenced_matches) * 8.0) + (len(listed_only_matches) * 2.0),
            40.0,
        )

    # --- Facet C: Hard requirements gate (max 20, but missing ones are flagged) ---
    # Uses LLM-verified results (see verify_hard_requirements) rather than
    # word-overlap matching, which was too brittle in both directions: it
    # previously auto-passed candidates whose skills list happened to share
    # a word with the requirement text, and a stricter word-overlap version
    # then wrongly failed candidates whose evidence used different phrasing
    # for the same real accomplishment.
    hard_met = [r["requirement"] for r in hard_check_results if r.get("satisfied")]
    hard_missing = [r["requirement"] for r in hard_check_results if not r.get("satisfied")]

    hard_score = 0.0
    if job.hard_requirements:
        hard_score = (len(hard_met) / len(job.hard_requirements)) * 20.0
    else:
        hard_score = 20.0  # no hard requirements specified — don't penalize

    # --- Facet D: Education weight (max 10) ---
    education_text = profile.education.lower()
    if any(k in education_text for k in ["computer science", "b.tech", "m.tech"]):
        education_score = 10.0
    elif any(k in education_text for k in ["degree", "b.sc", "engineering"]):
        education_score = 5.0
    else:
        education_score = 0.0

    composite = experience_score + skill_score + hard_score + education_score

    return {
        "composite_score": round(composite, 2),
        "breakdown": {
            "experience": round(experience_score, 2),
            "skill_match": round(skill_score, 2),
            "hard_requirements": round(hard_score, 2),
            "education": round(education_score, 2),
        },
        "evidenced_skills": evidenced_matches,
        "unevidenced_listed_skills": listed_only_matches,
        "hard_requirements_met": hard_met,
        "hard_requirements_missing": hard_missing,
    }


# =====================================================================
# STAGE 6: JUSTIFICATION BULLETS (AUDIT TRAIL)
# =====================================================================

JUSTIFICATION_SYSTEM_PROMPT = """Write a short fit summary for a recruiter.

Rules:
- Return 2-3 bullets, each <= 25 words, starting with an action verb.
- Each bullet must reference something concrete from the candidate's
  evidence bullets or education — no generic praise.
- If hard requirements are missing, one bullet should name the gap plainly.
- Never use: "rockstar", "ninja", "10x", "guru", "passionate".
- Never restate the numeric score.

Respond ONLY with raw JSON: {"bullets": ["string", "string", "string"]}"""


def generate_justification(profile: CandidateProfile, job: JobRequirements, score_info: dict) -> List[str]:
    user_prompt = (
        f"Role: {job.role_title}\n"
        f"Hard requirements met: {score_info['hard_requirements_met']}\n"
        f"Hard requirements missing: {score_info['hard_requirements_missing']}\n"
        f"Evidenced skills: {score_info['evidenced_skills']}\n"
        f"Candidate education: {profile.education}\n"
        f"Candidate evidence bullets: {profile.evidence_bullets}"
    )
    try:
        data = _call_json(JUSTIFICATION_SYSTEM_PROMPT, user_prompt)
        return data.get("bullets", [])
    except Exception as e:
        print(f"   [Warning] Could not generate justification: {e}")
        return []


# =====================================================================
# STAGE 7: PIPELINE EXECUTION
# =====================================================================

def execute_pipeline(jd_path: str, resumes_directory: str, output_path: str = "ranked_candidates.json"):
    if not os.path.exists(jd_path):
        print(f"Job description file not found at '{jd_path}'.")
        return

    with open(jd_path, "r", encoding="utf-8", errors="ignore") as f:
        jd_text = f.read()

    print("Parsing job description...")
    job = extract_job_requirements(jd_text)
    if not job:
        print("Could not parse the job description. Aborting.")
        return
    print(
        f"   Role: {job.role_title} | "
        f"{len(job.hard_requirements)} hard reqs, "
        f"{len(job.preferred_requirements)} preferred, "
        f"{len(job.key_skills)} key skills\n" + "=" * 50
    )

    if not os.path.exists(resumes_directory):
        print(f"Created data storage track at: '{resumes_directory}'")
        os.makedirs(resumes_directory, exist_ok=True)
        return

    all_files = [f for f in os.listdir(resumes_directory) if f.endswith(".txt")]
    if not all_files:
        print(f"No resume files found in '{resumes_directory}'.")
        return

    leaderboard = []

    for filename in all_files:
        file_path = os.path.join(resumes_directory, filename)
        print(f"Reading file: {filename}...")
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                raw_text = f.read()

            profile = extract_candidate_data(raw_text)
            if not profile:
                print(f"   [Skipped] Could not parse {filename}")
                continue

            hard_check_results = verify_hard_requirements(profile, job)
            score_info = compute_score(profile, job, hard_check_results)
            justification = generate_justification(profile, job, score_info)

            record = RankedCandidate(
                name=profile.name,
                email=profile.email,
                skills=profile.skills,
                experience_years=profile.experience_years,
                education=profile.education,
                composite_score=score_info["composite_score"],
                hard_requirements_met=score_info["hard_requirements_met"],
                hard_requirements_missing=score_info["hard_requirements_missing"],
                justification=justification,
                origin_file=filename,
            )
            leaderboard.append(record.model_dump())
            print(f"   [Success] {profile.name} | Score: {score_info['composite_score']}")

        except Exception as file_error:
            print(f"   [Critical File Error] Failed processing {filename}: {file_error}")

    leaderboard.sort(key=lambda item: item["composite_score"], reverse=True)

    with open(output_path, "w", encoding="utf-8") as out_f:
        json.dump({"job_requirements": job.model_dump(), "candidates": leaderboard}, out_f, indent=4)

    print("=" * 50 + f"\nDone. Ranked {len(leaderboard)} candidates -> '{output_path}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="JD-aware, evidence-checked resume ranker")
    parser.add_argument("--jd", default="./data/job_description.txt", help="Path to job description text file")
    parser.add_argument("--resumes", default="./data/resumes/", help="Directory of .txt resumes")
    parser.add_argument("--out", default="ranked_candidates.json", help="Output JSON path")
    args = parser.parse_args()

    execute_pipeline(args.jd, args.resumes, args.out)