
# Engineering RFC-001: Smart Resume-to-Job Matching Assistant

- **Status:** Proposed
- **Milestone:** Week 1 — Task 2
- **Target Scale:** 50,000 candidates and 5,000 active jobs
- **Target SLO:** End-to-end p95 latency <150 ms

## 1. Two-Stage Architecture

The system uses a two-stage retrieval and ranking architecture
to provide fast, transparent and reproducible job recommendations
without requiring paid APIs.

### Stage 1 — Fast Candidate Job Retrieval

- Normalize candidate and job skills using a canonical taxonomy.
- Maintain an in-memory inverted index mapping each canonical
  skill to active job IDs.
- Retrieve and rank jobs using required and preferred skill overlap.
- Return the top 100 jobs, or fewer if fewer jobs qualify.
- Resolve score ties deterministically using job_id.
- Refresh the index when active job postings change.
- Target p95 latency: <25 ms.

### Stage 2 — Explainable Re-ranking

Re-rank the retrieved jobs using normalized skill coverage:

Required coverage = matched required skills / total required skills

Preferred coverage = matched preferred skills / total preferred skills

Raw score = (80 × required coverage) + (20 × preferred coverage)

If 50% or more of mandatory skills are missing, cap the final
score at 49. Preferred skills cannot compensate for substantial
mandatory skill gaps.

If no preferred skills exist, assign 100% weight to required
coverage. Jobs with no mandatory skills are flagged as invalid
for ranking until their requirements are corrected.

Deduplicate normalized skills before calculating coverage.
Candidates with no recognized skills receive no skill-based
recommendations and a request to complete their profiles.

Return scores between 0 and 100, ranked in descending order,
with deterministic job_id tie-breaking.

The initial score represents skill compatibility, not a
calibrated probability of hiring or shortlisting. Future ML
weights must be validated before replacing this baseline.

Target Stage 2 p95 latency: <125 ms, with an internal budget
of 115 ms to reserve 10 ms for API and serialization overhead.

Flow:
Resume → Skill extraction → Normalization → Inverted index
→ Top 100 jobs → Explainable re-ranking → FastAPI response.

## 2. Canonical Skill Taxonomy

Store a versioned skill dictionary in the taxonomy module.
Apply Unicode normalization, case folding, whitespace trimming
and explicit alias mapping. Preserve meaningful symbols such
as those in C++ and C#.

| Raw skill aliases | Canonical skill |
|---|---|
| Python, PYTHON, " python " | python |
| JS, JavaScript | javascript |
| TS, TypeScript | typescript |
| Vue3, Vue.js, VueJS | vue |
| ReactJS, React.js, React | react |
| NodeJS, Node.js | node.js |
| sklearn, scikit-learn | scikit-learn |
| Postgres, PostgreSQL | postgresql |
| ML, Machine Learning | machine learning |
| NLP, Natural Language Processing | natural language processing |
| PyTorch, pytorch | pytorch |
| K8s, Kubernetes | kubernetes |

Unknown aliases are retained for review but do not automatically
receive matching credit. Avoid unsafe fuzzy mappings between
distinct skills such as Java and JavaScript.

Required and preferred skills are stored as separate sets.
If a skill appears in both sets, required status takes priority.
Required skills receive 80% of the baseline score and preferred
skills receive 20%, subject to the mandatory skill penalty.

## 3. Explainable API JSON Contract

Proposed endpoint: POST /api/v1/match

Example response for one ranked job:

```json
{
  "candidate_id": "C0001",
  "taxonomy_version": "1.0.0",
  "ranking_mode": "rule_based",
  "results": [
    {
      "job_id": "J0001",
      "score": 70.0,
      "matched_required": [
        "python",
        "sql",
        "fastapi"
      ],
      "missing_required": [
        "postgresql"
      ],
      "matched_preferred": [
        "docker"
      ],
      "missing_preferred": [
        "kubernetes"
      ],
      "score_breakdown": {
        "required_coverage": 0.75,
        "preferred_coverage": 0.5,
        "required_weight": 0.8,
        "preferred_weight": 0.2,
        "required_points": 60.0,
        "preferred_points": 10.0,
        "raw_score": 70.0,
        "mandatory_penalty_applied": false,
        "score_cap": null
      },
      "model_version": "rules-v1.0.0",
      "upskilling_tip": "Learn PostgreSQL fundamentals and practice SQL queries."
    }
  ]
}
```

The API validates request and response schemas using Pydantic.
Upskilling tips are generated from reviewed skill-specific
templates and never promise employment or invent qualifications.

## 4. Anti-Leakage, Fairness and Operational Policy

### Chronological Validation

Split historical applications using applied_at in UTC:

- Training: January–April 2026.
- Validation: May 2026.
- Testing: June 2026.

Random splitting can expose future application patterns to
training and produce misleading evaluation results.

Only use information available at application time. Fit learned
preprocessing and model weights on training data, tune using
validation data and reserve June for final evaluation.

Shortlisted is the target label, never an input feature.
Exclude future outcomes and post-application information.

### Fairness and Privacy

Exclude gender, age, city, university name, ethnicity, religion
and other protected attributes or unjustified proxies from scoring.

Extract relevant skills rather than scoring unrestricted resume
text containing names, addresses or demographic information.

Evaluate ranking quality using Recall@100 and NDCG@10.
Audit group-level ranking disparities using appropriate,
authorized audit data kept separate from scoring features.

Synthetic outcomes are suitable for development but cannot
establish real-world hiring fairness or predictive validity.

### Operational SLO and Fallback

- Stage 1 retrieval budget: 25 ms.
- Stage 2 ranking budget: 115 ms.
- API and serialization budget: 10 ms.
- End-to-end target: p95 <150 ms.

Benchmark these targets using 50,000 synthetic candidates,
5,000 active jobs and representative concurrent requests.
Record p50, p95, p99 latency, errors and fallback frequency.

If an optional embedding model or learned ranking weights
fail to load, use the skill inverted index and deterministic
weighted rule-based scoring.

If an optional LLM fails, return template-based upskilling tips.
If the index is unavailable, attempt bounded deterministic
retrieval over cached job records; return a controlled 503
response if the request cannot be served within its deadline.

Expose the active ranking mode and model version in responses.
Log failures without storing sensitive resume text.

All latency targets are proposed acceptance criteria and
require verification before production deployment.
