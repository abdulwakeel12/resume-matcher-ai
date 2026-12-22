
# Resume Matcher AI

A reproducible AI-powered resume and job matching system developed as part of a six-week Applied AI & Machine Learning Virtual Internship.

## Project Objective

Build an end-to-end machine learning system that matches candidate resumes with relevant job postings using skill normalization, machine learning, explainable ranking, and responsible AI practices.

The project is designed to run on a standard laptop CPU without paid APIs or external AI services.

## Current Status

Week 1 â€” Project Setup & Synthetic Data Generation

- Deterministic synthetic data generator
- Structured Python package
- Pinned dependencies
- Synthetic candidate, job and application datasets
- Automated data quality and reproducibility tests
- SHA-256 reproducibility verification

## Technology Stack

- Python 3.11
- FastAPI
- Pydantic
- Scikit-learn
- Pytest
- Uvicorn
- Git and GitHub

## Repository Structure

```text
resume-matcher-ai/
â”œâ”€â”€ src/
â”‚   â””â”€â”€ matcher/
â”‚       â”œâ”€â”€ __init__.py
â”‚       â”œâ”€â”€ data_gen.py
â”‚       â”œâ”€â”€ taxonomy/
â”‚       â”œâ”€â”€ ranking/
â”‚       â”œâ”€â”€ safety/
â”‚       â””â”€â”€ api/
â”œâ”€â”€ tests/
â”‚   â””â”€â”€ test_data_gen.py
â”œâ”€â”€ data/
â”‚   â””â”€â”€ synthetic/
â”‚       â”œâ”€â”€ candidates.jsonl
â”‚       â”œâ”€â”€ jobs.jsonl
â”‚       â””â”€â”€ applications.jsonl
â”œâ”€â”€ .env.example
â”œâ”€â”€ .gitignore
â”œâ”€â”€ .gitattributes
â”œâ”€â”€ pyproject.toml
â”œâ”€â”€ requirements.txt
â””â”€â”€ README.md
```

## Local Setup

### Step 1: Clone the repository and create a virtual environment

```bash
git clone https://github.com/abdulwakeel12/resume-matcher-ai.git
cd resume-matcher-ai
python -m venv .venv
```

Activate the virtual environment.

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### Step 2: Install dependencies

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

### Step 3: Generate the dataset and run tests

```bash
python -m matcher.data_gen --seed 42
python -m pytest
```

Expected dataset output:

```text
Generated 300 records: data/synthetic/candidates.jsonl
Generated 60 records: data/synthetic/jobs.jsonl
Generated 1200 records: data/synthetic/applications.jsonl
```

Expected test result:

```text
16 passed
```

## Synthetic Dataset

| Dataset | Records | Description |
|---|---:|---|
| Candidates | 300 | Synthetic candidate profiles and resumes |
| Jobs | 60 | Job postings and skill requirements |
| Applications | 1200 | Candidate-job pairs and shortlisting outcomes |
| Total | 1560 | Combined synthetic records |

### Candidate Schema

- candidate_id: Unique candidate identifier
- city: Candidate location
- years_exp: Years of professional experience
- raw_skills: List of unnormalized skill strings
- resume_text: Synthetic resume description

### Job Schema

- job_id: Unique job identifier
- title: Job title
- required_skills: Mandatory technical skills
- preferred_skills: Additional desirable skills
- created_at: UTC job creation timestamp

### Application Schema

- candidate_id: Reference to a candidate
- job_id: Reference to a job posting
- applied_at: UTC application timestamp
- shortlisted: Binary outcome (0 or 1)

## Synthetic Data Realism

The dataset includes:

- Eight technology job categories
- Eight Pakistani cities
- Experience levels ranging from 0 to 15 years
- Fresh graduates with sparse skill profiles
- Mixed skill casing and trailing whitespace
- Skill aliases such as Node.js and NodeJS
- Six months of timestamps from January to June 2026
- Unique candidate-job application pairs
- Skill-based probabilistic shortlisting outcomes

## Deterministic Reproducibility

The generator uses a fixed random seed of 42.

Reproducibility is supported by:

- A dedicated seeded random number generator
- Fixed historical timestamp boundaries
- Stable record ordering
- Sorted JSON keys
- UTF-8 encoding
- Consistent LF line endings

Repeated local runs using the same seed produce byte-identical JSONL files.

A different dataset can be generated using:

```bash
python -m matcher.data_gen --seed 43 --output-dir data/alternative
```

## Automated Testing

The project includes 16 automated tests covering:

- Deterministic reproducibility
- Different random seeds
- Dataset record counts
- Candidate schema validation
- Job schema validation
- Application schema validation
- Unique identifiers
- Referential integrity
- Duplicate application prevention
- Six-month timestamp coverage
- Application chronology
- Fresh graduate profiles
- Messy skill strings
- Binary outcome diversity
- Byte-identical file generation
- JSONL serialization and round-trip validation

### Verification Results

- Automated tests: 16/16 passed
- Local SHA-256 reproducibility: Passed
- Dependency integrity: Passed
- Paid API requirements: None

Cross-platform reproducibility is pending independent verification.

## Responsible AI and Data Privacy

All candidate profiles, resumes, job postings and application outcomes are synthetic.

No real personal information, private resumes or API credentials are required.

Shortlisting labels are generated using simulated skill-overlap probabilities. Candidate city is not used in the shortlisting formula.

These synthetic outcomes are intended for educational experimentation and do not represent validated real-world hiring decisions.

## Internship Roadmap

| Week | Milestone | Status |
|---|---|---|
| 1 | Project setup and synthetic data | In progress |
| 2 | SQL features and resume parsing | Planned |
| 3 | Matching engine and FastAPI backend | Planned |
| 4 | Fairness checks and safe AI advice | Planned |
| 5 | Quality tests, red-teaming and documentation | Planned |
| 6 | Final release and walkthrough | Planned |


## Engineering Design Documentation

- [RFC-001: Smart Resume-to-Job Matching Pipeline](docs/matching_pipeline_rfc.md)

The RFC defines the proposed two-stage retrieval and ranking
architecture, canonical skill taxonomy, explainable API contract,
chronological validation strategy, fairness safeguards and
operational fallback policies.

The design targets 50,000 candidates, 5,000 active jobs and
end-to-end p95 latency below 150 ms. These are proposed design
targets, not measured production performance.

## Disclaimer

This project is developed for educational purposes as part of an Applied AI & Machine Learning Virtual Internship. It is not intended for automated real-world hiring decisions.


