
# Hybrid Matching Engine — Benchmark Results

## 1. Objective

Compare a pure keyword baseline against a hybrid
matching engine using Precision@5 and NDCG@10.

## 2. Dataset

- Benchmark: Golden Benchmark v1
- Total candidate-job pairs: 120
- Development pairs: 70
- Holdout pairs: 50
- Domains: AI/ML, Python Backend, Frontend,
  and Data Analytics
- Relevance labels: 0, 1, 2, 3

## 3. Matching Models

### Keyword Baseline

Unweighted coverage of normalized required
and preferred job skills.

### Hybrid Matcher

| Component | Weight |
|---|---:|
| Mandatory skills | 55% |
| Preferred skills | 20% |
| TF-IDF cosine similarity | 15% |
| Experience alignment | 10% |

Mandatory skill coverage below 50% caps
the final score at 55.

A shared TF-IDF vectorizer is fitted on the
job corpus and reused during evaluation.

## 4. Evaluation Methodology

- Both models evaluate identical candidate-job pairs.
- Candidates are ranked separately for each job.
- Score ties are resolved by candidate ID.
- Relevance labels >= 2 count as relevant.
- NDCG uses exponential relevance gain.
- Metrics are macro-averaged across jobs.
- Scoring weights remain unchanged between splits.

## 5. Benchmark Results

| Split | Model | Precision@5 | NDCG@10 |
|---|---|---:|---:|
| Dev | Keyword | 1.0000 | 0.9715 |
| Dev | Hybrid | 1.0000 | 0.9858 |
| Holdout | Keyword | 1.0000 | 0.9932 |
| Holdout | Hybrid | 1.0000 | 0.9983 |

### NDCG Improvement

- Development: +0.0143
- Holdout: +0.0051

### Holdout Per-Job NDCG@10

| Job | Keyword | Hybrid |
|---|---:|---:|
| Data Analyst | 1.0000 | 1.0000 |
| Backend Developer | 0.9859 | 1.0000 |
| ML Engineer | 0.9884 | 0.9934 |
| Frontend Developer | 0.9986 | 1.0000 |

## 6. Reproducibility

Run from the repository root:

```powershell
$env:PYTHONPATH="src"

python scripts/validate_benchmark.py
python scripts/evaluate_matchers.py --split dev
python scripts/evaluate_matchers.py --split holdout
python -m pytest -q
```

## 7. Testing

72 automated tests passed, covering:

- Synthetic data generation
- Skill normalization
- Hybrid scoring
- Mandatory skill guardrails
- Keyword matching
- Shared TF-IDF similarity
- Ranking evaluation metrics

## 8. Limitations

- Synthetic resumes and jobs may not represent
  real-world recruitment complexity.
- Relevance labels are AI-assisted rather than
  independently validated by recruitment experts.
- Pair-level splits share job profiles and may
  share candidates.
- Missing job experience requirements prevent
  meaningful evaluation of experience alignment.
- TF-IDF captures lexical similarity rather than
  deep semantic understanding.
- Latency and large-scale performance have not
  yet been benchmarked.

## 9. Conclusion

The hybrid matcher improved NDCG@10 on both
development and holdout sets while maintaining
Precision@5 of 1.0000.

These results demonstrate improved ranking
quality within the synthetic benchmark, not
proven real-world recruitment accuracy.
