# CORD validation

| Method | Relation F1 | Flag precision | Flag recall | Field ECE | Review cutoff |
|---|---:|---:|---:|---:|---:|
| B0 rules | 49.3% | n/a | n/a | n/a | n/a |
| Tagger + row grouping | 88.7% | 84.8% | 93.3% | 2.2% | 0.5 |
| Tagger + learned links (seed 13) | 91.4% | 77.8% | 80.8% | 2.2% | 0.65 |
| Tagger + learned links (seed 42) | 92.0% | 75.0% | 84.0% | 2.2% | 0.8 |
| Tagger + learned links (seed 2024) | 91.8% | 77.8% | 84.0% | 2.2% | 0.65 |

Learned relation F1 mean: 91.7%.
Sample standard deviation: 0.3% (percentage-point scale).

B0 assigns a fixed confidence to every emitted field. See the raw counts for its all-review operating point.
All settings selected on validation. Raw counts are in validation.json.
