# What was tested

The checks below apply to the study snapshot dated 25 December 2026. They state the level of evidence in each case. They do not certify the unobserved true classes or product licenses.

| Check | Result |
|---|---|
| Score-bin replay, priority and uniform review | 800 paired comparisons, including 480 with every candidate covered |
| Clustering totals and aggregate accuracy | 840 maps, including 40 initial maps. Cross-check passed |
| Supervised summaries | 210 confusion matrices and 800 trial-budget records. All 200 pairs at 10% fit |
| Mathematical examples | 40,100 unrestricted completions and 2,000 synthetic inverse sets checked |
| Numerical endpoint cross-check | Three scenes, two endpoints per scene, 48 bisection steps per endpoint. Agreement within 0.00000001 percentage points |
| Strict label thresholds | 21 scene-threshold pairs, both directions. Neighboring prefix margins checked |
| Sampling | 27,000 replicate rows and 42,000 inversions. 3,993 disconnected accepted sets |
| Same-year releases | US score-bin summary and Brazilian histogram summaries reproduced offline |
| Local partition route | Previously fitted partitions were loaded separately. Transition counts, endpoints, budgets, sampling summaries and inversion knots regenerated. No raw model refitting is claimed for this check |

## Limits of reproducibility

The two root solvers share the underlying maps and transition processing. Their agreement is a numerical check. The US and Brazilian checks are applications to distinct source products. They do not demonstrate interval narrowing under multiple active real revisions. The reproducible inputs here cannot replace field observations or reproduce the two original AI interpretation sessions.

The package was tested with Python 3.12 on Linux. Platform-specific changes, especially native optimization and model fitting, may affect bit-level equality. The SHA256SUMS file verifies the distributed files. It is not a signature or a claim that online datasets will remain unchanged.
