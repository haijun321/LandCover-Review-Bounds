# Targeted review of revised land-cover maps

If a review team can inspect 10% of the map, does checking changes in homogeneous neighborhoods first find more newly introduced errors than uniform review?

**Houston 2013 illustrates the problem.** Across repeated fits, the expected detection gain on labeled pixels was 13.31 percentage points. Of that, 11.65 points came from a shift in how much review reached the labeled changes. With missing labels elsewhere, the full-area gain could range from −29.12 to +40.49 points.

![Three observed gains and their sharp bounds. All three bounds include zero.](figures/overview.svg)

## Start here

From the repository root, run the following offline check with Python 3.12. Only the standard library is needed for this command.

    python -B verify.py

Expect a two-class example, the numerical breakdown for three scenes, the supervised check and both published-product studies. The last line should read **ALL REQUESTED CHECKS PASSED**. No external data, API keys, internet access or model fitting are needed for this path. Do not use -O.

For extended checks on a clean Linux environment with Python 3.12, install the pinned packages in a virtual environment and run the full offline suite.

    python -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python -B verify.py --full

Windows users with Python 3.12 can run the basic check with `py -3.12 -B verify.py`. For the extended suite see [REPRODUCE.md](REPRODUCE.md). Package installation may require internet access.

## What the method measures

A new error occurs when a previously correct class changes to an incorrect one. A correction and a switch between wrong classes contribute zero. The outcome is the difference in expected detection rates, pooled over new errors. Positive values favor priority review. This comparison keeps the two rules at the same total map-wide effort.

The method assigns **one reference class per location across repeated fits** of the same scene. The unknown class controls both the number of errors and the expected difference in detections. We compute the most extreme compatible ratios, the fewest favorable new labels that could certify a gain, and sampling allocations for a threshold decision or a ratio estimate.

| Controlled clustering experiment | Observed gain | Allocation shift | Within labeled changes | Reranked at matched effort | Minimum extra labels for a positive lower bound |
|---|---:|---:|---:|---:|---:|
| Houston 2013, pooled | +13.31 | +11.65 | +1.66 | +1.37 | 171,633 |
| Houston 2018 | +6.41 | +2.84 | +3.57 | +3.30 | 47,407 |
| Augsburg | +2.06 | +2.55 | −0.48 | −0.70 | 10,269 |

All gains are percentage points. The post hoc decomposition adds the shift and within terms before rounding. Reranking changes the policy on the known mask and is a separate diagnostic. The last column assumes the most favorable possible responses. It gives no guarantee for actual responses.

## External checks at the original 10% cap

| Product comparison | Changed share | Observed evidence | Priority gain |
|---|---:|---|---:|
| US, two NLCD generations for 2021 | 14.75% | 16 new errors among 559 reference sites | −0.78 pp |
| Brazil, 2020 A to B | 6.21% | 12 new disagreements with the proxy | 0.00 pp |
| Brazil, 2020 B to C | 1.60% | 4 new disagreements with the proxy | 0.00 pp |

A single US pair does not test cross-refit tightening. Matching effort on the 84 observed US changes gives +0.85 pp. Neither sign is stable enough to recommend a universal ranking. The Brazilian comparisons share 863 sites and the middle product. The 30 m references are proxies for 10 m predictions. All candidates also fit in all 200 supervised Houston 2018 pairs. Product revisions are retrospective checks, without human review times or national extrapolation.

## Trace the results

| Question | Entry points |
|---|---|
| What do the full-area bounds and favorable label counts mean? | [Core algorithm](audit/identify.py), [independent bisection](tools/recompute_margins.py), [budget checks](checks/thresholds.csv) |
| How were the 840 original and refitted cluster maps handled? | [Cluster reconstruction](cluster/README.md), [aggregate checks](cluster/verify.py) |
| What is the difference between shifting effort and ranking better? | [Score counts](A6/data/levels.csv), [decomposition](A6/check.py), [rematching](A7/verify_evidence.py) |
| Can the audit results be checked without imagery? | [Numerical tests](audit/test_math.py), [inversion checks](audit/inversion_review.py) |
| Does the result change under supervised classification? | [Supervised pipeline](supervised/fit.py), [confusion matrices and allocations](supervised/offline.py) |
| Where did the revised public maps come from? | [US](US/README.md), [Brazil](Brazil/README.md) |
| How are the two comparison charts made? | [Figure 3](figures/Figure3/README.md), [Figure 5](figures/Figure5/README.md) |

The quick suite checks arithmetic from archived aggregates. The extended suite checks saved trial, resampling and inversion records. Pixel-level verification requires separately obtained inputs. See [reproduction levels](REPRODUCE.md) and [sources and permissions](DATA_SOURCES.md).

## Associated study

*Bounding the Gain from Targeted Review of Land-Cover Map Revisions with Incomplete Reference Labels*. Research manuscript, under author review. Identify the snapshot by the Git commit used. No journal acceptance or publication is implied.

No blanket software license is asserted in this snapshot. Upstream data and software retain their own terms. The source data, aerial chips, individual aerial calls, location keys and fitted pixel maps are outside the repository.
