# Central USA | published NLCD generations, target year 2021

Scope and interpretation are in PLAN.md and Supplementary Note A9. Compare a single pair of maps on a fixed region using expected inclusion probabilities. Changes are disagreements between public releases for one year. Production runs, model training and human review were not observed. No nationwide inference is intended. The locally timestamped date is a research record, not a public preregistration.

## Replay from frozen counts

In this directory with Python 3.12, NumPy and pandas as in ../requirements.txt, use a fresh output directory.

    sha256sum -c PLAN.sha256
    python -B score_us.py records new_scores
    python -B decompose.py new_scores
    python -B case_sensitivity.py
    diff -u results/results.csv new_scores/results.csv
    diff -u results/levels.csv new_scores/levels.csv

Small floating point differences may depend on platform. blocks.csv contains one row per 150 km tile, candidates by score (s0–s8) and cross-Level-I changes at the original scores (g0–g8). support.csv is a coordinate-free frequency table at the reference points. c10 is the published validation-table map code. counts_3km.npz contains 250 by 250 arrays of valid and changed counts, in that order, from northwest to southeast, for Figure 5. The 50 raster digests in manifest.csv refer to arrays with a one-cell rim in row-major uint8 format. No source scenes or individual locations are distributed.

Each primary row includes all 559 locations. The other rows are sensitivity checks. initial5000 restricts to plotid <= 5000, distinct from selection_type == 1. In level1, integer division by 10 collapses the three labels with no change to the deployed 16-code probabilities. The secondary matched calculation in score_us.py retains the 84 original changes. The standalone verify_us.py also explores coarse-only reranking on the 55 coarser changes. Do not compare those matched numbers. Only the original 16-class matched reranking is analyzed in the manuscript. Case deletion never reallocates slots. The 10% cap always refers to the core, not to the number of verification samples.

## Optional re-extraction from provider data

Install rasterio (tested 1.5.2) for WCS downloads. Use a new empty directory and a network with access to the MRLC public endpoints. Do not run Python with -O. All inputs were accessed 25 December 2026.

    mkdir raw
    python -B tiles.py raw/tiles 2
    python -B extract_us.py raw extracted
    python -B verify_us.py raw/tiles raw/refcoords
    python -B score_us.py extracted scores_from_raw
    python -B decompose.py scores_from_raw

Acquisition uses [MRLC WCS](https://www.mrlc.gov/data-services-page), Legacy layer NLCD_2021_Land_Cover_L48 and Annual Land-Cover-Native_conus_year_data at 2021. See [USGS product generations](https://www.usgs.gov/centers/eros/what-difference-between-legacy-nlcd-and-annual-nlcd). Annual tile (2,4), zero-based, is read in four overlapping parts because one whole-tile response was incomplete. No imputation. We verified the reconstructed tile digest and all 80 intertile seams. The downloaded arrays are exact inputs to this experiment. A live WCS may change, and equal labels at 559 points cannot establish identity elsewhere. Compare each regenerated digest before using new results as a replay.

The reference reader uses byte ranges from the [USGS Annual NLCD Collection 1.0 reference data](https://doi.org/10.5066/P13EDMAF) and the [validation table](https://doi.org/10.5066/P1KJXXGA). If the service stops accepting ranges, place the corresponding original Annual_NLCD_CONUSV1_Ref_Data_Release.zip at raw/refcoords and Annual_NLCD_CONUSV1_Validation.zip at raw/ref2.zip. This reader expects the archived member names and layout. Changed archives must be inspected separately. The validation table only checks alignment. We use primary classes even if an alternate would agree with a product. The separate rational-arithmetic check is recorded in verified.log. The diagnostic covering 2019–2023 tests only timestamp alignment against official codes.
