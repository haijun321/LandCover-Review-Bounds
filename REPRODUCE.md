# Reproduction guide

## 1. Basic verification

Use a clean checkout, or extract the whole supplementary ZIP. From its root, run the following with CPython 3.12 and assertions enabled.

    python -B verify.py

This uses only Python's standard library. It checks the SHA-256 inventory, a small illustrative example, the observed gains in Table 2, the post hoc decomposition in Table S10, matched-effort reranking and the 10% cap. It replays 48 bisection decisions per endpoint and checks both adjacent margins at 21 thresholds in two directions. It reconstructs the US primary and matched gains and the two Brazilian saturation results from grouped counts. A positive lower bound uses a strict inequality.

The trace tables store sums, not individual labels. A valid trace establishes consistency conditional on those sums. Reading the trace cannot verify which class attained an extremum at a pixel. Section 3 addresses that question with separately obtained data.

## 2. Extended offline suite

The tested environment was Linux x86-64, CPython 3.12.16 and the scientific packages in requirements.txt. Use a fresh environment. Linux commands appear on the project homepage. The corresponding commands for Windows PowerShell with a Python 3.12 launcher are below.

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -B verify.py --full

Installations need access to the relevant package source. Both verification modes work from existing records without contacting the map providers. The extended suite uses a new temporary directory. Windows-specific package behavior has not been tested. Prefer Linux or WSL for the complete scientific pipeline. Direct execution of the historical scripts outside this wrapper can write cache files. Use a disposable copy for reconstruction.

| Output | What the extended suite checks | What it cannot establish alone |
|---|---|---|
| Tables 1–4 and 800 clustering pairs | Partition index, aggregate counts, resampling, weighted accuracy, endpoints and totals | Pixel identities or geographic representativeness |
| Theory and S1–S3 | 40,100 unrestricted small-frame completions, 2,000 synthetic inverse sets and archived margins | Validity of an unobserved real reference class |
| Table 5, Figure 3, A2–A3 | Empirical SD and ratio RMSE over 27,000 archived runs and acceptance of 42,000 archived inversions | A repeated field study or independent labels |
| A4–A5 | No individual aerial records included. The aggregate sensitivity table is retained | Human adjudication or independent agreement |
| A6–A7 | Transition direction, 1/5/10/20% caps, matched effort, mask sensitivity and disconnected ratio acceptance | Probability sampling from outside the reference frame |
| Figure 4, A8 | 210 supervised confusion matrices and 800 trial-budget combinations | A new supervised training run |
| Figure 5, A9 | 25 US tiles via counts, US secondary checks, the 3 km grid input, four Brazilian subsets and the cap | A fresh download of every pixel or a national estimate |

H13 and H13R in the stored files are two batches from Houston 2013. H13J pools them. H18 is Houston 2018. A7 as a scene identifier means Augsburg. A7 as a folder is a supplementary note. The primary comparison keeps the area cap fixed at 10%. The other caps are sensitivity analyses.

## 3. Rebuild from original cluster maps

Use the [cluster instructions](cluster/README.md) for the original nine processed files, the data layout, C++ requirements and archive route. The following commands assume an authorized existing map archive. Set the paths to the corresponding local locations. Do not commit that archive. If starting from a fresh reconstruction set HOU_FITS to the H13/fits directory under the new dense directory.

    export DENSE_DIR=/absolute/path/to/dense
    export HOU_FITS=/absolute/path/to/newstudy/hou/fits
    export HOU_RAW=/absolute/path/to/dfc2013.mat
    python -B tools/from_maps.py --sampling

The wrapper checks the 840 original and refitted partition arrays against the digest index, derives new-event histories, reconstructs the main bounds using the original ratio iterations, and repeats the endpoint search by scalar bisection. It also checks favorable-label thresholds at −10, −5, −2, 0, 2, 5 and 10 percentage points. Omit --sampling to skip regenerating the 27,000 repeated draws and the 42,000 inversion inputs. The wrapper places the intermediate label, coordinate and pixel-level arrays in a temporary directory. It does not upload anything. It assumes the processing conventions in the paper and does not refit the clustering model.

The two searches share event extraction and class histories. The alternate solver is a numerical cross-check, not an independent source of labels. Its six traces and 42 strict crossings are stored in checks/. Recompute them on a pre-existing authorized cache with this command.

    python -B tools/recompute_margins.py /path/to/audit/cache new_traces

## 4. Supervised Houston 2018

Use the OUC / DCMNet release identified in the manuscript, not an official blind test. Point H18_RAW to the directory containing houston_hsi.mat, houston_lidar.mat, houston_gt.mat and houston_index.mat. Run preparation only in a fresh copy as it writes cache files.

    cd supervised
    sha256sum -c PLAN.sha256 fit.sha256
    export H18_RAW=/absolute/path/to/Houston2018
    python -B prepare.py
    python -B check_fields.py
    python -B fit.py cache new_predictions 6
    python -B score.py cache new_predictions new_scores
    python -B validate.py cache new_predictions new_scores
    python -B verify_bounds.py cache new_predictions new_scores
    python -B influence.py ../cluster/dense/H18
    python -B map.py new_predictions new_scores ../cluster/frozen/data_H18/H18_trials.csv new_map.pdf

The prediction path must not exist. Reduce the worker count if memory is limited. The recorded fits used Linux fork, six workers, one estimator thread each and a single fixed seed per paired run. Time and resident memory are machine-dependent. Exact prediction digests may also be sensitive to platform and library versions. The historical logs, the hashes of all displacements and predictions, the local plan and the run-level records are in supervised. The plan is a local decision record, not a public preregistration. check_fields.py compares all arrays to the original generator. score.py reads test labels after the predictions have been locked. validate.py independently recounts changes, errors, agreement cutoffs, coverage, accuracy and inactive bounds. verify_bounds.py independently checks four nontrivial shared-class roots, two strict thresholds and matched-effort gains. influence.py uses the archived clustering trials to check the effect of leaving out the pair with the largest candidate count. The map panels show class predictions, not reference labels.

## 5. Published products and figures

Use the [US guide](US/README.md) and the [Brazil guide](Brazil/README.md) for acquisition. These optional steps need network access, software beyond requirements.txt and new local output paths. Match the archived input checksums before comparing results. Work outside a Git checkout when downloading provider data. Map availability can change.

Rebuild the README graphic with Python using tools/overview.py. Figures 3 and 5 have their code and aggregate plotting inputs under figures/. Run each plotting script in a separate copy of its directory. The plotting steps additionally require Inkscape and Lato. The actual original imagery, aerial chips and supervised map rasters are excluded.

## 6. Interpretation

The observed gain is 100 times the priority-minus-uniform difference in expected hits divided by observed new-error occurrences. The within-change component uses the original inclusion probabilities. Matching reranks only observed changes at equal expected effort. It needs the label mask. Identification bounds vary missing labels at fixed fits. The paired resampling intervals vary experimental fits with a fixed reference mask. These are different uncertainty questions.
