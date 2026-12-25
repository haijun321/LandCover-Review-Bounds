# Data and attribution

The code uses third-party datasets and research software. The following records specify provenance and the limits of the checks. Reusers should obtain inputs through the original providers under their terms. No repository-wide license is conferred on third-party data. The local analysis plans document when decisions were made. They do not constitute public preregistration.

| Input | Source and credit | Bundled evidence |
|---|---|---|
| Houston 2013 | University of Houston, Hyperspectral Image Analysis group and NSF-funded National Center for Airborne Laser Mapping, IEEE GRSS Data Fusion Technical Committee. [Contest](https://machinelearning.ee.uh.edu/2013-ieee-grss-data-fusion-contest/). [Recorded MAT package](https://huggingface.co/datasets/danaroth/grss_dfc_2013/tree/ff69a8df6da3a7a455112e82c89289e82ac37c0b) | Counts, trial summaries and hashes |
| Houston 2018 | University of Houston Hyperspectral Image Analysis Lab and IEEE GRSS Image Analysis and Data Fusion Technical Committee. [Challenge](https://machinelearning.ee.uh.edu/2018-ieee-grss-data-fusion-challenge-fusion-of-multispectral-lidar-and-hyperspectral-data/). Processed [DCMNet split](https://github.com/oucailab/DCMNet) via [rs-fusion-datasets 1.0.0](https://pypi.org/project/rs-fusion-datasets/1.0.0/) | Aggregate clustering and Extra Trees results |
| Augsburg | [ISPRS S2FL](https://github.com/danfenghong/ISPRS_S2FL), hyperspectral and DSM layers. [Associated paper](https://doi.org/10.1016/j.isprsjprs.2021.05.011). See the exact input names in the cluster guide. | Aggregate results and mask resampling counts |
| US 2021 maps | [MRLC public service](https://www.mrlc.gov/data-services-page), USGS [primary classes](https://doi.org/10.5066/P13EDMAF) and [validation table](https://doi.org/10.5066/P1KJXXGA) | Grouped counts and aggregate 3 km grid. See [US notes](US/README.md) |
| Brazil 2020 | Esri, Impact Observatory and Microsoft. Harmonized 10 m Sentinel-2 land-cover maps. MapBiomas Project, Collection 9 [validation points](https://brasil.mapbiomas.org/en/downloads/pontos-de-validacao/). Derived histograms after recoding. See the [three STAC records, attribution and changes](Brazil/README.md) and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Aggregate frequencies and source metadata |
| Aerial feasibility study | USDA National Agriculture Imagery Program, Texas Geographic Information Office, 23 June 2012, record 38143. Two automated readings with no human adjudication. | Plan and sensitivity summary only |

The named maps refer to a common nominal year within each regional comparison. Grids, processing and acquisition dates can still differ. The study does not claim that online products are immutable or that reported gains represent national estimates.

No source imagery, test or training label rasters, individual reference coordinates, registration keys, one-row-per-site field records, model binaries, fitted pixel maps or model checkpoints are included. US and Brazilian grouped records can contain count-one bins, without point IDs or coordinates. The archive does contain original provider links, metadata, data-dependent derived statistics, protocol seeds and hashes. Redistribution of derivatives should be reviewed by the authors before any public release.

OpenAI ChatGPT (Codex, GPT-6) assisted with programming, debugging, running analyses, interpreting results, illustrations and writing. This software is a research artifact. Code execution checks internal consistency, not the validity of unobserved labels.
