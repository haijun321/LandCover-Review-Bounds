# Brazil | archived 2020 operational map revisions

This independent-source replication uses three releases of the same 2020 annual map from Esri, Impact Observatory and Microsoft. There was no refitting, added displacement or label-driven search for subregions. PLAN.md is a local retrospective decision record. We chose the geographic strip after checking metadata and nationwide reference frequencies, before inspecting the paired predictions or regional scores. It is not a prospective preregistration or a probability sample of Brazil. We do not claim access to production workflows, or that the model training data have zero overlap with external references.

## Data and attribution

* Impact Observatory, Esri and Microsoft, 10 m land use/land cover from Sentinel-2, tile 23K, 2020, accessed 25 December 2026 through Microsoft Planetary Computer. Each STAC collection states [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We processed subsets, harmonized legends and grids and aggregated the results.
* A. [Esri 10-Meter Land Cover (10-class)](https://planetarycomputer.microsoft.com/dataset/io-lulc), [STAC item](https://planetarycomputer.microsoft.com/api/stac/v1/collections/io-lulc/items/23K-2020).
* B. [10m Annual Land Use Land Cover (9-class) V1](https://planetarycomputer.microsoft.com/dataset/io-lulc-9-class), [STAC item](https://planetarycomputer.microsoft.com/api/stac/v1/collections/io-lulc-9-class/items/23K-2020).
* C. [10m Annual Land Use Land Cover (9-class) V2](https://planetarycomputer.microsoft.com/dataset/io-lulc-annual-v02), [STAC item](https://planetarycomputer.microsoft.com/api/stac/v1/collections/io-lulc-annual-v02/items/23K-2020).
* MapBiomas Project, Collection 9 Brazilian Annual Land Cover and Land Use Map Series, 30 m [validation points](https://brasil.mapbiomas.org/en/downloads/pontos-de-validacao/), accessed 25 December 2026. The MapBiomas Brasil website identifies CC BY 4.0. The CSV is acquired from the official public download URL in extract.py. Its SHA-256 digest is checked. We used only 2020 reference labels, merged classes and aggregated counts. The archive excludes coordinates, imagery and raw reference records.
* Background: [Esri's 2020 map announcement](https://www.esri.com/about/newsroom/announcements/esri-releases-new-2020-global-land-cover-map) and [product update](https://www.esri.com/arcgis-blog/products/arcgis-living-atlas/imagery/global-land-cover-updates). We use the Planetary Computer collection IDs throughout to avoid mixing provider version conventions.

All item intervals extend from 1 January 2020 to 1 January 2021. This does not imply identical acquisition dates, compositing rules or inputs across releases. The STAC records for A and B carry historical notices of intended retirement in December 2024. We retrieved all three rasters by anonymous STAC signing on the above access date. Future availability is uncertain. No credentials or signed links are stored.

A uses separate grass and scrub/shrub predictions. B updates the model and combines those two into rangeland. C changes temporal consistency and the UTM alignment. All use Sentinel-2 imagery. Per-collection metadata and a digest for each compressed byte range appear in records/. Offset and count indices depend on the exact COG files, so changed distributions should be treated as new data.

## Frame and reference protocol

The rectangle in UTM 23S (EPSG:32723) extends from 200,000 to 800,000 m east and from 7,900,000 to 8,100,000 m north. The origin is its northwest corner in C. Each of 60,000 by 20,000 10 m cells uses the nearest native prediction per release. The three grids have identical orientation and scale, so a constant integer row/column offset is exact for nearest-neighbor sampling here. Relative source center residuals (east,north) in m are A (+2.509,−3.682), B (+0.253,+3.028), C (0,0). The extraction covers a one-cell rim. A classes 3 and 6 become 11 before change detection and agreement scoring. Every retained pixel and all its eight neighbors must be classified and cloud-free on all three maps. This drops 7400 of 1.2 billion core cells. The eligible area is 119,999.26 square km on the projected grid. Map changes can reflect grid or processing differences as well as label revisions.

The external audit uses the MapBiomas Collection 9 stratified validation file (85,152 rows, inspected with 30 m Landsat imagery). We assume longitude and latitude are WGS84 and locate the containing C pixel. There are 1173 point locations in the rectangle. None carry the explicit Treinamento field value in AMOSTRAS. Of these, 1048 have COUNT_2020 at least 2 (medium or high interpreter agreement). After the fixed crosswalk 863 reference points remain in distinct eligible cells. We read actual CLASS_2020 Portuguese strings, not numeric IDs. The conversion is in extract.py. Target classes are 1 water, 2 trees, 4 flooded vegetation, 5 crops, 7 built area, 8 bare ground and 11 rangeland. We excluded ambiguous classes such as savanna. Reference support, legends and observation dates can differ from these products. The retained comparisons condition on this mask and make no area-weighted or design-unbiased accuracy claims. We treat these as external reference disagreements, not verified errors against exact 10 m field truth.

## Verification

From a fresh copy of this folder use Python 3 with NumPy. File SHA256SUMS is relative to this directory.

    sha256sum -c SHA256SUMS
    python3 -B summary.py

The latter checks both 10% review allocations and the four reference variants using de-identified histograms only. In H.csv, row and column correspond to the two updates. Code 0 means unchanged. Codes 1 through 9 give one plus the number of neighbors agreeing with the old name. The entry in a joint bin is a count of eligible pixels. ref_counts.csv contains binned reference observations (y, interpreter agreement, edge indicator, three map names, two score codes, frequency). The label votes denotes the archived COUNT field, not a new vote. summary.csv gives each pair's test counts. Active denotes candidate count exceeding the cap. For these two pairs uniform and priority inspect all candidates, the margin contrasts vanish exactly, and every admissible completion with positive denominator yields zero gain. No additional label budget can establish a strict advantage. This is an algebraic result, not an estimate with a finite-sample confidence interval.

For a new full-area census from the public sources, work in a **fresh writable copy** of this folder with at least 1 GB disk space, GDAL Python bindings, pyproj, NumPy and a C++17 compiler with OpenMP. The original run used GDAL 3.10.3, NumPy 2.2.4 and pyproj 3.7.1 for extraction and the independent spatial check. The network step requests fresh temporary URLs from the [public STAC API](https://planetarycomputer.microsoft.com/docs). The local TIFF files are sparse, incomplete byte-range caches covering only this window. Approximate transfer for the three map files is 143 MB. The names of the derived local TIFFs are the collection IDs. Do not distribute them as complete rasters.

    python3 -B meta.py
    python3 -B fetch.py
    g++ -O3 -std=c++17 -fPIC -fopenmp -shared count.cpp -o count.so
    python3 -B extract.py
    python3 -B verify.py
    python3 -B summary.py --raw

The extraction recomputes the two-score histogram. verify.py provides a second implementation with GDAL coordinate transforms, NumPy masks, individual point predictions and a separate census. The --raw option compares these summaries and the input segment digests with the supplied records. Scripts expect the original COG layouts and raw CSV digest. This workflow generates local files; do not run it in a directory with previous results of the same names.
