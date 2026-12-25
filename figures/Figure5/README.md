# Release comparisons

Run python make_release.py with Python 3, NumPy, Inkscape and Lato (regular and bold) to regenerate release.svg and release.pdf. The map is an embedded lossless raster derived from aggregate cell counts. All labels and chart marks are editable vectors.

The US window spans 750 km in each direction in the contiguous US Albers equal area projection (EPSG:5070). The northwestern grid cell center is at (−150000, 2175000) m. Rows advance south and columns east in 30 m steps. The north arrow sits on the central meridian (projected easting zero). The bar shows 150 km on the projected grid. Each counts_3km.npz record reports eligible, changed pixels for a 100 by 100 pixel block. Each block contains 10,000 eligible cells. The display saturates at 40%. The percentage in panel (b) uses every eligible cell, including those hidden by the cartographic annotations, before any display clipping.

areas.csv supplies the panel (b) totals for the US window and two successive comparisons of an eligible 2020 Brazilian strip. Each bar is the fraction of candidate locations among eligible locations in that pair. Candidate status indicates disagreement between releases. It does not establish that the old or revised class is wrong. The two Brazilian comparisons share a window and the middle release.
