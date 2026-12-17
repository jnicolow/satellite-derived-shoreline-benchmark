# Satellite-derived shoreline benchmark

Download public ground-truth shoreline surveys and Landsat / Sentinel-2 imagery
for **14 long-term monitoring sites**, then run the **20 spectral-index
threshold methods** and convert the resulting masks into transect intersections.

This repository is a simplified companion to the SDS Bench workflow: site
geometry is included, third-party survey archives are downloaded from the
original providers, and the processing stops at transect intersections.

![Fourteen benchmark sites](media/maps/gt_sites_overview.png)

*Fourteen long-term survey sites. Top: global locations. Bottom: optical insets
zoomed to the study transects.*

![Example shoreline extraction at Narrabeen](media/transect_profile_model_and_index_valuesaustralianarrabeen.png)

*Example at Narrabeen, Australia. Left: Sentinel-2 RGB with a cross-shore
transect and extracted shorelines. Right: spectral-index values and neural
network water probability sampled along that transect.*

## What is included

| Path | Contents |
| --- | --- |
| `data/siteinfo/<sitename>/` | AOI polygon, **all** transects, and the study's selected-transect list |
| `00_download_ground_truth.ipynb` | Instructions and code to download each provider's surveys and compute transect chainages |
| `01_download_satellite_imagery.ipynb` | Google Earth Engine download of Landsat 5/7/8/9 and Sentinel-2 |
| `02_spectral_index_masks.ipynb` | 5 indices × 4 thresholds = 20 land/water masks |
| `03_download_huggingface_weights.ipynb` | Trained neural-network weights (**under construction**) |
| `04_transect_intersections.ipynb` | Contour extraction and transect intersections |

Ground-truth survey files, satellite GeoTIFFs, prediction masks, and
intersection CSVs are **not** stored in git. Site polygons and transects are.

## Sites

The 14 sites are Narrabeen, Stockton Beach, Byron Bay, Mona Vale, Torrey Pines,
Imperial Beach, Cardiff-Solana, Duck, Truc Vert, Waikīkī, Cape Cod,
Perranporth, Slapton Sands, and Hasaki.

Each site folder in `data/siteinfo/` contains:

- `{sitename}_polygon.geojson` — imagery download AOI
- `{sitename}_transects.geojson` — full transect set
- `{sitename}_selectedtransects.txt` — transects used in the study

Notebook 04 intersects the **selected** transects by default. Pass
`selected_only=False` to run every transect in the GeoJSON.

## Ground-truth data

Surveys belong to the original monitoring programs. Notebook 00 lists the
download pages and converts each archive into

`data/ground_truth/<sitename>/<sitename>_transect_intersections.csv`

Duck (FRF THREDDS) and Hasaki (UMI-POCHI) can be downloaded from the notebook.
The other sites require a manual download from the provider.

## Satellite imagery

Notebook 01 uses Google Earth Engine. Most sites request imagery for the full
ground-truth monitoring span. Byron Bay, Mona Vale, and Stockton Beach have
sparse surveys, so imagery is downloaded for a year centered on each
measurement. Requests are chunked to 150 days.

Authenticate Earth Engine once (`earthengine authenticate` or the notebook
prompt), then run the download cells.

## Spectral-index methods

Five water indices — NDWI, MNDWI, AWEI nsh, AWEI sh, and SCoWI — are each
thresholded with Otsu, weighted peaks, local-minimum, and minimum shoreline
variability. That is the 20-method spectral benchmark.

## Neural networks

Notebook 03 will download the trained model weights from Hugging Face.
That release is still under construction. Spectral-index masks can already be
intersected with the site transects in notebook 04.

## Setup

```bash
pip install -r requirements.txt
```

GDAL / rasterio and a working Earth Engine install are required for imagery
download. Run notebooks from the repository root.

## Workflow

1. `00_download_ground_truth.ipynb`
2. `01_download_satellite_imagery.ipynb`
3. `02_spectral_index_masks.ipynb`
4. `04_transect_intersections.ipynb`
5. `03_download_huggingface_weights.ipynb` when the model release is ready

## License

Code in this repository is released under the Apache License 2.0. The vendored
`geedownload` package is MIT-licensed (see `geedownload` sources). Survey data
remain under the original providers' terms.
