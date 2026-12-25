# CHW-HR Bangladesh Analysis

This repository contains the analysis code for the manuscript investigating **consecutive heatwave–heavy rainfall (CHW-HR) events** in Bangladesh during the pre-monsoon season (**March–May, 1991–2024**), submitted to **PLOS ONE**.

## Overview

This study uses **Bangladesh Meteorological Department (BMD)** station observations from **32 meteorological stations** together with **ERA5** reanalysis data to investigate the spatial and temporal characteristics of **consecutive heatwave–heavy rainfall (CHW-HR) events** and their associated atmospheric mechanisms.

### Event definitions

The following thresholds are used consistently throughout the analysis:

- **Heatwave (HW):** Daily maximum temperature ≥ **36°C** for **at least 3 consecutive days**
- **Heavy rainfall (HR):** Daily rainfall ≥ **44 mm**
- **Transition window:** Heavy rainfall occurring within **7 days** after the end of a heatwave



## Data availability

- **BMD station data (1991–2024)** and processed **CHW-HR event datasets** are archived on **Zenodo**:  
  https://doi.org/10.5281/zenodo.21159011

- **ERA5** reanalysis data (CAPE, CIN, VIMD, TCRW, T2M, moisture flux, relative humidity, and evaporation) are publicly available from the **Copernicus Climate Data Store (CDS)**:  
  https://cds.climate.copernicus.eu/

- **Base map data:** Natural Earth (Public Domain, CC0):  
  https://www.naturalearthdata.com/



## Requirements

Required Python packages:

- pandas
- numpy
- scipy
- statsmodels
- matplotlib
- seaborn
- geopandas
- xarray
- cfgrib
- adjustText
- Pillow

**Optional** (for GPU-accelerated bootstrap in `era5_spatial_composite.py`):

- jax
- jaxlib

Install the required packages using:

pip install pandas numpy scipy statsmodels matplotlib seaborn geopandas xarray cfgrib adjustText Pillow



## How to reproduce the analysis

1. Update the file path variables (`DATA_CSV`, `NE_SHP`, and/or `OUT_DIR`) near the beginning of each script to match your local data and output directories.
2. The scripts were originally developed and tested in **Google Colab** with data stored on **Google Drive**, but they also run as standalone Python scripts using local file paths.
3. Each script is self-contained and can be executed independently.
4. Output figures are automatically saved in both **PNG** and **TIFF (LZW-compressed)** formats at publication-quality resolution.



## Citation

If you use this repository, please cite the associated manuscript.

- Citation information will be added after publication.



## Contact

For questions, suggestions, or collaboration, please contact the corresponding author via email:

**Email:** <a href="mailto:amir-1-2020417022@met.du.ac.bd">amir-1-2020417022@met.du.ac.bd</a><br>
<a href="mailto:amirhossain.met@gmail.com">amirhossain.met@gmail.com</a><br>
<a href="mailto:sumiaakter.met@gmail.com">sumiaakter.met@gmail.com</a><br>
<a href="mailto:sumia-1-2020617020@met.du.ac.bd">sumia-1-2020617020@met.du.ac.bd</a><br>
<a href="mailto:fatima.geoenv@du.ac.bd">fatima.geoenv@du.ac.bd</a>
           
