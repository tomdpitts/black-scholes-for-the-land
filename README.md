# Black–Scholes for the Land

Code, data and [appendix](appendix.pdf) for *Black–Scholes for the Land: Modelling Weather-Adjusted Rangeland Response as an Invertible Transition-Density World Model* (Pitts, Luo, Shi, Liang and Wang).

The model predicts how rangeland greenness responds to weather. Inverted on satellite observations, it separates the effect of the weather from the land's own response.

## Reproduce the paper

You need Python 3.10 or later and Git 2.29 or later. The data and fitted models are included, so there is nothing else to download and no GPU is needed.

```bash
git clone https://github.com/tomdpitts/black-scholes-for-the-land.git
cd black-scholes-for-the-land
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python reproduce.py
```

This takes about 3 minutes on a laptop and ends with:

```
115 of 115 numbers agree with the paper. Figures and the full comparison are in results/
```

`results/comparison.md` lists each number beside the one printed in the paper. A number agrees if it is within one unit of the last printed digit.

| In the paper | Function in `analysis.py` |
|---|---|
| Table 1, Figures 2 and A1: the 2022 drought | `drought` |
| Figure 3, Table A1: forecast skill | `skill` |
| Figure 4: implied residual surface | `surface` |
| Figure 5, Tables A4 and A5: sensitivities | `sensitivities` |
| Table A2: weather left in the residual | `season_residuals` |
| Table A3: the Greeks' approximation | `taylor` |

Not reproduced: the model diagram (Figure 1), the location map (Figure A2), and the parameter and time rows of Table 1.

## Run it from scratch

`reproduce.py` uses saved results for the slow steps. Each can be rerun, and overwrites the saved version.

| Step | Command | Time |
|---|---|---|
| Fit the models | `python train.py` (or one, e.g. `python train.py M4`) | M2, M3 and M4 have five fits each. One fit takes about 80 minutes on a laptop, or 2.5 minutes on an H100 |
| Gradient-boosted trees | `pip install scikit-learn==1.7.2`<br>`python baselines/gbt.py` | 1 hour on a laptop |
| Chronos-2 | `pip install chronos-forecasting==2.3.2`<br>`python baselines/chronos2.py skill drought sens` | 45 minutes on an H100 |
| Rebuild the data | `pip install rasterio pystac-client planetary-computer requests`<br>`python download.py` | Several hours |

To fit on an NVIDIA GPU, first run `pip install "jax[cuda12]"`. Refitted models differ slightly from the saved ones, by about half a point of skill. The trees need exactly this scikit-learn version (Python 3.10 to 3.14): newer ones shift their skill by about a point.

## Files

| | |
|---|---|
| `data.py` | Study area, train and test years, and the model-ready arrays |
| `model.py` | The model (M0 to M4), its fit and its scores |
| `analysis.py`, `figures.py` | Every result and figure |
| `data/` | Raw inputs for the two 45 km boxes in Laikipia, Kenya, 2002–2025 |
| `weights/` | Fitted models |
| `baselines/` | Gradient-boosted trees and Chronos-2, with their saved results |

## Data sources

- Greenness: MODIS MOD13Q1 v061 (NASA LP DAAC), via Microsoft Planetary Computer
- Rain: CHIRPS v2 (Climate Hazards Center, UC Santa Barbara)
- Evaporative demand: ERA5 (Copernicus Climate Change Service), via [Open-Meteo](https://open-meteo.com), CC BY 4.0
- Terrain: Copernicus DEM GLO-30, © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA, all rights reserved
