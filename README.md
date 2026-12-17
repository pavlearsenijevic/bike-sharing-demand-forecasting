# Predviđanje potražnje za iznajmljivanjem bicikala primenom algoritama mašinskog učenja

Kod uz diplomski rad (FON, Informacioni sistemi i tehnologije).

## Skup podataka
Bike Sharing Dataset (satni podaci, Capital Bikeshare, Vašington, 2011–2012),
UCI Machine Learning Repository, licenca CC BY 4.0.

Fanaee-T, H. (2013). Bike Sharing [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5W894

## Struktura
- `data/` – ulazni podaci (`hour.csv`); `data/processed/` se generiše pokretanjem sveske 02
- `notebooks/` – Jupyter sveske
- `src/` – zajednički kod (učitavanje, vremenska podela, metrike, izgradnja obeležja i modela)
- `results/` – tabele rezultata

## Redosled pokretanja
Sveske se pokreću redom, iz foldera `notebooks/`:
1. `01_data_analysis.ipynb` – analiza skupa podataka
2. `02_feature_engineering.ipynb` – tretman rupa i konstrukcija obeležja; pravi `data/processed/hour_features.csv`
3. `03_split_and_baselines.ipynb` – vremenska podela i baseline modeli; pravi `results/baselines.csv`
4. `04_tree_models.ipynb` – Random Forest i XGBoost, podešavanje vremenskom unakrsnom validacijom; pišu `results/models.csv` i `results/hyperparameters.json`
5. `05_mlp.ipynb` – MLP (skaliranje, ciklična obeležja, vremenska unakrsna validacija, 5 seed-ova); upisuje rezultate u `results/models.csv`
6. `06_comparative_analysis.ipynb` – stabilnost na više seed-ova, analiza grešaka, važnost obeležja, ablacija i provera osetljivosti; piše u `results/`

## Instalacija
`pip install -r requirements.txt` (Python 3.13.7)

## Status
U izradi. Sledeći korak: modeli (XGBoost, Random Forest, MLP).