# HVI Dashboard — Urban Heat Vulnerability Intelligence

A world-class Streamlit dashboard for mapping, computing, and visualizing the **Heat Vulnerability Index (HVI)** across urban regions using satellite-derived data from Chandigarh, India.

## Features
- 11 interactive pages including Geospatial Map, Digital Twin, Scenario Simulator, AI Explainability, Challenge Mode
- 166,205 grid cell analysis with 6 environmental features
- Real-time policy simulation and NSGA-II optimization
- HeatBot AI assistant, Live Satellite Validation, 30-Year Future Projections

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Cloud
1. Push to GitHub
2. Go to share.streamlit.io
3. Select this repo, branch `main`, file `app.py`
4. Click Deploy

## Data
- `data/Chandigarh_Final_ML_Dataset_V2.csv` — 166,205 rows of satellite + GIS data
- Columns: Longitude, Latitude, LST_Celsius, NDVI, NDBI, Distance_to_Water_Meters, Has_Building, Has_Road
