## SeismoVision: Earthquake Prediction (Streamlit App)

An interactive Streamlit application for exploring an earthquake dataset, training multiple ML models, comparing their performance (with and without pipelines), and making interactive predictions of earthquake Magnitude.

### Features
- Load bundled dataset (`Earthquake_data.csv`) or upload your own CSV with the same columns
- EDA: preview, dtypes, missing values, and descriptive statistics
- Model training and evaluation for four regressors:
  - Linear Regression
  - Decision Tree Regressor
  - Random Forest Regressor
  - Support Vector Regressor (SVR)
- Compare non-pipeline vs pipeline results (with `StandardScaler`)
- Interactive prediction form using the trained pipeline models

### Project Files
- `app.py`: Streamlit application
- `Earthquake_data.csv`: dataset expected by the app
- `Earthquake.pic.jpg`: illustration used in the original notebook (optional)
- `Earthquake Prediction.ipynb`: original exploratory notebook
- `requirements.txt`: Python dependencies

### Expected Columns
The dataset must include these columns:
`Latitude, Longitude, Depth_km, Significance_Index, Azimuthal_Gap, RMS_Amplitude, Num_Stations, Min_Distance, Tsunami_Flag, Magnitude, year, month, day, hour`

### Setup
1. Create and activate a virtual environment (recommended):

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the Streamlit app:

```bash
streamlit run app.py
```

4. Open the app in your browser (Streamlit will show a local URL).

### Usage Notes
- By default, the app loads `Earthquake_data.csv` from the same directory. Use the sidebar to upload a CSV to try your own data, but ensure the columns match the expected schema.
- The app drops duplicate rows before training, mirroring the notebook.
- Pipeline models include `StandardScaler`; the interactive prediction uses the selected pipeline fitted on the full dataset for a better demo experience.

### Python Version
Python 3.10+ is recommended.

### License
For educational purposes.


