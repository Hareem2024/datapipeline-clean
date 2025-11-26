## DelayPilot Data Pipeline

This project implements an end‑to‑end data pipeline for flight delay analysis and feature engineering.
The code is split into a few Python files for ingestion, cleaning, storage, analysis, feature engineering and real‑time data preparation.

### Project structure

- **`pipeline.py`**: main entry point and pipeline orchestration (`DelayPilotPipeline`)
- **`ingestion.py`**: `DataIngestion` – loading historical CSV data (flights, delays, weather)
- **`cleaning.py`**: `DataCleaning` – data validation, missing values, duplicates, airport code checks
- **`storage.py`**: `SnowflakeStorage` – helper for writing DataFrames into Snowflake tables
- **`analysis_module.py`**: `DataAnalysis` – simple statistics and exploratory summaries
- **`features.py`**: `FeatureEngineering` – all feature engineering logic for ML
- **`realtime_api.py`**: `RealTimeDataAPI` – basic real‑time API integration (weather + flight example)
- **`pipeline-code (1).py`**: small script that also runs the pipeline
- **`requirements.txt`**: Python dependencies

### Prerequisites

- **Python**: 3.9 or later recommended  
- **Snowflake account**: with a warehouse, database and schema you can write to  
- **API keys** (all configured through the `api_keys` section in `default_config()` inside `pipeline.py`):
  - **`weather` (OpenWeatherMap)**  
    - Used in `RealTimeDataAPI.fetch_weather_data` in `realtime_api.py`.  
    - Passed in via `config["api_keys"]["weather"]` when you create `DelayPilotPipeline`.  
    - This key lets the pipeline fetch **current weather** for an origin airport when preparing **real‑time features**.
  - **`flight` (optional, future flight‑status provider)**  
    - Wired through `config["api_keys"]["flight"]` into `RealTimeDataAPI` (see `__init__` in `realtime_api.py`).  
    - Currently only used in a simple `fetch_flight_status` example and not calling a real API yet.  
    - You can later plug this into any external provider when you build the prediction service.

### Installation

1. **Create and activate a virtual environment (recommended)**:

   ```bash
   cd "/Users/reem/Desktop/data pipeline"
   python -m venv .venv
   source .venv/bin/activate  # on Windows: .venv\Scripts\activate
   ```

2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

### Configuring the pipeline

The main configuration is defined in `default_config()` inside `pipeline.py`.  
Update the Snowflake and API settings to match your environment:

- **`data_directory`**: folder where your CSV files live (e.g. `./data`)
  - expected filenames (can be changed in `DataIngestion`):
    - `eurocontrol_flights.csv`
    - `eurocontrol_delays.csv` (if used)
    - `weather_history.csv`
- **`snowflake`** (used in `SnowflakeStorage` in `storage.py`):
  - `user`, `password`, `account`, `warehouse`, `database`, `schema`
  - these values are passed as `config["snowflake"]` into `SnowflakeStorage`, and then into `snowflake.connector.connect(...)`.
- **`api_keys`** (used in `RealTimeDataAPI` in `realtime_api.py`):
  - `weather`: your OpenWeatherMap API key  
    - required for `fetch_weather_data` to work when calling `prepare_realtime_prediction` from `DelayPilotPipeline`.
  - `flight`: optional key for future flight‑status API integration  
    - currently not used against a real service; you can connect it later to an external API if you want.

You can either:

- edit `default_config()` in `pipeline.py` directly, **or**
- import `DelayPilotPipeline` and `default_config` in another script, override the parts you need, and pass the final `config` into `DelayPilotPipeline(config)`.

### Running the historical pipeline

From the project root (`/Users/reem/Desktop/data pipeline`), run:

```bash
python pipeline.py
```

What this does:

- loads historical flight and weather data from `data_directory`
- cleans and validates the flight data
- writes a **raw** table (`raw_flights`) to Snowflake
- computes simple statistics and prints them to the log
- runs full feature engineering and prepares `X` (features) and `y` (target)
- writes an ML‑ready table (`model_features`) to Snowflake
- prints the resulting shapes and feature column names to the console

### Real‑time example

At the bottom of `pipeline.py` there is a small example that:

- creates a dummy `realtime_flight` dictionary
- uses `DelayPilotPipeline.prepare_realtime_prediction(...)`
- prints the shape of the real‑time feature matrix

Once you have a trained model, you can pass `X_realtime` into your model to predict the expected delay.

### Notes

- The **distance** calculation is currently very simple and can be improved later using real airport coordinates.
- Real‑time flight status is just a basic example and can be connected to a real aviation API in the future.

