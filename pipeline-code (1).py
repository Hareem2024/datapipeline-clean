"""Simple script to run the DelayPilot data pipeline using the main pipeline module."""

from typing import Dict

from pipeline import DelayPilotPipeline, default_config


if __name__ == "__main__":
    config: Dict = default_config()
    pipeline = DelayPilotPipeline(config)
    pipeline.run_historical_pipeline()


# =====================================================================
# STAGE 2: DATA CLEANING
# =====================================================================

class DataCleaning:
    """Handles data cleaning and validation"""
    
    @staticmethod
    def remove_duplicates(df: pd.DataFrame, subset: List[str]) -> pd.DataFrame:
        """Remove duplicate records"""
        before = len(df)
        df = df.drop_duplicates(subset=subset, keep='first')
        after = len(df)
        logger.info(f"Removed {before - after} duplicate records")
        return df
    
    @staticmethod
    def handle_missing_values(df: pd.DataFrame, strategy: Dict) -> pd.DataFrame:
        """Handle missing values based on strategy"""
        for col, method in strategy.items():
            if col not in df.columns:
                continue
                
            if method == 'drop':
                df = df.dropna(subset=[col])
            elif method == 'forward_fill':
                df[col] = df[col].fillna(method='ffill')
            elif method == 'mean':
                df[col] = df[col].fillna(df[col].mean())
            elif method == 'median':
                df[col] = df[col].fillna(df[col].median())
            elif method == 'mode':
                df[col] = df[col].fillna(df[col].mode()[0])
            elif isinstance(method, (int, float, str)):
                df[col] = df[col].fillna(method)
        
        logger.info(f"Handled missing values")
        return df
    
    @staticmethod
    def validate_datetime(df: pd.DataFrame, date_columns: List[str]) -> pd.DataFrame:
        """Validate and convert datetime columns"""
        for col in date_columns:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')
                invalid = df[col].isna().sum()
                if invalid > 0:
                    logger.warning(f"{invalid} invalid dates in {col}")
        return df
    
    @staticmethod
    def standardize_airport_codes(df: pd.DataFrame) -> pd.DataFrame:
        """Standardize airport codes to IATA format"""
        airport_cols = ['origin_airport', 'destination_airport', 'airport_code']
        
        for col in airport_cols:
            if col in df.columns:
                df[col] = df[col].str.upper().str.strip()
                # Validate IATA codes (3 letters)
                df = df[df[col].str.match(r'^[A-Z]{3}$', na=False)]
        
        return df
    
    @staticmethod
    def clean_flight_data(df: pd.DataFrame) -> pd.DataFrame:
        """Complete cleaning pipeline for flight data"""
        
        # Remove duplicates
        df = DataCleaning.remove_duplicates(
            df, 
            subset=['flight_number', 'scheduled_departure_time']
        )
        
        # Handle missing values
        missing_strategy = {
            'flight_number': 'drop',
            'origin_airport': 'drop',
            'destination_airport': 'drop',
            'scheduled_departure_time': 'drop',
            'actual_departure_time': 'forward_fill',
            'delay_minutes': 0,
            'airline': 'UNKNOWN'
        }
        df = DataCleaning.handle_missing_values(df, missing_strategy)
        
        # Validate datetime columns
        df = DataCleaning.validate_datetime(
            df, 
            ['scheduled_departure_time', 'actual_departure_time',
             'scheduled_arrival_time', 'actual_arrival_time']
        )
        
        # Standardize airport codes
        df = DataCleaning.standardize_airport_codes(df)
        
        # Remove outliers (delays > 24 hours likely errors)
        df = df[df['delay_minutes'].between(-60, 1440)]
        
        logger.info(f"Cleaned flight data: {len(df)} valid records")
        return df


# =====================================================================
# STAGE 3: DATA STORAGE (Snowflake)
# =====================================================================

class SnowflakeStorage:
    """Handles data storage in Snowflake"""
    
    def __init__(self, connection_params: Dict):
        self.connection_params = connection_params
    
    def get_connection(self):
        """Create Snowflake connection"""
        return connect(**self.connection_params)
    
    def store_dataframe(self, df: pd.DataFrame, table_name: str, 
                       database: str, schema: str):
        """Store DataFrame in Snowflake table"""
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            
            # Create table if not exists (simplified)
            cursor.execute(f"USE DATABASE {database}")
            cursor.execute(f"USE SCHEMA {schema}")
            
            # Write data using pandas to_sql equivalent
            # In practice, use snowflake.connector.pandas_tools.write_pandas
            from snowflake.connector.pandas_tools import write_pandas
            
            success, nchunks, nrows, _ = write_pandas(
                conn, df, table_name, auto_create_table=True
            )
            
            logger.info(f"Stored {nrows} rows in {table_name}")
            cursor.close()
            conn.close()
            
        except Exception as e:
            logger.error(f"Error storing data: {str(e)}")
            raise


# =====================================================================
# STAGE 4: DATA ANALYSIS
# =====================================================================

class DataAnalysis:
    """Performs exploratory data analysis"""
    
    @staticmethod
    def generate_statistics(df: pd.DataFrame) -> Dict:
        """Generate statistical summary"""
        stats = {
            'total_flights': len(df),
            'delayed_flights': len(df[df['delay_minutes'] > 0]),
            'avg_delay': df[df['delay_minutes'] > 0]['delay_minutes'].mean(),
            'max_delay': df['delay_minutes'].max(),
            'delay_rate': len(df[df['delay_minutes'] > 0]) / len(df) * 100
        }
        return stats
    
    @staticmethod
    def analyze_delay_patterns(df: pd.DataFrame) -> pd.DataFrame:
        """Analyze delay patterns by time"""
        df['hour'] = df['scheduled_departure_time'].dt.hour
        df['day_of_week'] = df['scheduled_departure_time'].dt.dayofweek
        df['month'] = df['scheduled_departure_time'].dt.month
        
        hourly_delays = df.groupby('hour')['delay_minutes'].agg(['mean', 'count'])
        return hourly_delays
    
    @staticmethod
    def identify_outliers(df: pd.DataFrame, column: str) -> pd.DataFrame:
        """Identify outliers using IQR method"""
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
        logger.info(f"Found {len(outliers)} outliers in {column}")
        return outliers


# =====================================================================
# STAGE 5: FEATURE ENGINEERING
# =====================================================================

class FeatureEngineering:
    """Creates ML-ready features from cleaned data"""
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
    
    def create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create time-based features"""
        df = df.copy()
        
        # Extract temporal components
        df['departure_hour'] = df['scheduled_departure_time'].dt.hour
        df['departure_day'] = df['scheduled_departure_time'].dt.day
        df['departure_month'] = df['scheduled_departure_time'].dt.month
        df['departure_dayofweek'] = df['scheduled_departure_time'].dt.dayofweek
        df['departure_quarter'] = df['scheduled_departure_time'].dt.quarter
        
        # Create cyclical features for hour
        df['hour_sin'] = np.sin(2 * np.pi * df['departure_hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['departure_hour'] / 24)
        
        # Create cyclical features for day of week
        df['day_sin'] = np.sin(2 * np.pi * df['departure_dayofweek'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['departure_dayofweek'] / 7)
        
        # Weekend indicator
        df['is_weekend'] = df['departure_dayofweek'].isin([5, 6]).astype(int)
        
        # Peak hour indicator (7-9 AM, 5-7 PM)
        df['is_peak_hour'] = df['departure_hour'].isin([7, 8, 9, 17, 18, 19]).astype(int)
        
        # Season
        df['season'] = df['departure_month'].apply(self._get_season)
        
        logger.info("Created temporal features")
        return df
    
    @staticmethod
    def _get_season(month: int) -> str:
        """Map month to season"""
        if month in [12, 1, 2]:
            return 'winter'
        elif month in [3, 4, 5]:
            return 'spring'
        elif month in [6, 7, 8]:
            return 'summer'
        else:
            return 'autumn'
    
    def create_delay_history_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create delay history features"""
        df = df.copy()
        df = df.sort_values('scheduled_departure_time')
        
        # Rolling average delay by airline
        df['airline_avg_delay_7d'] = df.groupby('airline')['delay_minutes'].transform(
            lambda x: x.rolling(window=7, min_periods=1).mean()
        )
        
        # Rolling average delay by route
        df['route'] = df['origin_airport'] + '-' + df['destination_airport']
        df['route_avg_delay_7d'] = df.groupby('route')['delay_minutes'].transform(
            lambda x: x.rolling(window=7, min_periods=1).mean()
        )
        
        # Previous flight delay (lag feature)
        df['prev_flight_delay'] = df.groupby('airline')['delay_minutes'].shift(1).fillna(0)
        
        logger.info("Created delay history features")
        return df
    
    def create_operational_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create operational metrics"""
        df = df.copy()
        
        # Flight duration (scheduled)
        df['scheduled_duration_minutes'] = (
            df['scheduled_arrival_time'] - df['scheduled_departure_time']
        ).dt.total_seconds() / 60
        
        # Turnaround time (if previous flight available)
        df = df.sort_values(['aircraft_id', 'scheduled_departure_time'])
        df['turnaround_time'] = df.groupby('aircraft_id')['scheduled_departure_time'].diff().dt.total_seconds() / 60
        df['turnaround_time'] = df['turnaround_time'].fillna(df['turnaround_time'].median())
        
        # Distance (if available, otherwise calculate from coordinates)
        if 'distance_km' not in df.columns:
            df['distance_km'] = self._calculate_distance(df)
        
        logger.info("Created operational features")
        return df
    
    @staticmethod
    def _calculate_distance(df: pd.DataFrame) -> pd.Series:
        """Calculate approximate distance (placeholder)"""
        # In production, use actual airport coordinates
        return np.random.uniform(200, 3000, len(df))
    
    def encode_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode categorical variables"""
        df = df.copy()
        
        categorical_cols = ['airline', 'origin_airport', 'destination_airport', 
                          'aircraft_type', 'season']
        
        for col in categorical_cols:
            if col in df.columns:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    df[f'{col}_encoded'] = self.label_encoders[col].fit_transform(df[col].astype(str))
                else:
                    df[f'{col}_encoded'] = self.label_encoders[col].transform(df[col].astype(str))
        
        logger.info("Encoded categorical features")
        return df
    
    def create_weather_features(self, df: pd.DataFrame, weather_df: pd.DataFrame) -> pd.DataFrame:
        """Merge and create weather-related features"""
        df = df.copy()
        
        # Merge weather data on date and airport
        df['date'] = df['scheduled_departure_time'].dt.date
        weather_df['date'] = pd.to_datetime(weather_df['date']).dt.date
        
        df = df.merge(
            weather_df[['date', 'airport_code', 'temperature', 'humidity', 
                       'visibility', 'wind_speed', 'weather_condition']],
            left_on=['date', 'origin_airport'],
            right_on=['date', 'airport_code'],
            how='left'
        )
        
        # Encode weather conditions
        weather_mapping = {
            'Clear': 0, 'Cloudy': 1, 'Rain': 2, 
            'Fog': 3, 'Snow': 4, 'Thunderstorm': 5
        }
        df['weather_encoded'] = df['weather_condition'].map(weather_mapping).fillna(0)
        
        # Create weather severity indicator
        df['severe_weather'] = df['weather_condition'].isin(['Fog', 'Snow', 'Thunderstorm']).astype(int)
        
        logger.info("Created weather features")
        return df
    
    def create_congestion_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create airport congestion metrics"""
        df = df.copy()
        
        # Count flights in same hour at origin airport
        df['origin_hourly_traffic'] = df.groupby(
            ['origin_airport', df['scheduled_departure_time'].dt.floor('H')]
        )['flight_number'].transform('count')
        
        # Count flights in same hour at destination airport
        df['dest_hourly_traffic'] = df.groupby(
            ['destination_airport', df['scheduled_arrival_time'].dt.floor('H')]
        )['flight_number'].transform('count')
        
        logger.info("Created congestion features")
        return df
    
    def create_all_features(self, df: pd.DataFrame, weather_df: pd.DataFrame = None) -> pd.DataFrame:
        """Create all features in sequence"""
        df = self.create_temporal_features(df)
        df = self.create_delay_history_features(df)
        df = self.create_operational_features(df)
        df = self.create_congestion_features(df)
        
        if weather_df is not None:
            df = self.create_weather_features(df, weather_df)
        
        df = self.encode_categorical_features(df)
        
        return df
    
    def prepare_model_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare final dataset for model training"""
        
        # Define feature columns
        feature_cols = [
            'departure_hour', 'departure_dayofweek', 'departure_month',
            'hour_sin', 'hour_cos', 'day_sin', 'day_cos',
            'is_weekend', 'is_peak_hour', 'season_encoded',
            'airline_encoded', 'origin_airport_encoded', 'destination_airport_encoded',
            'airline_avg_delay_7d', 'route_avg_delay_7d', 'prev_flight_delay',
            'scheduled_duration_minutes', 'turnaround_time', 'distance_km',
            'origin_hourly_traffic', 'dest_hourly_traffic',
            'temperature', 'humidity', 'visibility', 'wind_speed', 
            'weather_encoded', 'severe_weather'
        ]
        
        # Filter available columns
        available_cols = [col for col in feature_cols if col in df.columns]
        
        X = df[available_cols]
        y = df['delay_minutes']  # Target variable
        
        # Handle any remaining missing values
        X = X.fillna(X.median())
        
        logger.info(f"Prepared {len(X)} samples with {len(available_cols)} features")
        return X, y


# =====================================================================
# STAGE 6: API INTEGRATION FOR REAL-TIME DATA
# =====================================================================

class RealTimeDataAPI:
    """Handles real-time data fetching from APIs"""
    
    def __init__(self, api_keys: Dict):
        self.weather_api_key = api_keys.get('weather')
        self.flight_api_key = api_keys.get('flight')
    
    def fetch_weather_data(self, airport_code: str) -> Dict:
        """Fetch current weather from OpenWeatherMap"""
        # Munich Airport coordinates
        airports = {
            'MUC': {'lat': 48.3538, 'lon': 11.7861},
            # Add other airports as needed
        }
        
        if airport_code not in airports:
            return {}
        
        coords = airports[airport_code]
        url = f"https://api.openweathermap.org/data/2.5/weather"
        params = {
            'lat': coords['lat'],
            'lon': coords['lon'],
            'appid': self.weather_api_key,
            'units': 'metric'
        }
        
        try:
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            return {
                'temperature': data['main']['temp'],
                'humidity': data['main']['humidity'],
                'visibility': data.get('visibility', 10000) / 1000,  # Convert to km
                'wind_speed': data['wind']['speed'],
                'weather_condition': data['weather'][0]['main']
            }
        except Exception as e:
            logger.error(f"Error fetching weather: {str(e)}")
            return {}
    
    def fetch_flight_status(self, flight_number: str, date: str) -> Dict:
        """Fetch live flight status (placeholder for actual API)"""
        # In production, integrate with aviation APIs like FlightAware, AviationStack
        return {
            'flight_number': flight_number,
            'status': 'scheduled',
            'scheduled_departure': datetime.now(),
            'estimated_departure': datetime.now() + timedelta(minutes=15),
            'gate': 'A12',
            'terminal': '2'
        }
    
    def prepare_realtime_features(self, flight_data: Dict, 
                                  feature_engineer: FeatureEngineering) -> pd.DataFrame:
        """Prepare features from real-time data for prediction"""
        
        # Convert to DataFrame
        df = pd.DataFrame([flight_data])
        
        # Apply same feature engineering
        weather_data = self.fetch_weather_data(flight_data['origin_airport'])
        if weather_data:
            for key, value in weather_data.items():
                df[key] = value
        
        # Apply feature engineering
        df = feature_engineer.create_all_features(df)
        X, _ = feature_engineer.prepare_model_data(df)
        
        return X


# =====================================================================
# MAIN PIPELINE ORCHESTRATOR
# =====================================================================

class DelayPilotPipeline:
    """Main pipeline orchestrator"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.ingestion = DataIngestion(config['data_directory'])
        self.storage = SnowflakeStorage(config['snowflake'])
        self.feature_engineer = FeatureEngineering()
        self.api_client = RealTimeDataAPI(config['api_keys'])
    
    def run_historical_pipeline(self):
        """Run complete pipeline on historical data"""
        logger.info("Starting historical data pipeline...")
        
        # Stage 1: Ingestion
        flights_df = self.ingestion.load_historical_flights()
        weather_df = self.ingestion.load_weather_data()
        
        # Stage 2: Cleaning
        flights_df = DataCleaning.clean_flight_data(flights_df)
        
        # Stage 3: Storage (Raw)
        self.storage.store_dataframe(
            flights_df, 'raw_flights', 
            self.config['snowflake']['database'], 
            'raw_data'
        )
        
        # Stage 4: Analysis
        stats = DataAnalysis.generate_statistics(flights_df)
        logger.info(f"Analysis results: {stats}")
        
        # Stage 5: Feature Engineering
        flights_df = self.feature_engineer.create_all_features(flights_df, weather_df)
        X, y = self.feature_engineer.prepare_model_data(flights_df)
        
        # Store feature matrix
        feature_df = X.copy()
        feature_df['delay_minutes'] = y
        self.storage.store_dataframe(
            feature_df, 'model_features',
            self.config['snowflake']['database'],
            'ml_data'
        )
        
        logger.info("Historical pipeline completed successfully")
        return X, y
    
    def prepare_realtime_prediction(self, flight_data: Dict) -> pd.DataFrame:
        """Prepare real-time data for prediction"""
        return self.api_client.prepare_realtime_features(
            flight_data, 
            self.feature_engineer
        )


# =====================================================================
# EXAMPLE USAGE
# =====================================================================

if __name__ == "__main__":
    
    # Configuration
    config = {
        'data_directory': './data',
        'snowflake': {
            'user': 'your_user',
            'password': 'your_password',
            'account': 'your_account',
            'warehouse': 'COMPUTE_WH',
            'database': 'DELAYPILOT_DB',
            'schema': 'PUBLIC'
        },
        'api_keys': {
            'weather': 'your_openweather_key',
            'flight': 'your_flight_api_key'
        }
    }
    
    # Initialize pipeline
    pipeline = DelayPilotPipeline(config)
    
    # Run historical data processing
    X, y = pipeline.run_historical_pipeline()
    
    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Target variable shape: {y.shape}")
    print(f"\nFeature columns:\n{X.columns.tolist()}")
    print(f"\nData ready for model training!")
    
    # Example: Prepare real-time prediction
    realtime_flight = {
        'flight_number': 'LH123',
        'airline': 'Lufthansa',
        'origin_airport': 'MUC',
        'destination_airport': 'FRA',
        'scheduled_departure_time': datetime.now() + timedelta(hours=2),
        'scheduled_arrival_time': datetime.now() + timedelta(hours=3),
        'aircraft_type': 'A320'
    }
    
    X_realtime = pipeline.prepare_realtime_prediction(realtime_flight)
    print(f"\nReal-time feature vector ready for prediction: {X_realtime.shape}")