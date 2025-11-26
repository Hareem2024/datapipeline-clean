import logging
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


logger = logging.getLogger(__name__)


class FeatureEngineering:
    """Creates ML-ready features from cleaned flight and weather data."""

    def __init__(self):
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.scaler = StandardScaler()

    def create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create time-based features from scheduled departure time."""
        df = df.copy()

        df["departure_hour"] = df["scheduled_departure_time"].dt.hour
        df["departure_day"] = df["scheduled_departure_time"].dt.day
        df["departure_month"] = df["scheduled_departure_time"].dt.month
        df["departure_dayofweek"] = df["scheduled_departure_time"].dt.dayofweek
        df["departure_quarter"] = df["scheduled_departure_time"].dt.quarter

        df["hour_sin"] = np.sin(2 * np.pi * df["departure_hour"] / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df["departure_hour"] / 24)

        df["day_sin"] = np.sin(2 * np.pi * df["departure_dayofweek"] / 7)
        df["day_cos"] = np.cos(2 * np.pi * df["departure_dayofweek"] / 7)

        df["is_weekend"] = df["departure_dayofweek"].isin([5, 6]).astype(int)

        df["is_peak_hour"] = df["departure_hour"].isin(
            [7, 8, 9, 17, 18, 19],
        ).astype(int)

        df["season"] = df["departure_month"].apply(self._get_season)

        logger.info("Created temporal features")
        return df

    @staticmethod
    def _get_season(month: int) -> str:
        """Map month number to a simple season label."""
        if month in [12, 1, 2]:
            return "winter"
        if month in [3, 4, 5]:
            return "spring"
        if month in [6, 7, 8]:
            return "summer"
        return "autumn"

    def create_delay_history_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create rolling delay statistics by airline and route."""
        df = df.copy()
        df = df.sort_values("scheduled_departure_time")

        df["airline_avg_delay_7d"] = df.groupby("airline")["delay_minutes"].transform(
            lambda x: x.rolling(window=7, min_periods=1).mean(),
        )

        df["route"] = df["origin_airport"] + "-" + df["destination_airport"]
        df["route_avg_delay_7d"] = df.groupby("route")["delay_minutes"].transform(
            lambda x: x.rolling(window=7, min_periods=1).mean(),
        )

        df["prev_flight_delay"] = (
            df.groupby("airline")["delay_minutes"].shift(1).fillna(0)
        )

        logger.info("Created delay history features")
        return df

    def create_operational_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create operational metrics such as duration and turnaround time."""
        df = df.copy()

        df["scheduled_duration_minutes"] = (
            df["scheduled_arrival_time"] - df["scheduled_departure_time"]
        ).dt.total_seconds() / 60

        df = df.sort_values(["aircraft_id", "scheduled_departure_time"])
        df["turnaround_time"] = (
            df.groupby("aircraft_id")["scheduled_departure_time"]
            .diff()
            .dt.total_seconds()
            / 60
        )
        df["turnaround_time"] = df["turnaround_time"].fillna(
            df["turnaround_time"].median(),
        )

        if "distance_km" not in df.columns:
            df["distance_km"] = self._calculate_distance(df)

        logger.info("Created operational features")
        return df

    @staticmethod
    def _calculate_distance(df: pd.DataFrame) -> pd.Series:
        """Approximate distance between airports (placeholder implementation)."""
        return np.random.uniform(200, 3000, len(df))

    def encode_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Label-encode common categorical columns."""
        df = df.copy()

        categorical_cols = [
            "airline",
            "origin_airport",
            "destination_airport",
            "aircraft_type",
            "season",
        ]

        for col in categorical_cols:
            if col in df.columns:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    df[f"{col}_encoded"] = self.label_encoders[col].fit_transform(
                        df[col].astype(str),
                    )
                else:
                    df[f"{col}_encoded"] = self.label_encoders[col].transform(
                        df[col].astype(str),
                    )

        logger.info("Encoded categorical features")
        return df

    def create_weather_features(
        self,
        df: pd.DataFrame,
        weather_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Merge and create weather-related features."""
        df = df.copy()

        df["date"] = df["scheduled_departure_time"].dt.date
        weather_df["date"] = pd.to_datetime(weather_df["date"]).dt.date

        df = df.merge(
            weather_df[
                [
                    "date",
                    "airport_code",
                    "temperature",
                    "humidity",
                    "visibility",
                    "wind_speed",
                    "weather_condition",
                ]
            ],
            left_on=["date", "origin_airport"],
            right_on=["date", "airport_code"],
            how="left",
        )

        weather_mapping = {
            "Clear": 0,
            "Cloudy": 1,
            "Rain": 2,
            "Fog": 3,
            "Snow": 4,
            "Thunderstorm": 5,
        }
        df["weather_encoded"] = (
            df["weather_condition"].map(weather_mapping).fillna(0)
        )

        df["severe_weather"] = df["weather_condition"].isin(
            ["Fog", "Snow", "Thunderstorm"],
        ).astype(int)

        logger.info("Created weather features")
        return df

    def create_congestion_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create simple airport congestion metrics."""
        df = df.copy()

        df["origin_hourly_traffic"] = df.groupby(
            ["origin_airport", df["scheduled_departure_time"].dt.floor("H")],
        )["flight_number"].transform("count")

        df["dest_hourly_traffic"] = df.groupby(
            ["destination_airport", df["scheduled_arrival_time"].dt.floor("H")],
        )["flight_number"].transform("count")

        logger.info("Created congestion features")
        return df

    def create_all_features(
        self,
        df: pd.DataFrame,
        weather_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Run the full feature engineering pipeline."""
        df = self.create_temporal_features(df)
        df = self.create_delay_history_features(df)
        df = self.create_operational_features(df)
        df = self.create_congestion_features(df)

        if weather_df is not None:
            df = self.create_weather_features(df, weather_df)

        df = self.encode_categorical_features(df)
        return df

    def prepare_model_data(
        self,
        df: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare final dataset for model training."""
        feature_cols = [
            "departure_hour",
            "departure_dayofweek",
            "departure_month",
            "hour_sin",
            "hour_cos",
            "day_sin",
            "day_cos",
            "is_weekend",
            "is_peak_hour",
            "season_encoded",
            "airline_encoded",
            "origin_airport_encoded",
            "destination_airport_encoded",
            "airline_avg_delay_7d",
            "route_avg_delay_7d",
            "prev_flight_delay",
            "scheduled_duration_minutes",
            "turnaround_time",
            "distance_km",
            "origin_hourly_traffic",
            "dest_hourly_traffic",
            "temperature",
            "humidity",
            "visibility",
            "wind_speed",
            "weather_encoded",
            "severe_weather",
        ]

        available_cols = [col for col in feature_cols if col in df.columns]

        X = df[available_cols]
        y = df["delay_minutes"]

        X = X.fillna(X.median())

        logger.info("Prepared %d samples with %d features", len(X), len(available_cols))
        return X, y


