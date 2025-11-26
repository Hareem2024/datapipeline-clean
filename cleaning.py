import logging
from typing import Dict, List

import pandas as pd


logger = logging.getLogger(__name__)


class DataCleaning:
    """Handles data cleaning and validation."""

    @staticmethod
    def remove_duplicates(df: pd.DataFrame, subset: List[str]) -> pd.DataFrame:
        """Remove duplicate records based on a subset of columns."""
        before = len(df)
        df = df.drop_duplicates(subset=subset, keep="first")
        after = len(df)
        logger.info("Removed %d duplicate records", before - after)
        return df

    @staticmethod
    def handle_missing_values(df: pd.DataFrame, strategy: Dict) -> pd.DataFrame:
        """Handle missing values based on a per-column strategy."""
        for col, method in strategy.items():
            if col not in df.columns:
                continue

            if method == "drop":
                df = df.dropna(subset=[col])
            elif method == "forward_fill":
                df[col] = df[col].fillna(method="ffill")
            elif method == "mean":
                df[col] = df[col].fillna(df[col].mean())
            elif method == "median":
                df[col] = df[col].fillna(df[col].median())
            elif method == "mode":
                df[col] = df[col].fillna(df[col].mode()[0])
            elif isinstance(method, (int, float, str)):
                df[col] = df[col].fillna(method)

        logger.info("Handled missing values")
        return df

    @staticmethod
    def validate_datetime(df: pd.DataFrame, date_columns: List[str]) -> pd.DataFrame:
        """Validate and convert datetime columns."""
        for col in date_columns:
            if col in df.columns:
                df[col] = pd.to_datetime(col, errors="coerce")
                invalid = df[col].isna().sum()
                if invalid > 0:
                    logger.warning("%d invalid dates in %s", invalid, col)
        return df

    @staticmethod
    def standardize_airport_codes(df: pd.DataFrame) -> pd.DataFrame:
        """Standardize airport codes to IATA (3-letter) format."""
        airport_cols = ["origin_airport", "destination_airport", "airport_code"]

        for col in airport_cols:
            if col in df.columns:
                df[col] = df[col].str.upper().str.strip()
                df = df[df[col].str.match(r"^[A-Z]{3}$", na=False)]

        return df

    @staticmethod
    def clean_flight_data(df: pd.DataFrame) -> pd.DataFrame:
        """Complete cleaning pipeline for flight data."""
        df = DataCleaning.remove_duplicates(
            df,
            subset=["flight_number", "scheduled_departure_time"],
        )

        missing_strategy = {
            "flight_number": "drop",
            "origin_airport": "drop",
            "destination_airport": "drop",
            "scheduled_departure_time": "drop",
            "actual_departure_time": "forward_fill",
            "delay_minutes": 0,
            "airline": "UNKNOWN",
        }
        df = DataCleaning.handle_missing_values(df, missing_strategy)

        df = DataCleaning.validate_datetime(
            df,
            [
                "scheduled_departure_time",
                "actual_departure_time",
                "scheduled_arrival_time",
                "actual_arrival_time",
            ],
        )

        df = DataCleaning.standardize_airport_codes(df)

        df = df[df["delay_minutes"].between(-60, 1440)]

        logger.info("Cleaned flight data: %d valid records", len(df))
        return df


