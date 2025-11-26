import logging
from typing import Dict

import pandas as pd
from snowflake.connector import connect
from snowflake.connector.pandas_tools import write_pandas


logger = logging.getLogger(__name__)


class SnowflakeStorage:
    """Handles data storage in Snowflake."""

    def __init__(self, connection_params: Dict):
        self.connection_params = connection_params

    def get_connection(self):
        """Create a Snowflake connection."""
        return connect(**self.connection_params)

    def store_dataframe(
        self,
        df: pd.DataFrame,
        table_name: str,
        database: str,
        schema: str,
    ) -> None:
        """Store a DataFrame in a Snowflake table."""
        try:
            conn = self.get_connection()
            cursor = conn.cursor()

            cursor.execute(f"USE DATABASE {database}")
            cursor.execute(f"USE SCHEMA {schema}")

            success, nchunks, nrows, _ = write_pandas(
                conn,
                df,
                table_name,
                auto_create_table=True,
            )

            logger.info(
                "Stored %d rows in %s (success=%s, chunks=%d)",
                nrows,
                table_name,
                success,
                nchunks,
            )
            cursor.close()
            conn.close()
        except Exception as exc:
            logger.error("Error storing data in Snowflake: %s", exc)
            raise


