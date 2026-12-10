"""Unified Apache SparkSession factory for local and cluster execution."""

from __future__ import annotations

from typing import Mapping

from pyspark.sql import SparkSession


def build_spark_session(
    app_name: str = "lerobot-spark-curator",
    master: str = "local[*]",
    driver_memory: str = "8g",
    shuffle_partitions: int = 16,
    ui_port: int = 4040,
    log_level: str = "WARN",
    extra_configs: Mapping[str, str] | None = None,
) -> SparkSession:
    """Create and configure a SparkSession with consistent Arrow, Parquet, and UI settings."""
    builder = (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.ui.port", str(ui_port))
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.parquet.mergeSchema", "false")
        .config("spark.sql.adaptive.enabled", "true")
    )

    if extra_configs:
        for key, value in extra_configs.items():
            builder = builder.config(key, str(value))

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel(log_level)
    return spark
