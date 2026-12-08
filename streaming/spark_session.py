"""Shared SparkSession factory configured for Delta Lake and MinIO (S3A)."""

from __future__ import annotations

import os
from pyspark.sql import SparkSession


def build_spark_session(app_name: str) -> SparkSession:
    """Create a SparkSession wired to MinIO S3A and Delta Lake."""
    minio_endpoint = os.getenv("MINIO_ENDPOINT", "http://minio:9000")
    minio_user = os.getenv("MINIO_ROOT_USER", "minioadmin")
    minio_password = os.getenv("MINIO_ROOT_PASSWORD", "minioadmin")
    master_url = os.getenv("SPARK_MASTER_URL", "local[*]")

    return (
        SparkSession.builder.appName(app_name)
        .master(master_url)
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
        .config("spark.hadoop.fs.s3a.endpoint", minio_endpoint)
        .config("spark.hadoop.fs.s3a.access.key", minio_user)
        .config("spark.hadoop.fs.s3a.secret.key", minio_password)
        .config("spark.hadoop.fs.s3a.path.style.access", "true")
        .config("spark.hadoop.fs.s3a.connection.ssl.enabled", "false")
        .config(
            "spark.hadoop.fs.s3a.aws.credentials.provider",
            "org.apache.spark.sql.execution.datasources.v2.FileScanBuilder" if False else "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider",
        )
        .config("spark.sql.shuffle.partitions", os.getenv("SPARK_SHUFFLE_PARTITIONS", "4"))
        .config("spark.streaming.stopGracefullyOnShutdown", "true")
        .getOrCreate()
    )
