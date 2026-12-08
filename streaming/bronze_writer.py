"""Bronze layer Structured Streaming job: Kafka (`raw.reddit`, `raw.market`, `dlq`) -> Delta on MinIO."""

from __future__ import annotations

import argparse
import logging
import os

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.streaming import StreamingQuery
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)

from streaming.spark_session import build_spark_session

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("bronze_writer")

REDDIT_SCHEMA = StructType(
    [
        StructField("id", StringType(), False),
        StructField("subreddit", StringType(), False),
        StructField("author_hash", StringType(), False),
        StructField("created_utc", DoubleType(), False),
        StructField("title", StringType(), True),
        StructField("body", StringType(), True),
        StructField("score", IntegerType(), True),
        StructField("num_comments", IntegerType(), True),
        StructField("type", StringType(), False),
        StructField("source", StringType(), True),
    ]
)

MARKET_SCHEMA = StructType(
    [
        StructField("ticker", StringType(), False),
        StructField("timestamp_utc", DoubleType(), False),
        StructField("price", DoubleType(), False),
        StructField("open", DoubleType(), True),
        StructField("high", DoubleType(), True),
        StructField("low", DoubleType(), True),
        StructField("close", DoubleType(), True),
        StructField("volume", LongType(), True),
        StructField("interval", StringType(), True),
        StructField("source", StringType(), True),
    ]
)

DLQ_SCHEMA = StructType(
    [
        StructField("source_topic", StringType(), True),
        StructField("error_reason", StringType(), True),
        StructField("raw_payload", StringType(), True),
        StructField("failed_at_utc", DoubleType(), True),
    ]
)


def transform_kafka_stream(
    raw_df: DataFrame,
    schema: StructType,
    event_time_col: str,
) -> DataFrame:
    """Parse Kafka JSON values into Bronze columns while retaining raw payloads."""
    parsed_df = raw_df.select(
        F.col("topic").alias("kafka_topic"),
        F.col("partition").alias("kafka_partition"),
        F.col("offset").alias("kafka_offset"),
        F.col("key").cast("string").alias("kafka_key"),
        F.col("timestamp").alias("kafka_timestamp"),
        F.col("value").cast("string").alias("raw_json"),
        F.from_json(F.col("value").cast("string"), schema).alias("parsed"),
    )

    flattened = parsed_df.select(
        "parsed.*",
        "kafka_topic",
        "kafka_partition",
        "kafka_offset",
        "kafka_key",
        "kafka_timestamp",
        "raw_json",
        F.col("parsed").isNull().alias("is_corrupt"),
        F.current_timestamp().alias("ingested_at"),
    )

    return (
        flattened.withColumn(
            "ingest_date",
            F.coalesce(
                F.to_date(F.from_unixtime(F.col(event_time_col))),
                F.to_date(F.col("kafka_timestamp")),
            ),
        )
        .withColumn("ingest_month", F.date_format(F.col("ingest_date"), "yyyy-MM"))
    )


def start_bronze_stream(
    spark: SparkSession,
    bootstrap_servers: str,
    topic: str,
    schema: StructType,
    event_time_col: str,
    output_path: str,
    checkpoint_path: str,
    available_now: bool = False,
    processing_time: str = "10 seconds",
) -> StreamingQuery:
    """Attach a Kafka -> Delta append stream for a single Bronze table."""
    kafka_df = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", bootstrap_servers)
        .option("subscribe", topic)
        .option("startingOffsets", "earliest")
        .option("failOnDataLoss", "false")
        .load()
    )

    bronze_df = transform_kafka_stream(kafka_df, schema=schema, event_time_col=event_time_col)

    writer = (
        bronze_df.writeStream.format("delta")
        .outputMode("append")
        .partitionBy("ingest_month")
        .option("checkpointLocation", checkpoint_path)
        .queryName(f"bronze_{topic.replace('.', '_')}")
    )
    if available_now:
        writer = writer.trigger(availableNow=True)
    else:
        writer = writer.trigger(processingTime=processing_time)

    logger.info("Starting Bronze stream: topic=%s -> %s (chk=%s)", topic, output_path, checkpoint_path)
    return writer.start(output_path)


def verify_bronze_tables(spark: SparkSession, bucket: str) -> None:
    """Print row counts and sample rows for all Bronze Delta tables."""
    for name in ("reddit", "market", "dlq"):
        path = f"s3a://{bucket}/bronze/{name}"
        df = spark.read.format("delta").load(path)
        count = df.count()
        print(f"[verify] {path} -> {count} rows")
        df.show(3, truncate=50)


def main() -> None:
    parser = argparse.ArgumentParser(description="Spark Bronze Delta writer")
    parser.add_argument(
        "--available-now",
        action="store_true",
        help="Process all available Kafka offsets and exit (Kappa batch mode).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Read and summarize existing Bronze Delta tables on MinIO instead of streaming.",
    )
    parser.add_argument(
        "--processing-time",
        default="10 seconds",
        help="Micro-batch trigger interval when running continuously.",
    )
    args = parser.parse_args()

    bootstrap = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
    bucket = os.getenv("MINIO_BUCKET", "lake")
    topic_reddit = os.getenv("KAFKA_TOPIC_REDDIT", "raw.reddit")
    topic_market = os.getenv("KAFKA_TOPIC_MARKET", "raw.market")
    topic_dlq = os.getenv("KAFKA_TOPIC_DLQ", "dlq")

    spark = build_spark_session(os.getenv("SPARK_APP_NAME", "retail-attention-bronze"))
    spark.sparkContext.setLogLevel("WARN")

    if args.verify:
        verify_bronze_tables(spark, bucket)
        return

    streams = [
        (topic_reddit, REDDIT_SCHEMA, "created_utc", f"s3a://{bucket}/bronze/reddit", f"s3a://{bucket}/_chk/bronze_reddit"),
        (topic_market, MARKET_SCHEMA, "timestamp_utc", f"s3a://{bucket}/bronze/market", f"s3a://{bucket}/_chk/bronze_market"),
        (topic_dlq, DLQ_SCHEMA, "failed_at_utc", f"s3a://{bucket}/bronze/dlq", f"s3a://{bucket}/_chk/bronze_dlq"),
    ]

    if args.available_now:
        for topic, schema, ts_col, out_path, chk_path in streams:
            query = start_bronze_stream(
                spark=spark,
                bootstrap_servers=bootstrap,
                topic=topic,
                schema=schema,
                event_time_col=ts_col,
                output_path=out_path,
                checkpoint_path=chk_path,
                available_now=True,
                processing_time=args.processing_time,
            )
            query.awaitTermination()
    else:
        for topic, schema, ts_col, out_path, chk_path in streams:
            start_bronze_stream(
                spark=spark,
                bootstrap_servers=bootstrap,
                topic=topic,
                schema=schema,
                event_time_col=ts_col,
                output_path=out_path,
                checkpoint_path=chk_path,
                available_now=False,
                processing_time=args.processing_time,
            )
        spark.streams.awaitAnyTermination()


if __name__ == "__main__":
    main()
