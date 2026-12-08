"""Silver layer Structured Streaming job: Bronze Reddit -> cleaned, ticker-exploded, VADER-scored Delta."""

from __future__ import annotations

import argparse
import json
import logging
import os

from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, DoubleType, StringType, StructField, StructType

from nlp.sentiment import DEFAULT_LEXICON_PATH, normalize_finance_text, sentiment_label
from nlp.ticker_extractor import extract, load_blocklist, load_ticker_universe
from streaming.spark_session import build_spark_session

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("silver_enrich")

ENRICH_STRUCT = StructType(
    [
        StructField("tickers", ArrayType(StringType()), False),
        StructField("sentiment", DoubleType(), False),
        StructField("sentiment_label", StringType(), False),
    ]
)


def _build_enrich_udf(spark: SparkSession):
    """Broadcast reference data and return a Spark UDF for ticker + sentiment enrichment."""
    universe_bc = spark.sparkContext.broadcast(load_ticker_universe())
    blocklist_bc = spark.sparkContext.broadcast(load_blocklist())
    with DEFAULT_LEXICON_PATH.open("r", encoding="utf-8") as fh:
        lexicon_bc = spark.sparkContext.broadcast(json.load(fh))

    analyzer_holder: dict[str, object] = {}

    def _enrich(text: str | None) -> tuple[list[str], float, str]:
        if not text or not text.strip():
            return [], 0.0, "neutral"

        if "analyzer" not in analyzer_holder:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

            analyzer = SentimentIntensityAnalyzer()
            analyzer.lexicon.update(lexicon_bc.value)
            analyzer_holder["analyzer"] = analyzer

        tags, bare = extract(text, universe_bc.value, blocklist_bc.value)
        tickers = sorted(tags | bare)
        if not tickers:
            return [], 0.0, "neutral"

        normalized = normalize_finance_text(text[:2500])[:1500]
        compound = float(analyzer_holder["analyzer"].polarity_scores(normalized)["compound"])
        return tickers, compound, sentiment_label(compound)

    return F.udf(_enrich, ENRICH_STRUCT)


def enrich_bronze_batch(df: DataFrame, enrich_udf) -> DataFrame:
    """Transform a Bronze Reddit DataFrame into Silver (post x ticker x sentiment)."""
    clean_df = df.filter((~F.coalesce(F.col("is_corrupt"), F.lit(False))) & F.col("id").isNotNull())
    if not clean_df.isStreaming:
        clean_df = clean_df.dropDuplicates(["id"])
    with_text = (
        clean_df.withColumn(
            "full_text",
            F.trim(F.concat_ws(" ", F.coalesce(F.col("title"), F.lit("")), F.coalesce(F.col("body"), F.lit("")))),
        )
        .withColumn("created_ts", F.to_timestamp(F.from_unixtime(F.col("created_utc"))))
        .withColumn("trade_date", F.to_date(F.col("created_ts")))
        .withColumn("enrich", enrich_udf(F.col("full_text")))
    )

    exploded = with_text.select(
        F.col("id"),
        F.col("subreddit"),
        F.col("author_hash"),
        F.col("created_utc"),
        F.col("created_ts"),
        F.col("trade_date"),
        F.col("type"),
        F.col("source"),
        F.coalesce(F.col("score"), F.lit(0)).alias("score"),
        F.coalesce(F.col("num_comments"), F.lit(0)).alias("num_comments"),
        (
            F.log1p(F.greatest(F.lit(0), F.coalesce(F.col("score"), F.lit(0))))
            + F.log1p(F.greatest(F.lit(0), F.coalesce(F.col("num_comments"), F.lit(0))))
        ).alias("engagement_weight"),
        F.explode(F.col("enrich.tickers")).alias("ticker"),
        F.col("enrich.sentiment").alias("sentiment"),
        F.col("enrich.sentiment_label").alias("sentiment_label"),
        F.col("title"),
        F.col("body"),
        F.current_timestamp().alias("enriched_at"),
    )
    return exploded.dropDuplicates(["id", "ticker"])


def _upsert_silver_batch(batch_df: DataFrame, batch_id: int, output_path: str) -> None:
    if batch_df.isEmpty():
        return
    spark = batch_df.sparkSession
    deduped = batch_df.dropDuplicates(["id", "ticker"]).withColumn(
        "trade_month", F.date_format(F.col("trade_date"), "yyyy-MM")
    )
    if DeltaTable.isDeltaTable(spark, output_path):
        target = DeltaTable.forPath(spark, output_path)
        (
            target.alias("t")
            .merge(deduped.alias("s"), "t.id = s.id AND t.ticker = s.ticker")
            .whenMatchedUpdateAll()
            .whenNotMatchedInsertAll()
            .execute()
        )
    else:
        deduped.write.format("delta").mode("overwrite").partitionBy("trade_month").save(output_path)
    logger.info("Silver batch %d merged into %s", batch_id, output_path)


def verify_silver_table(spark: SparkSession, bucket: str) -> None:
    path = f"s3a://{bucket}/silver/reddit_enriched"
    df = spark.read.format("delta").load(path)
    print(f"[verify] {path} -> {df.count()} rows")
    df.groupBy("ticker").agg(
        F.count("*").alias("mentions"),
        F.avg("sentiment").alias("avg_sentiment"),
    ).orderBy(F.desc("mentions")).show(15, truncate=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Spark Silver enrichment job")
    parser.add_argument("--available-now", action="store_true", help="Process available Bronze data and exit")
    parser.add_argument("--verify", action="store_true", help="Print Silver Delta table summary")
    parser.add_argument("--processing-time", default="10 seconds")
    args = parser.parse_args()

    bucket = os.getenv("MINIO_BUCKET", "lake")
    bronze_path = f"s3a://{bucket}/bronze/reddit"
    silver_path = f"s3a://{bucket}/silver/reddit_enriched"
    chk_path = f"s3a://{bucket}/_chk/silver_reddit_enriched"

    spark = build_spark_session(os.getenv("SPARK_APP_NAME", "retail-attention-silver"))
    spark.sparkContext.setLogLevel("WARN")

    if args.verify:
        verify_silver_table(spark, bucket)
        return

    enrich_udf = _build_enrich_udf(spark)
    bronze_stream = spark.readStream.format("delta").load(bronze_path)

    def _process_silver_batch(batch_df: DataFrame, batch_id: int) -> None:
        if batch_df.isEmpty():
            return
        enriched = enrich_bronze_batch(batch_df, enrich_udf)
        _upsert_silver_batch(enriched, batch_id, silver_path)

    writer = (
        bronze_stream.writeStream.foreachBatch(_process_silver_batch)
        .option("checkpointLocation", chk_path)
        .queryName("silver_reddit_enriched")
    )
    if args.available_now:
        writer = writer.trigger(availableNow=True)
    else:
        writer = writer.trigger(processingTime=args.processing_time)

    query = writer.start()
    query.awaitTermination()


if __name__ == "__main__":
    main()
