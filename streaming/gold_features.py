"""Gold layer Structured Streaming job: daily attention scores + market volatility -> Delta & Postgres."""

from __future__ import annotations

import argparse
import logging
import os

import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (
    BooleanType,
    DateType,
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)

from features.attention_score import compute_daily_attention_scores
from features.volatility import compute_market_features
from streaming.spark_session import build_spark_session

GOLD_ATTENTION_SCHEMA = StructType(
    [
        StructField("trade_date", DateType(), False),
        StructField("ticker", StringType(), False),
        StructField("mentions", IntegerType(), False),
        StructField("unique_authors", IntegerType(), False),
        StructField("engagement", DoubleType(), False),
        StructField("avg_sentiment", DoubleType(), True),
        StructField("sentiment_disp", DoubleType(), True),
        StructField("z_mentions", DoubleType(), False),
        StructField("z_unique_authors", DoubleType(), False),
        StructField("z_engagement", DoubleType(), False),
        StructField("attention_score", DoubleType(), False),
        StructField("is_spike", BooleanType(), False),
    ]
)

GOLD_MARKET_SCHEMA = StructType(
    [
        StructField("ts_date", DateType(), False),
        StructField("ticker", StringType(), False),
        StructField("open", DoubleType(), True),
        StructField("high", DoubleType(), True),
        StructField("low", DoubleType(), True),
        StructField("close", DoubleType(), True),
        StructField("volume", LongType(), False),
        StructField("daily_return", DoubleType(), True),
        StructField("log_return", DoubleType(), True),
        StructField("realized_vol", DoubleType(), True),
        StructField("parkinson_vol", DoubleType(), True),
        StructField("garman_klass_vol", DoubleType(), True),
        StructField("abnormal_volume", DoubleType(), True),
        StructField("idio_return", DoubleType(), True),
        StructField("abs_idio_return", DoubleType(), True),
        StructField("idio_vol", DoubleType(), True),
    ]
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("gold_features")


def _get_pg_conn():
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "postgres"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("POSTGRES_DB", "retail_attention"),
        user=os.getenv("POSTGRES_USER", "attention"),
        password=os.getenv("POSTGRES_PASSWORD", "attention_dev"),
    )


def _ensure_postgres_columns(conn) -> None:
    """Idempotently add extended daily market columns if Postgres volume predates them."""
    with conn.cursor() as cur:
        cur.execute(
            """
            ALTER TABLE gold_market_features
                ADD COLUMN IF NOT EXISTS daily_return DOUBLE PRECISION,
                ADD COLUMN IF NOT EXISTS garman_klass_vol DOUBLE PRECISION,
                ADD COLUMN IF NOT EXISTS abs_idio_return DOUBLE PRECISION;
            """
        )
    conn.commit()


def _upsert_attention_postgres(pdf: pd.DataFrame) -> None:
    if pdf.empty:
        return
    rows = []
    for row in pdf.itertuples(index=False):
        day = pd.Timestamp(row.trade_date).tz_localize("UTC")
        rows.append(
            (
                day.to_pydatetime(),
                (day + pd.Timedelta(days=1)).to_pydatetime(),
                row.ticker,
                int(row.mentions),
                int(row.unique_authors),
                float(row.engagement),
                None if pd.isna(row.avg_sentiment) else float(row.avg_sentiment),
                None if pd.isna(row.sentiment_disp) else float(row.sentiment_disp),
                float(row.attention_score),
                bool(row.is_spike),
            )
        )

    sql = """
        INSERT INTO gold_attention_features (
            window_start, window_end, ticker, mentions, unique_authors,
            engagement, avg_sentiment, sentiment_disp, attention_score, is_spike
        ) VALUES %s
        ON CONFLICT (window_start, ticker) DO UPDATE SET
            window_end = EXCLUDED.window_end,
            mentions = EXCLUDED.mentions,
            unique_authors = EXCLUDED.unique_authors,
            engagement = EXCLUDED.engagement,
            avg_sentiment = EXCLUDED.avg_sentiment,
            sentiment_disp = EXCLUDED.sentiment_disp,
            attention_score = EXCLUDED.attention_score,
            is_spike = EXCLUDED.is_spike;
    """
    with _get_pg_conn() as conn:
        with conn.cursor() as cur:
            execute_values(cur, sql, rows)
        conn.commit()


def _upsert_market_postgres(pdf: pd.DataFrame) -> None:
    if pdf.empty:
        return

    def _opt(val) -> float | None:
        return None if pd.isna(val) else float(val)

    rows = [
        (
            pd.Timestamp(row.ts_date).date(),
            row.ticker,
            _opt(row.open),
            _opt(row.high),
            _opt(row.low),
            _opt(row.close),
            int(row.volume) if not pd.isna(row.volume) else 0,
            _opt(row.realized_vol),
            _opt(row.parkinson_vol),
            _opt(row.idio_vol),
            _opt(row.abnormal_volume),
            _opt(row.daily_return),
            _opt(row.garman_klass_vol),
            _opt(row.abs_idio_return),
        )
        for row in pdf.itertuples(index=False)
    ]

    sql = """
        INSERT INTO gold_market_features (
            ts_date, ticker, open_price, high_price, low_price, close_price,
            volume, realized_vol, parkinson_vol, idio_vol, abnormal_volume,
            daily_return, garman_klass_vol, abs_idio_return
        ) VALUES %s
        ON CONFLICT (ts_date, ticker) DO UPDATE SET
            open_price = EXCLUDED.open_price,
            high_price = EXCLUDED.high_price,
            low_price = EXCLUDED.low_price,
            close_price = EXCLUDED.close_price,
            volume = EXCLUDED.volume,
            realized_vol = EXCLUDED.realized_vol,
            parkinson_vol = EXCLUDED.parkinson_vol,
            idio_vol = EXCLUDED.idio_vol,
            abnormal_volume = EXCLUDED.abnormal_volume,
            daily_return = EXCLUDED.daily_return,
            garman_klass_vol = EXCLUDED.garman_klass_vol,
            abs_idio_return = EXCLUDED.abs_idio_return;
    """
    with _get_pg_conn() as conn:
        _ensure_postgres_columns(conn)
        with conn.cursor() as cur:
            execute_values(cur, sql, rows)
        conn.commit()


def _process_attention_batch(batch_df: DataFrame, batch_id: int, silver_path: str, gold_path: str, write_pg: bool) -> None:
    if batch_df.isEmpty():
        return
    spark = batch_df.sparkSession
    silver_all = spark.read.format("delta").load(silver_path)

    daily_agg = (
        silver_all.groupBy("trade_date", "ticker")
        .agg(
            F.count("*").alias("mentions"),
            F.approx_count_distinct("author_hash").alias("unique_authors"),
            F.sum("engagement_weight").alias("engagement"),
            F.avg("sentiment").alias("avg_sentiment"),
            F.coalesce(F.stddev_samp("sentiment"), F.lit(0.0)).alias("sentiment_disp"),
        )
    )
    pdf = daily_agg.toPandas()
    scored_pdf = compute_daily_attention_scores(pdf)
    scored_pdf["trade_date"] = pd.to_datetime(scored_pdf["trade_date"]).dt.date

    def _f(v):
        return None if pd.isna(v) else float(v)

    records = [
        (
            r.trade_date,
            str(r.ticker),
            int(r.mentions),
            int(r.unique_authors),
            float(r.engagement),
            _f(r.avg_sentiment),
            _f(r.sentiment_disp),
            float(r.z_mentions),
            float(r.z_unique_authors),
            float(r.z_engagement),
            float(r.attention_score),
            bool(r.is_spike),
        )
        for r in scored_pdf.itertuples(index=False)
    ]
    gold_sdf = spark.createDataFrame(records, schema=GOLD_ATTENTION_SCHEMA).withColumn(
        "trade_month", F.date_format(F.col("trade_date"), "yyyy-MM")
    )
    gold_sdf.write.format("delta").mode("overwrite").option("overwriteSchema", "true").partitionBy("trade_month").save(gold_path)

    if write_pg:
        _upsert_attention_postgres(scored_pdf)
    logger.info("Gold attention batch %d wrote %d daily ticker rows to %s", batch_id, len(scored_pdf), gold_path)


def _process_market_batch(batch_df: DataFrame, batch_id: int, bronze_market_path: str, gold_path: str, write_pg: bool) -> None:
    if batch_df.isEmpty():
        return
    spark = batch_df.sparkSession
    market_all = spark.read.format("delta").load(bronze_market_path).filter(
        (~F.coalesce(F.col("is_corrupt"), F.lit(False))) & F.col("ticker").isNotNull()
    )

    market_clean = (
        market_all.withColumn("ts_date", F.to_date(F.from_unixtime(F.col("timestamp_utc"))))
        .withColumn("o_val", F.coalesce(F.col("open"), F.col("price")))
        .withColumn("h_val", F.coalesce(F.col("high"), F.col("price")))
        .withColumn("l_val", F.coalesce(F.col("low"), F.col("price")))
        .withColumn("c_val", F.coalesce(F.col("close"), F.col("price")))
        .withColumn("v_val", F.coalesce(F.col("volume"), F.lit(0)))
    )

    # Prefer the latest daily ('1d') bar if multiple feeds exist for the same (ts_date, ticker);
    # aggregate OHLCV only when intraday/trade records are present without a daily bar.
    daily_bars = market_clean.filter(F.col("interval") == "1d")
    w_latest = Window.partitionBy("ts_date", "ticker").orderBy(
        F.desc("kafka_timestamp"), F.desc("kafka_offset")
    )
    latest_daily = (
        daily_bars.withColumn("_rn", F.row_number().over(w_latest))
        .filter(F.col("_rn") == 1)
        .select(
            "ts_date",
            "ticker",
            F.col("o_val").alias("open"),
            F.col("h_val").alias("high"),
            F.col("l_val").alias("low"),
            F.col("c_val").alias("close"),
            F.col("v_val").alias("volume"),
        )
    )

    intraday_agg = (
        market_clean.filter(F.coalesce(F.col("interval"), F.lit("trade")) != "1d")
        .orderBy("timestamp_utc")
        .groupBy("ts_date", "ticker")
        .agg(
            F.first("o_val").alias("open"),
            F.max("h_val").alias("high"),
            F.min("l_val").alias("low"),
            F.last("c_val").alias("close"),
            F.max("v_val").alias("volume"),
        )
    )

    daily_mkt = latest_daily.unionByName(
        intraday_agg.join(latest_daily.select("ts_date", "ticker"), on=["ts_date", "ticker"], how="left_anti")
    )
    pdf = daily_mkt.toPandas()
    features_pdf = compute_market_features(pdf)
    features_pdf["ts_date"] = pd.to_datetime(features_pdf["ts_date"]).dt.date

    def _f(v):
        return None if pd.isna(v) else float(v)

    records = [
        (
            r.ts_date,
            str(r.ticker),
            _f(r.open),
            _f(r.high),
            _f(r.low),
            _f(r.close),
            int(r.volume) if not pd.isna(r.volume) else 0,
            _f(r.daily_return),
            _f(r.log_return),
            _f(r.realized_vol),
            _f(r.parkinson_vol),
            _f(r.garman_klass_vol),
            _f(r.abnormal_volume),
            _f(r.idio_return),
            _f(r.abs_idio_return),
            _f(r.idio_vol),
        )
        for r in features_pdf.itertuples(index=False)
    ]
    gold_sdf = spark.createDataFrame(records, schema=GOLD_MARKET_SCHEMA).withColumn(
        "ts_month", F.date_format(F.col("ts_date"), "yyyy-MM")
    )
    gold_sdf.write.format("delta").mode("overwrite").option("overwriteSchema", "true").partitionBy("ts_month").save(gold_path)

    if write_pg:
        _upsert_market_postgres(features_pdf)
    logger.info("Gold market batch %d wrote %d daily ticker rows to %s", batch_id, len(features_pdf), gold_path)


def verify_gold_tables(spark: SparkSession, bucket: str) -> None:
    for name in ("attention_daily", "market_daily"):
        path = f"s3a://{bucket}/gold/{name}"
        df = spark.read.format("delta").load(path)
        print(f"[verify] {path} -> {df.count()} rows")
        if name == "attention_daily":
            df.filter(F.col("is_spike")).orderBy(F.desc("attention_score")).show(10, truncate=False)
        else:
            df.orderBy(F.desc("ts_date"), F.desc("parkinson_vol")).show(10, truncate=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Spark Gold daily features streaming job")
    parser.add_argument("--available-now", action="store_true", help="Process available data and exit")
    parser.add_argument("--verify", action="store_true", help="Print Gold Delta table summaries")
    parser.add_argument("--skip-postgres", action="store_true", help="Write Delta only without Postgres upsert")
    parser.add_argument("--processing-time", default="10 seconds")
    args = parser.parse_args()

    bucket = os.getenv("MINIO_BUCKET", "lake")
    silver_reddit_path = f"s3a://{bucket}/silver/reddit_enriched"
    bronze_market_path = f"s3a://{bucket}/bronze/market"
    gold_attention_path = f"s3a://{bucket}/gold/attention_daily"
    gold_market_path = f"s3a://{bucket}/gold/market_daily"

    spark = build_spark_session(os.getenv("SPARK_APP_NAME", "retail-attention-gold"))
    spark.sparkContext.setLogLevel("WARN")

    if args.verify:
        verify_gold_tables(spark, bucket)
        return

    write_pg = not args.skip_postgres

    att_stream = spark.readStream.format("delta").load(silver_reddit_path)
    att_writer = (
        att_stream.writeStream.foreachBatch(
            lambda b, bid: _process_attention_batch(b, bid, silver_reddit_path, gold_attention_path, write_pg)
        )
        .option("checkpointLocation", f"s3a://{bucket}/_chk/gold_attention_daily")
        .queryName("gold_attention_daily")
    )

    mkt_stream = spark.readStream.format("delta").load(bronze_market_path)
    mkt_writer = (
        mkt_stream.writeStream.foreachBatch(
            lambda b, bid: _process_market_batch(b, bid, bronze_market_path, gold_market_path, write_pg)
        )
        .option("checkpointLocation", f"s3a://{bucket}/_chk/gold_market_daily")
        .queryName("gold_market_daily")
    )

    if args.available_now:
        att_q = att_writer.trigger(availableNow=True).start()
        mkt_q = mkt_writer.trigger(availableNow=True).start()
        att_q.awaitTermination()
        mkt_q.awaitTermination()
    else:
        att_writer.trigger(processingTime=args.processing_time).start()
        mkt_writer.trigger(processingTime=args.processing_time).start()
        spark.streams.awaitAnyTermination()


if __name__ == "__main__":
    main()
