# Retail Attention & Volatility

Medallion + Kappa-style streaming and batch pipeline analyzing retail investor attention on Reddit against daily equity volatility and abnormal trading volume.

## Core Architecture (Implemented)

```
Historical Replay (500x) ─┐
Reddit API (PRAW)         ├─► Kafka (KRaft): raw.reddit | raw.market | dlq
Daily Prices (yfinance)  ─┘          │
                                     ▼
                       Spark Structured Streaming
        ┌────────────────────────────┼────────────────────────────┐
        ▼                            ▼                            ▼
  BRONZE (raw)                 SILVER (enriched)            GOLD (daily features)
  MinIO + Delta                posts × tickers ×            A(t) z-scores, sentiment,
  bronze/{reddit,market,dlq}   WSB-VADER sentiment          Parkinson/idio vol, abn vol
                                                                  │
                                                                  ▼
                                                        PostgreSQL serving layer
                                                                  │
                                                                  ▼
                                                 analysis/ (Correlations, Panel FE OLS,
                                                 Lead-Lag, Granger, Event Study, High-Buzz)
```

## Quickstart (Historical Replay + Daily Core)

### 1. Configure environment

```bash
cp .env.example .env
```

### 2. Start infrastructure (Kafka KRaft, Kafka UI, MinIO, Postgres, Spark)

```bash
docker compose up -d --build
```

Service endpoints:
- **Streamlit Dashboard:** http://localhost:8501
- **Kafka UI:** http://localhost:8080
- **Spark Master UI:** http://localhost:8081
- **Spark Worker UI:** http://localhost:8082
- **MinIO Console:** http://localhost:9001 (`minioadmin` / `minioadmin`)
- **PostgreSQL:** `localhost:5433` (`retail_attention`)

### 3. Replay historical Reddit posts & daily market bars into Kafka

```bash
# Streams 2,836 historical posts/comments (65-day Dec 2020 - Feb 2021 window) at 500x speed
docker compose --profile tools run --rm ingestion \
  python -m ingestion.replay_producer --speed 500 --max-delay 0.05

# Publishes 517 daily OHLCV bars (equities + SPY/QQQ benchmarks) to raw.market
docker compose --profile tools run --rm ingestion \
  python -m ingestion.market_producer --mode sample
```

*(Optional)* Pull real daily prices from `yfinance` for any date range or normalize an external Kaggle/Hugging Face Reddit dump:

```bash
docker compose --profile tools run --rm ingestion \
  python -m ingestion.historical_loader prices --start 2020-12-01 --end 2021-02-28 --publish-kafka
```

### 4. Run Spark Structured Streaming (Bronze -> Silver -> Gold)

Run continuously (`docker compose --profile streaming up -d`) or in Kappa catch-up mode (`--available-now`):

```bash
# Bronze: Kafka -> Delta Lake (raw.reddit, raw.market, dlq)
docker compose --profile streaming run --rm spark-bronze \
  /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
  --driver-memory 1g --executor-memory 1g --conf spark.jars.ivy=/home/spark/.ivy2 \
  --packages io.delta:delta-spark_2.12:3.2.0,org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3,org.apache.hadoop:hadoop-aws:3.3.4,com.amazonaws:aws-java-sdk-bundle:1.12.262 \
  --properties-file /opt/spark/work-dir/configs/spark.conf \
  /opt/spark/work-dir/streaming/bronze_writer.py --available-now

# Silver: Ticker disambiguation + WSB-VADER sentiment -> Delta Lake
docker compose --profile streaming run --rm spark-silver \
  /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
  --driver-memory 1g --executor-memory 1g --conf spark.jars.ivy=/home/spark/.ivy2 \
  --packages io.delta:delta-spark_2.12:3.2.0,org.apache.hadoop:hadoop-aws:3.3.4,com.amazonaws:aws-java-sdk-bundle:1.12.262 \
  --properties-file /opt/spark/work-dir/configs/spark.conf \
  /opt/spark/work-dir/streaming/silver_enrich.py --available-now

# Gold: Daily Attention A(t), Parkinson/Idiosyncratic Vol, Abnormal Vol -> Delta + Postgres
docker compose --profile streaming run --rm spark-gold \
  /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
  --driver-memory 1g --executor-memory 1g --conf spark.jars.ivy=/home/spark/.ivy2 \
  --packages io.delta:delta-spark_2.12:3.2.0,org.apache.hadoop:hadoop-aws:3.3.4,com.amazonaws:aws-java-sdk-bundle:1.12.262 \
  --properties-file /opt/spark/work-dir/configs/spark.conf \
  /opt/spark/work-dir/streaming/gold_features.py --available-now
```

### 5. Run statistical analysis suite

```bash
docker compose --profile tools run --rm ingestion python -m analysis.run_all
```

Outputs CSV/JSON reports into `data/processed/` (correlations, fixed-effects panel OLS, `-5..+5` day cross-correlations, bidirectional Granger tests, spike event study, high-buzz/low-volume regimes, and attention weight sensitivity).

### 6. Run tests

```bash
docker compose --profile tools run --rm ingestion python -m unittest discover -s tests -v
```
