# Retail Attention & Equity Volatility: Medallion Streaming Pipeline & Econometric Analysis

**Project Report**  
**Date:** December 13, 2026  
**Repository:** `/home/dibyansh/BDA_project`

---

## 1. Executive Summary

This project implements an end-to-end **Medallion + Kappa streaming and batch analytics platform** that measures retail investor attention and sentiment on Reddit and evaluates its statistical relationship with daily US equity volatility and abnormal trading volume.

Across **13,438 ticker-day panel observations** spanning **61 equities** from **2022-01-03 to 2025-07-03** (derived from **266,363** Reddit records and **55,314** daily market bars), our empirical findings show:

- **Attention strongly co-moves with abnormal trading volume and volatility:** Daily attention score $A(t)$ exhibits a pooled Pearson correlation of `r = 0.281` (`p = 4.09e-240`) with abnormal volume, `r = 0.131` (`p = 4.64e-52`) with idiosyncratic volatility, and `r = 0.125` (`p = 1.30e-47`) with Parkinson range volatility. Sentiment dispersion (`sentiment_disp`) correlates even more strongly with Parkinson volatility (`r = 0.158`, `Spearman rho = 0.205`).
- **Lagged attention retains predictive power after fixed-effects controls:** In a ticker fixed-effects panel OLS regression (`N = 13,377`, `R^2 = 0.514`), one-day lagged attention $A_{t-1}$ remains positively and significantly associated with next-day Parkinson volatility (`coef = 0.000405`, `p = 0.00071`), even after controlling for contemporaneous sentiment, `log_dollar_vol`, and ticker fixed effects.
- **Asymmetric lead-lag structure:** Pooled cross-correlations peak at `lag = 0` (`r = 0.125`) and decay asymmetrically, with negative lags where attention precedes volatility (`lag = -1`: `r = 0.099`) nearly twice as strong as positive lags where volatility precedes attention (`lag = +1`: `r = 0.055`). Per-ticker Granger tests (`alpha = 0.05`) find `attention -> volatility` precedence for **12 tickers** versus `volatility -> attention` for **5 tickers**.
- **Event study confirms sharp market risk expansion on spike onsets:** Across **412 distinct attention spike events** ($A(t) > 3.0$ with 3-day cooldown deduplication), `[0, +1]` event-window abnormal volume averages `1.962` vs. `1.125` on same-ticker control days (`p = 5.51e-30`), and Parkinson volatility rises to `0.0291` vs. `0.0234` (`p = 2.68e-09`).

> **Methodological Caveat:** All econometric results establish **statistical association and predictive precedence**, not causal market impact.

---

## 2. System Architecture & Infrastructure

The system follows a **Kappa-compatible Medallion Lakehouse** orchestrated with Docker Compose ([docker-compose.yml](file:///home/dibyansh/BDA_project/docker-compose.yml)):

```mermaid
flowchart LR
    subgraph Ingestion["1. Streaming & Replay Ingestion"]
        R1["Historical Replay\n(replay_producer.py)"]
        R2["Live Reddit PRAW\n(reddit_producer.py)"]
        M1["Market Data\n(market_producer.py / yfinance)"]
    end

    subgraph Kafka["2. Message Bus (Kafka KRaft)"]
        T1["raw.reddit (5 partitions)"]
        T2["raw.market (5 partitions)"]
        T3["dlq (1 partition)"]
    end

    subgraph Spark["3. Spark Structured Streaming (Delta Lake on MinIO)"]
        B["Bronze Layer\n(bronze_writer.py)\nRaw JSON + Metadata"]
        S["Silver Layer\n(silver_enrich.py)\nTicker Extraction + WSB-VADER"]
        G["Gold Layer\n(gold_features.py)\nDaily A(t) + Volatility"]
    end

    subgraph Serving["4. Serving, Analytics & UI"]
        PG["PostgreSQL 16\n(gold_attention_features,\ngold_market_features)"]
        AN["Statistical Suite\n(analysis/run_all.py)"]
        UI["Streamlit Dashboard\n(5 Interactive Views)"]
    end

    R1 --> T1
    R1 --> T3
    R2 --> T1
    M1 --> T2
    T1 --> B
    T2 --> B
    T3 --> B
    B --> S
    S --> G
    B --> G
    G --> PG
    PG --> AN
    PG --> UI
    AN --> UI
```

### Containerized Services

| Service | Image / Build | Port(s) | Role |
| :--- | :--- | :--- | :--- |
| `kafka` & `kafka-init` | `apache/kafka:3.9.0` (KRaft) | `29092` (ext), `9092` (int) | Single-node KRaft broker; initializes `raw.reddit`, `raw.market`, `dlq` |
| `kafka-ui` | `provectuslabs/kafka-ui` | `8080` | Real-time topic, partition, and DLQ inspection |
| `minio` & `minio-init` | `pgsty/minio` / `pgsty/mc` | `9000` (S3 API), `9001` (Console) | S3-compatible object store hosting Delta Lake (`lake` bucket) |
| `spark-master` & `spark-worker` | Custom (`infra/spark/Dockerfile`) | `7077`, `8081` (Master), `8082` (Worker) | Spark 3.5.3 + Delta Lake 3.2.0 cluster (2 cores, 2 GB worker) |
| `spark-bronze`, `spark-silver`, `spark-gold` | Profile `streaming` | — | Continuous or `--available-now` Kappa Structured Streaming jobs |
| `postgres` | `postgres:16-alpine` | `5433` -> `5432` | Serving layer ([init.sql](file:///home/dibyansh/BDA_project/infra/postgres/init.sql)) for Gold tables & run logs |
| `dashboard` | Custom (`infra/dashboard/Dockerfile`) | `8501` | 5-page Streamlit + Plotly interactive analytics application |
| `ingestion`, `reddit-live`, `market-live` | Custom (`infra/ingestion/Dockerfile`) | — | CLI tools (`tools` profile) and live producers (`live` profile) |

---

## 3. Datasets & Coverage

The repository supports both a compact offline demonstration sample and a multi-year S&P 500 / retail-focus dataset:

| Dataset Artifact | Records / Rows | Coverage / Purpose |
| :--- | :--- | :--- |
| `data/raw/reddit_sp500_2022_2025.jsonl.gz` | `266,363` lines (`162.8 MB`) | Normalized multi-year Reddit submissions/comments (`2022–2025`) |
| `data/raw/market_daily_2022_2025.jsonl` | `55,314` lines (`12.7 MB`) | Daily OHLCV bars for watched equities + `SPY`/`QQQ` benchmarks |
| `data/samples/wsb_historical_60d.jsonl.gz` | `2,836` lines | Compact 65-day (`Dec 2020 – Feb 2021`) sample for rapid end-to-end replay |
| `data/samples/market_daily_60d.jsonl` | `517` lines | Matching 60-day market sample |
| `data/reference/company_tickers.json` | `71` entries | SEC-format ticker universe covering watched equities & benchmarks |
| `configs/tickers_watch.yaml` | `61` equities + `2` benchmarks | Active equity universe (`GME`, `AMC`, `NVDA`, `TSLA`, `AAPL`, `MSFT`, etc.) |
| `data/processed/daily_panel.csv` | `13,438` rows × `24` columns | Joined Gold daily panel (`2022-01-03` to `2025-07-03`, `23,780` total mentions) |

Target subreddits configured in [configs/subreddits.yaml](file:///home/dibyansh/BDA_project/configs/subreddits.yaml): `wallstreetbets`, `stocks`, `investing`, `StockMarket`, and `options`.

---

## 4. Pipeline & Methodology

### 4.1 Ingestion, Privacy & Dead-Letter Handling
- **Schema Validation ([ingestion/schemas.py](file:///home/dibyansh/BDA_project/ingestion/schemas.py)):** Validates Reddit posts/comments (`id`, `subreddit`, `author_hash`, `created_utc`, `title`, `body`, `score`, `num_comments`, `type`) and market records (`ticker`, `timestamp_utc`, `price`, OHLCV, `interval`).
- **Privacy Preservation:** Author usernames are never stored in Kafka or the lakehouse; they are deterministically hashed using salted SHA-256 (`hash_author`) while mapping `[deleted]`/`None` to `"deleted"`.
- **Fault Tolerance:** Corrupt JSON lines and schema violations are routed via `KafkaPublisher.publish_dlq` to the `dlq` Kafka topic with error reason, source topic, raw payload, and timestamp.
- **Replay & Live Modes:** [replay_producer.py](file:///home/dibyansh/BDA_project/ingestion/replay_producer.py) supports `--speed` scaling (e.g., `500x`) and `O(1)` streaming mode (`--no-sort`) for large files. [market_producer.py](file:///home/dibyansh/BDA_project/ingestion/market_producer.py) supports Finnhub WebSocket, `yfinance`, and offline sample replay.

### 4.2 Medallion Spark Streaming Layers
1. **Bronze ([streaming/bronze_writer.py](file:///home/dibyansh/BDA_project/streaming/bronze_writer.py)):** Reads `raw.reddit`, `raw.market`, and `dlq` from Kafka; retains raw JSON alongside parsed structs; derives `ingest_date` and `ingest_month` partitions; writes append-only Delta tables to `s3a://lake/bronze/{reddit,market,dlq}`.
2. **Silver ([streaming/silver_enrich.py](file:///home/dibyansh/BDA_project/streaming/silver_enrich.py)):** Filters corrupt/null rows, deduplicates on `id`, runs a Spark UDF combining ticker extraction and sentiment scoring, explodes matched tickers into `(post × ticker)` rows, and performs idempotent Delta `MERGE` upserts on `(id, ticker)` into `s3a://lake/silver/reddit_enriched` partitioned by `trade_month`.
3. **Gold ([streaming/gold_features.py](file:///home/dibyansh/BDA_project/streaming/gold_features.py)):** Aggregates Silver records to daily `(trade_date, ticker)` attention metrics, computes causal rolling attention scores and market risk features, writes Delta tables (`s3a://lake/gold/{attention,market}`) partitioned by month, and upserts into PostgreSQL (`gold_attention_features` and `gold_market_features`).

### 4.3 NLP: Ticker Disambiguation & WSB-VADER Sentiment
- **Ticker Extraction ([nlp/ticker_extractor.py](file:///home/dibyansh/BDA_project/nlp/ticker_extractor.py)):**
  - Cashtags (`$TSLA`, `$GME`) validated against `company_tickers.json` are accepted directly.
  - Bare uppercase tokens (`[A-Z]{2,5}`) are filtered against a **187-word blocklist** ([configs/tickers_blocklist.txt](file:///home/dibyansh/BDA_project/configs/tickers_blocklist.txt), e.g., `DD`, `CEO`, `YOLO`, `USA`, `ATH`, `ALL`, `FOR`, `IT`) and accepted only if the text contains any of 54 finance-context keywords (`stock`, `calls`, `puts`, `earnings`, `squeeze`, etc.) or matches a thread-level cashtag.
- **Sentiment Scoring ([nlp/sentiment.py](file:///home/dibyansh/BDA_project/nlp/sentiment.py)):**
  - Augments VADER with a **49-entry retail finance lexicon** ([nlp/lexicon_wsb.json](file:///home/dibyansh/BDA_project/nlp/lexicon_wsb.json)) covering slang (`diamond_hands`: `+2.5`, `paper_hands`: `-2.1`, `short_squeeze`: `+2.1`, `rekt`: `-2.8`, `rug_pull`: `-2.9`, `tendies`: `+2.4`) and space-padded finance emojis (`🚀`, `💎`, `🙌`, `📈`, `📉`, `🐂`, `🐻`, `🌈🐻`).
  - Multi-word phrases are normalized prior to tokenization, producing compound scores in `[-1.0, +1.0]` and discrete labels (`bullish >= 0.05`, `bearish <= -0.05`, else `neutral`).
  - Optional FinBERT validation utility ([nlp/finbert_batch.py](file:///home/dibyansh/BDA_project/nlp/finbert_batch.py)) computes Cohen's $\kappa$ agreement against `ProsusAI/finbert`.

### 4.4 Feature Engineering (`features/`)
- **Daily Attention Score $A(t)$ ([features/attention_score.py](file:///home/dibyansh/BDA_project/features/attention_score.py)):**
  $$A(t) = 0.4 \cdot z(\text{mentions}_t) + 0.4 \cdot z(\text{unique\_authors}_t) + 0.2 \cdot z(\text{engagement}_t)$$
  where $\text{engagement}_t = \sum (\max(\text{score}, 0) + \text{num\_comments})$ and each $z(\cdot)$ uses a **strictly causal** 30-day rolling baseline (`series.shift(1).rolling(30, min_periods=5)`). Days with $A(t) > 3.0$ are flagged as `is_spike = True`.
- **Market Risk & Volume Features ([features/volatility.py](file:///home/dibyansh/BDA_project/features/volatility.py)):**
  - **Realized Volatility:** 5-day rolling standard deviation of daily returns.
  - **Parkinson Range Volatility:** $\sqrt{\frac{(\ln(H_t / L_t))^2}{4 \ln 2}}$.
  - **Garman-Klass OHLC Volatility:** $\sqrt{\max\left(0,\, 0.5 (\ln(H_t/L_t))^2 - (2\ln 2 - 1)(\ln(C_t/O_t))^2\right)}$.
  - **Idiosyncratic Volatility (`idio_vol`):** 5-day rolling std of causal 20-day CAPM-style market-model residuals $r_{i,t} - (\hat{\alpha}_t + \hat{\beta}_t r_{\text{SPY},t})$.
  - **Abnormal Volume:** $\text{Volume}_t / \text{SMA}_{20}(\text{Volume}_{t-1})$.

---

## 5. Empirical Results (2022–2025 Panel)

All results below are generated by `python -m analysis.run_all` and stored in [data/processed/](file:///home/dibyansh/BDA_project/data/processed).

### 5.1 Pooled Correlations (`correlations.csv`)

| Attention / Sentiment Metric | Market Metric | $N$ | Pearson $r$ | Pearson $p$ | Spearman $\rho$ | Spearman $p$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `attention_score` | `abnormal_volume` | 13,361 | **0.281** | `4.09e-240` | **0.184** | `1.89e-102` |
| `attention_score` | `idio_vol` | 13,394 | **0.131** | `4.64e-52` | 0.073 | `3.65e-17` |
| `attention_score` | `realized_vol` | 13,394 | **0.129** | `1.65e-50` | 0.058 | `2.66e-11` |
| `attention_score` | `parkinson_vol` | 13,438 | **0.125** | `1.30e-47` | 0.073 | `2.80e-17` |
| `sentiment_disp` | `parkinson_vol` | 13,438 | **0.158** | `1.03e-75` | **0.205** | `8.08e-128` |
| `sentiment_disp` | `realized_vol` | 13,394 | 0.146 | `7.64e-65` | 0.189 | `1.87e-107` |
| `sentiment_disp` | `idio_vol` | 13,394 | 0.133 | `1.09e-53` | 0.178 | `2.73e-96` |
| `sentiment_disp` | `abnormal_volume` | 13,361 | 0.102 | `4.30e-32` | 0.112 | `1.64e-38` |
| `avg_sentiment` | `parkinson_vol` | 13,438 | -0.033 | `1.38e-04` | -0.103 | `8.30e-33` |
| `avg_sentiment` | `realized_vol` | 13,394 | -0.038 | `1.09e-05` | -0.100 | `7.52e-31` |
| `avg_sentiment` | `idio_vol` | 13,394 | -0.019 | `3.02e-02` | -0.079 | `6.42e-20` |
| `avg_sentiment` | `abnormal_volume` | 13,361 | -0.013 | `1.47e-01` | -0.068 | `4.33e-15` |

**Key takeaway:** Attention intensity (`attention_score`) and disagreement (`sentiment_disp`) are robustly and positively associated with volatility and trading volume, whereas directional sentiment (`avg_sentiment`) shows a weak negative association (consistent with elevated volatility during negative-news / sell-off discussions).

### 5.2 Panel Fixed-Effects OLS (`analysis_summary.json`)

Specification: $\text{parkinson\_vol}_{i,t} = \beta_1 A_{i,t-1} + \beta_2 \text{avg\_sentiment}_{i,t} + \beta_3 \ln(\text{dollar\_vol}_{i,t}) + \alpha_i + \varepsilon_{i,t}$ with HC1 robust standard errors:

| Parameter | Value | $p$-value |
| :--- | ---: | ---: |
| Observations ($N$) | `13,377` | — |
| $R^2$ / Adjusted $R^2$ | `0.5139` / `0.5116` | — |
| `attention_lag1` ($A_{t-1}$) | `+0.000405` | `0.00071` |
| `avg_sentiment` | `-0.000670` | `0.00049` |
| `log_dollar_vol` | `+0.011942` | `1.42e-127` |

### 5.3 Lead-Lag Cross-Correlation & Granger Precedence

Pooled cross-correlations $\text{corr}(A_{t+k}, \text{parkinson\_vol}_t)$ across lags $k \in [-5, +5]$ ([lead_lag_cross_corr.csv](file:///home/dibyansh/BDA_project/data/processed/lead_lag_cross_corr.csv)):

| Lag $k$ (days) | Direction | $N$ | Pearson $r$ |
| ---: | :--- | ---: | ---: |
| `-5` | `attention_precedes_vol` | 13,133 | `0.0280` |
| `-4` | `attention_precedes_vol` | 13,194 | `0.0413` |
| `-3` | `attention_precedes_vol` | 13,255 | `0.0514` |
| `-2` | `attention_precedes_vol` | 13,316 | `0.0604` |
| `-1` | `attention_precedes_vol` | 13,377 | **`0.0992`** |
| `0` | `contemporaneous` | 13,438 | **`0.1246`** |
| `+1` | `vol_precedes_attention` | 13,377 | `0.0546` |
| `+2` | `vol_precedes_attention` | 13,316 | `0.0231` |
| `+3` | `vol_precedes_attention` | 13,255 | `0.0170` |
| `+4` | `vol_precedes_attention` | 13,194 | `0.0118` |
| `+5` | `vol_precedes_attention` | 13,133 | `0.0072` |

Per-ticker bidirectional Granger predictive precedence (`max_lag = 3`, `alpha = 0.05`, [granger_causality.csv](file:///home/dibyansh/BDA_project/data/processed/granger_causality.csv)):
- **Attention precedes volatility (12 / 61 tickers):** `AMD`, `CRM`, `CRWD`, `DIS`, `KO`, `META`, `MSTR`, `NKE`, `SMCI`, `SNAP`, `UNH`, `WMT`.
- **Volatility precedes attention (5 / 61 tickers):** `AMC`, `GME`, `LLY`, `SHOP`, `TSLA`.

### 5.4 Attention Spike Event Study (`412` Spike Onsets)

Comparing `[0, +1]` event-window days against same-ticker non-window control days ([event_study_comparison.csv](file:///home/dibyansh/BDA_project/data/processed/event_study_comparison.csv)):

| Metric | Event `[0, +1]` Mean | Control Mean | Difference | Welch $t$-test $p$ | Mann-Whitney $p$ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `attention_score` | `2.675` | `-0.068` | `+2.744` | `7.57e-123` | `2.68e-193` |
| `parkinson_vol` | `0.0291` | `0.0234` | `+0.0058` | `2.68e-09` | `4.95e-12` |
| `idio_vol` | `0.0356` | `0.0235` | `+0.0121` | `5.86e-18` | `1.65e-20` |
| `abnormal_volume` | `1.962` | `1.125` | `+0.836` | `5.51e-30` | `2.31e-78` |
| `avg_sentiment` | `0.533` | `0.548` | `-0.015` | `0.369` | `4.02e-10` |

Noticeably, in [event_study_profile.csv](file:///home/dibyansh/BDA_project/data/processed/event_study_profile.csv), `abnormal_volume` peaks on `t = 0` (`2.205`), while `idio_vol` continues rising into `t = +1` (`0.0376` vs. `0.0336` at `t = 0`) and remains elevated through `t = +3` (`0.0352`).

### 5.5 High-Buzz / Low-Volume Regimes & Weight Sensitivity
- **High-Buzz / Low-Volume ([high_buzz_low_volume.csv](file:///home/dibyansh/BDA_project/data/processed/high_buzz_low_volume.csv)):** Identified **446 ticker-days** in the top 10% of attention scores where `abnormal_volume < 1.0` (e.g., `JPM` on `2025-07-02` with $A = 9.75$, `abnormal_volume = 0.918`; `GS` on `2025-02-05` with $A = 7.38$, `abnormal_volume = 0.714`), illustrating cases where Reddit chatter diverges from actual institutional/retail order flow.
- **Attention Weight Sensitivity ([attention_sensitivity.csv](file:///home/dibyansh/BDA_project/data/processed/attention_sensitivity.csv)):** Varying $(w_{\text{mentions}}, w_{\text{authors}}, w_{\text{engagement}})$ across `(0.4, 0.4, 0.2)`, `(0.5, 0.3, 0.2)`, `(0.3, 0.5, 0.2)`, and `(0.34, 0.33, 0.33)` yields Spearman rank correlations $\ge 0.988$ and spike-set Jaccard overlaps of `0.869–0.914` relative to the baseline weights.

---

## 6. Interactive Dashboard & Exploratory Notebook

The 5-page Streamlit application ([dashboard/app.py](file:///home/dibyansh/BDA_project/dashboard/app.py)) connects to PostgreSQL with automatic fallback to [daily_panel.csv](file:///home/dibyansh/BDA_project/data/processed/daily_panel.csv):

1. **Overview & Findings ([app.py](file:///home/dibyansh/BDA_project/dashboard/app.py)):** KPI strip, cross-equity daily $A(t)$ heatmap, pooled correlation table, and live-filtered Panel FE OLS summary.
2. **1. Attention Spikes ([spikes.py](file:///home/dibyansh/BDA_project/dashboard/pages/spikes.py)):** Dynamic $A(t)$ spike threshold slider, per-ticker peak attention bar chart, top-20 spike days, and weight sensitivity table.
3. **2. Sentiment Shifts ([sentiment_shift.py](file:///home/dibyansh/BDA_project/dashboard/pages/sentiment_shift.py)):** Ticker-level WSB-VADER compound sentiment vs. causal `3–14` day rolling baseline, `|z| >= 1.5` mood-reversal markers, dispersion overlay, and largest shifts table.
4. **3. Attention vs. Volatility ([attention_vs_vol.py](file:///home/dibyansh/BDA_project/dashboard/pages/attention_vs_vol.py)):** Dual-axis $A(t)$ vs. volatility/volume overlay, `-5..+5` day cross-correlations, bidirectional Granger tests, and per-ticker correlations.
5. **4. Event Study & Explorer ([explorer.py](file:///home/dibyansh/BDA_project/dashboard/pages/explorer.py)):** Spike onset `[-5, +5]` profiles, sentiment around top-decile Up vs. Down price moves, High-Buzz/Low-Volume scatter plot, and filtered CSV export.

An accompanying exploratory notebook ([dataset_overview_and_analysis.ipynb](file:///home/dibyansh/BDA_project/notebooks/dataset_overview_and_analysis.ipynb)) documents raw data diagnostics, panel coverage, and secondary robustness checks.

---

## 7. Verification, Testing & Operational Notes

- **Automated Test Suite:** `19 / 19` unit tests pass (`./venv/bin/python -m unittest discover -s tests -v`), validating:
  - Schema validation, author hashing, replay pacing, DLQ routing, and reference ticker JSON integrity.
  - Cashtag/bare-ticker disambiguation, WSB slang & emoji scoring, Cohen's $\kappa$ calculation, attention z-scores & sensitivity, volatility & idiosyncratic residual math, and end-to-end statistical analysis execution.
  - Dashboard filtering, sentiment shift baseline computation, large price-move profiling, and dynamic analytics recomputation.
- **Operational Readiness Notes:**
  - Ensure the Docker daemon is started (`docker compose up -d --build`) before live demonstration so Kafka, MinIO, Spark, PostgreSQL, and Streamlit (`:8501`) are active.
  - Live Reddit/Finnhub API keys are unset in [.env](file:///home/dibyansh/BDA_project/.env); offline historical replay (`ingestion.replay_producer` + `ingestion.market_producer`) is the primary demonstration path.
  - Repository currently has uncommitted scaling updates across 10 files plus `notebooks/` that should be committed cleanly before final submission.

---

## 8. Conclusion & Future Work

The project delivers a complete, tested, and reproducible big-data streaming and econometric pipeline demonstrating that **daily retail attention and sentiment dispersion on Reddit carry statistically significant, asymmetrically leading information about equity volatility and abnormal volume**.

**Natural extensions:**
- **Sub-daily / intraday windows:** Pair live Finnhub trade ticks and PRAW streams using 15-minute or 1-hour tumbling Spark windows to capture intraday spike propagation.
- **Transformer-based streaming NLP:** Run quantized FinBERT/DeBERTa inference at Silver scale and benchmark against WSB-VADER on the full 2022–2025 corpus using [finbert_batch.py](file:///home/dibyansh/BDA_project/nlp/finbert_batch.py).
- **Bot & brigading filtering:** Weight author contributions by account age/karma and network clustering to separate organic retail interest from coordinated activity.
