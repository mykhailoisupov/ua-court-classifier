# ua-court-classifier

When a new administrative claim reaches a Ukrainian court, a clerk assigns it a case category by hand, and the automated assignment of a judge depends on that category.
This project designs a system that reads the claim text and suggests the three most likely categories with their confidence, which the clerk confirms or corrects.
Claims themselves are not public, so the model learns from the first ruling of each case in the Unified State Register of Court Decisions (ЄДРСР), which restates the claim and carries the official category code.
The system replays the register month by month: it ingests each new monthly batch, retrains, and monitors drift such as the change in caseload after martial law began in 2022.
It is built over five labs of the KSE MLOps course; the design is in [`docs/design.md`](docs/design.md).

## How it fits together

```
data.gov.ua + court file server
        │  make sample          500 first rulings per month, Jan 2021 – Feb 2022
        ▼
data/raw/sample/month=YYYY-MM.parquet ──dvc push──► MinIO bucket "dvc"   (data version = DVC hash)
        │
        ▼  Airflow DAG ingest_monthly, one run per month
extract → validate → transform → load → quality_check → build_features
                                   │                          │
                                   ▼                          ▼
                       PostgreSQL clean.cases      PostgreSQL features.case_features
                                                              │
                                                              ▼  make train
                                          rule baseline + TF-IDF / logistic regression
                                                              │
                                                              ▼
                       MLflow tracking server (runs) + model registry (alias champion)
                       backend store PostgreSQL, artifact store MinIO bucket "mlflow"
```

## Quickstart

Requires [uv](https://docs.astral.sh/uv/), GNU `make` and Docker Desktop with at least 6 GB of memory.

```bash
make setup        # pinned Python environment (uv.lock) + pre-commit hook
make lint         # ruff, the same check CI runs on every push
make up           # MinIO, PostgreSQL, Airflow, MLflow; creates .env from .env.example on first run
make data         # dvc pull: the raw sample from the MinIO remote, verified against data/raw/sample.dvc
make ingest-all   # run the pipeline for all 14 months (~7 min)
make train        # baseline + model, logged to MLflow, registered with alias champion (~4 min)
make reproduce    # rebuild the champion from its data version and commit, compare the metric
```

One month at a time: `make ingest MONTH=2021-06`, then `make counts MONTH=2021-06`.
`make down` stops the stack; the data stays in Docker volumes.

## Data

**Source.** The register's open data on data.gov.ua, published by the State Judicial Administration: yearly archives with one row per court document (`documents.csv`). The analysis run of 2026-10-18 used the snapshots of 2026-09-26; their URLs and sha256 are in `data/raw/edrsr_<year>.json`. Ruling texts are RTF files (cp1251) on `od.reyestr.court.gov.ua`, one per `doc_url`.

**Sample.** The full register is ~1 GB per year, so the versioned dataset is a sample (`src/courtcls/sample.py`):

- unit: the first published document of a case, which is a ruling (ухвала) in 99.9% of cases;
- population: first-instance administrative rulings (`judgment_code` 5) not removed from the register (`status` 1);
- 500 rulings per calendar month of the ruling date, January 2021 – February 2022: 14 batches, 7,000 rulings;
- uniform random draw with seed 20261103; 5% spares replace texts the file server no longer serves;
- each batch file holds the register's metadata columns, the RTF bytes as published and their sha256.

**Version and retrieval.**

| | |
|---|---|
| Remote type | S3-compatible: MinIO in this repository's Docker Compose, bucket `dvc`, endpoint `http://localhost:9000` (`.dvc/config`, committed). Credentials come from `.env`, never committed |
| Retrieve | `make up && make data` (runs `uv run dvc pull data/raw/sample.dvc`, then `dvc status`) |
| Checksum | DVC hash `10f33f94dde1a55299d4382cc4e420ce.dir`: 14 files, 21,311,230 bytes (`data/raw/sample.dvc`) |

The DVC hash is the **data version identifier**. It is written to every clean row, every feature row and every MLflow run as `data_version`. The `validate` task also checks each batch file's md5 against the DVC manifest.

**Cleaning rules** (counts over all 14 batches, logged by `transform`):

| Rule | Rows |
|---|---|
| Ruling without a category code: no label, dropped | 16 of 7,000 |
| Publication date before the ruling date: clamped to the ruling date | 1 |
| NUL and other control characters in the RTF text: replaced by spaces | (PostgreSQL rejects them) |
| Judge name, category code and case number in the text: masked | label leakage |

After cleaning: **6,984 cases** (497–500 per month), 260 courts, masked claim text p50 2,428 / p90 6,957 characters. The filing date is found in the text for 2,365 cases (34%); the rest use the ruling date as event date.

## Pipeline

`dags/ingest_monthly.py` runs one month per DAG run. The task code is in `src/courtcls/pipeline.py`, the same functions `make reproduce` runs outside Airflow.

| Task | Does | Fails when |
|---|---|---|
| `extract` | reads `data/raw/sample/month=YYYY-MM.parquet` for the run's month | the file is missing |
| `validate` | checks the raw batch before any change | columns missing, duplicate `doc_id`, an RTF not matching its sha256, the file not matching the DVC manifest |
| `transform` | RTF → text → claim section (after «встановив», before «ухвалив/постановив») → masking; filing date, event date, party type | — |
| `load` | writes the batch to `clean.cases` | — |
| `quality_check` | the quality gate on the loaded batch | see below |
| `build_features` | writes the batch to `features.case_features` with `feature_version` `v1` | — |

### Batch and data interval

The batch is the run's **data interval, never the current time**. Airflow 3 cron schedules such as `@monthly` no longer create data intervals, so the DAG declares one explicitly: `schedule=CronDataIntervalTimetable("@monthly", timezone="UTC")`. The run for logical date 2021-06-01 covers [2021-06-01, 2021-07-01), and the task refuses an interval that is not one calendar month.

A run for a given month is started with `airflow backfill create` for that one logical date (`scripts/run_month.py`, behind `make ingest`). A plain manual trigger is not used: Airflow 3 infers a manual run's interval from the trigger time, not from the logical date. Run ids show the interval end, e.g. `backfill__2021-07-01T00:00:00+00:00` is June 2021.

### Idempotency

Each load deletes the batch's rows and inserts them again in one transaction (`DELETE … WHERE batch_month = :m`, then `INSERT`; `src/courtcls/warehouse.py`). The same interval run twice, June 2021 (`make counts MONTH=2021-06` after each run):

```
after run 1
clean.cases              batch 2021-06: 499 rows, 499 distinct doc_id
features.case_features   batch 2021-06: 499 rows, 499 distinct doc_id
after run 2 (same interval)
clean.cases              batch 2021-06: 499 rows, 499 distinct doc_id
features.case_features   batch 2021-06: 499 rows, 499 distinct doc_id
```

### Quality gate

`quality_check` runs after `load` and before `build_features`, so a refused batch never reaches the feature table. It fails the run if any of these holds:

- fewer than 100 rows;
- more than 2% of claim texts are empty (claim section not found);
- a category code survived masking in a claim text (label leakage);
- a row's ruling date is outside the batch month (stale or wrong source file);
- a category code is missing or not numeric.

**Test.** `make bad-batch` writes `data/broken/month=2021-06.parquet`: the real June batch with 40% of the RTF files cut to their first 2,000 bytes, as after interrupted downloads, and their hashes recomputed so `validate` accepts the file. It then runs June from that file. Result: `quality_check` fails with `quality gate failed for 2021-06: empty claim_text rate 33.5% > 2%`, `build_features` does not run, and the feature table keeps the good June rows. Rerunning June from the real data restores `clean.cases`.

Failed run: ![quality_check failed](docs/img/airflow-quality-gate-failed.png)

Successful run: ![all tasks green](docs/img/airflow-run-success.png)

## Feature table

`features.case_features`: one row per case and `feature_version`. Every feature comes from the registration request itself, so serving needs no lookup and computes them with the same `src/courtcls/text.py` code.

| Column | Training-time source | Serving-time source |
|---|---|---|
| `claim_text` | masked claim section of the first ruling | the claim text in the request, same processing |
| `defendant_type` | party-type rule over the claim's opening | the same rule over the request's claim text |
| `court_code` | register metadata | the receiving court, in the request |
| `text_len` | length of the masked claim | computed from the request |
| `category_code` | the label (register metadata) | — (the clerk's choice, logged as feedback) |
| `event_date`, `available_date`, `batch_month`, `data_version`, `feature_version` | split and lineage columns | — |

## Model

**Task.** Single-label classification of the claim into 21 classes: the 20 most frequent categories of the training period plus "other". The 20 cover 81.7% of training cases; "other" is 18.3% of train, 13.3% of validation, 9.7% of test. The largest class, 40149 (claims of persons discharged from public service), is 16.7% of training cases; the smallest of the 20 has 37. The output is a probability per class; the top 3 are shown to the clerk.

**Split by time** (`split()` in `src/courtcls/train.py`, dates in `SplitConfig`, `src/courtcls/config.py`), on `event_date`, keeping only cases published (`available_date`) before the set's end:

| Set | Event dates | Cases |
|---|---|---|
| train | before 2021-10-01 | 3,765 |
| validation | 2021-10-01 – 2021-12-31 | 1,205 |
| test | 2022-01-01 – 2022-02-28 | 784 |
| excluded | published after their set's end | 1,230 |

The exclusion is the leakage rule: a model trained as of October 2021 could not have seen a case published later. Publication lags are long in 2021 (p90 315 days), hence 17.6% excluded.

**Rule baseline.** Party type from keywords in the claim's opening: the defendant ("до <defendant> про …"), or, if no agency is named there, the agency in the first 300 characters (e.g. the tax service suing a company). Types: pension fund 37%, other 21%, social protection 13%, tax 8%, military 8%, local council, police, enforcement, customs, migration. Prediction: the three most frequent categories of that type in the training set.

**Model.** One scikit-learn pipeline (`model_pipeline()` in `src/courtcls/model.py`), saved whole, so serving applies exactly the training transformations. Every setting below lives in [`src/courtcls/config.py`](src/courtcls/config.py) (`TfidfConfig`, `LogRegConfig`):

| Step | Setting |
|---|---|
| word TF-IDF on `claim_text` | 1–2-grams, min_df 2, at most 50,000 terms, sublinear tf |
| character TF-IDF on `claim_text` | 3–5-grams within word boundaries (`char_wb`), min_df 3, at most 100,000, sublinear tf; catches Ukrainian word endings |
| one-hot | `defendant_type`, `court_code`; unknown values ignored |
| classifier | multinomial logistic regression, C = 5, balanced class weights, lbfgs, max_iter 3000, seed 20261103 |

Training takes ~4 minutes on a laptop CPU and has no random steps besides the fixed seed. To try other settings, edit `TrainConfig` in `src/courtcls/config.py`; to try another model, edit `model_pipeline()` (or `rule_baseline()`) in `src/courtcls/model.py`. Commit, then `make train`: the run becomes the next registered version and takes the alias `champion`.

Where the code is:

| File | Holds |
|---|---|
| `src/courtcls/config.py` | every name and parameter, as dataclasses: MLflow names, data paths, quality-gate thresholds, split dates, number of classes, seed, TF-IDF and logistic-regression settings, reproduce tolerance |
| `src/courtcls/model.py` | what the models are: `rule_baseline()`, `model_pipeline()`, `top3()`, `scores()` |
| `src/courtcls/train.py` | one run: load features → `split()` → fit → evaluate → log to MLflow → register |

**Metrics** on validation and test, for both the rule and the model: macro-F1 over the 21 classes (main metric: every category counts equally), top-1 accuracy, top-3 accuracy (whether the true category is among the three shown).

**Results.** Registered version 1 (MLflow run `fbe71d8fe06b4d528b609851acdb38c3`, data `10f33f94dde1a55299d4382cc4e420ce.dir`, commit `b24b33d`):

| | Set | macro-F1 | top-1 accuracy | top-3 accuracy |
|---|---|---|---|---|
| Rule baseline | validation | 0.154 | 0.450 | 0.826 |
| Logistic regression | validation | **0.621** | **0.754** | **0.933** |
| Rule baseline | test | 0.152 | 0.399 | 0.821 |
| Logistic regression | test | **0.611** | **0.726** | **0.926** |

The model beats the rule on every metric. The rule's top-3 accuracy is fairly high because a few party types cover most cases (pension fund alone is 37%); its macro-F1 is low because, with three guesses per party type, most of the 21 classes are never its top-1 answer.

## Tracking, registry and lineage

- **MLflow server** (http://localhost:5001): backend store PostgreSQL (database `mlflow`), artifact store MinIO (bucket `mlflow`), artifacts proxied by the server. Clients set `MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD=false` (in `.env`), so model downloads go through the server and not through presigned `minio:9000` URLs the host cannot resolve.
- **Every run** (experiment `ua-court-classifier`) logs every field of `TrainConfig` as a parameter (e.g. `logreg.C`) plus the row count of each set, attaches the whole config as `config.json`, logs the metrics of the rule and the model and the model, and sets the tags `data_version` (DVC hash), `git_commit`, `git_dirty`, `feature_version`. (Version 1 was trained before `config.py` existed; its run logs the same settings under older parameter names.)
- **Registry**: `make train` registers the model as `ua-court-classifier`, tags the version with `data_version`, `git_commit` and `run_id`, and moves the alias `champion` to it. The serving API (Lab 4) will load `models:/ua-court-classifier@champion`.
- **Reproduce**: `make reproduce` (or `make reproduce VERSION=1`) reads the version's tags, checks out `git_commit` into `.reproduce/<commit>` (a git worktree), runs `dvc pull` there for the data that commit names, checks it against `data_version`, retrains with features rebuilt from those files, and logs a new run tagged `reproduces=<version>`. It passes if the test macro-F1 is within **0.005** of the registered run (`ReproduceConfig` in `src/courtcls/config.py`). The pipeline is deterministic; the tolerance covers floating-point differences between machines.

Reproduction of version 1 (run `0d01c53c8bed4683a3e5c732588c6c62`, tagged `reproduces=1`): DVC fetched the 15 files of `10f33f94…dir` from MinIO into a checkout of `b24b33d`, and retraining gave

```
registered model_test_macro_f1 0.6106  reproduced 0.6106  |diff| 0.0000  tolerance 0.005
reproduced within tolerance
```

Version 1 carries `git_dirty=true`: when it was trained, the working tree had an uncommitted change to `README.md` only. The code and data it names are exactly commit `b24b33d` and `10f33f94…dir`, which the reproduction above confirms.

## Services and where to look

| Service | Address | Login |
|---|---|---|
| Airflow | http://localhost:8080 | none (local stack, all users are admins) |
| MLflow | http://localhost:5001 | none |
| MinIO console | http://localhost:9001 | `MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD` from `.env` |
| PostgreSQL | `localhost:5433`, database `warehouse` | user `warehouse`, password `APP_DB_PASSWORD` from `.env` |

All ports are bound to 127.0.0.1. To browse the warehouse: `docker compose exec postgres psql -U warehouse warehouse`, e.g. `SELECT batch_month, count(*) FROM features.case_features GROUP BY 1;`.

## Repository

| Path | Content |
|---|---|
| `docs/design.md` | the design document |
| `analysis/` | the data analysis behind the design document (`make analysis`, see [`analysis/README.md`](analysis/README.md)) |
| `src/courtcls/sample.py` | draws the sample and downloads the ruling texts |
| `src/courtcls/text.py` | RTF parsing, claim section, masking, filing date, party type |
| `src/courtcls/pipeline.py` | extract, validate, transform, quality_check, build_features |
| `src/courtcls/warehouse.py` | table definitions, delete-then-insert loads |
| `src/courtcls/config.py` | all names, paths and parameters |
| `src/courtcls/model.py` | the rule baseline, the logistic-regression pipeline, metrics |
| `src/courtcls/train.py` | one training run: split, fit, evaluate, MLflow logging and registration |
| `src/courtcls/reproduce.py` | rebuilds a registered version from its tags |
| `src/courtcls/broken.py` | the deliberately broken batch for the quality-gate test |
| `dags/ingest_monthly.py` | the Airflow DAG |
| `scripts/` | `run_month.py` (start one month and wait), `counts.py`, `wait_healthy.py` |
| `docker-compose.yml`, `docker/` | the local stack |
| `.env.example` | the variables `.env` must define |

## Known limitations

- The DVC remote is the MinIO of this Compose stack, so a fresh machine starts with an empty bucket: `make data` retrieves the data once the sample has been pushed to that machine's MinIO (`make data-push` on a machine that has it).
- Training reads labels from the register; real claims would differ in style from a judge's restatement (training–serving skew, `docs/design.md` §6.9).

## Maturity scorecard

| Property | Evidence a reviewer checks | Added in |
|---|---|---|
| Repository reproducible from a clean clone | CI is green; `make setup` and `make lint` succeed on a fresh clone | Lab 1 |
| Design document exists and is current | [`docs/design.md`](docs/design.md) follows the template, every section filled or marked as an assumption | Lab 1 |
| Data versioned | `make up && make data` pulls `data/raw/sample` from the MinIO remote; checksum `10f33f94dde1a55299d4382cc4e420ce.dir` ([Data](#data)) | Lab 2 |
| Pipeline idempotent | June 2021 run twice: 499 / 499 rows in both tables ([Idempotency](#idempotency)) | Lab 2 |
| Quality gate present | the broken June batch fails `quality_check`, screenshot of the red task ([Quality gate](#quality-gate)) | Lab 2 |
| Experiments tracked | every run in MLflow has parameters, metrics, `data_version` and `git_commit` ([Tracking](#tracking-registry-and-lineage)) | Lab 2 |
| Model registered with lineage | version tagged with `data_version` and `git_commit`, alias `champion`; `make reproduce` within 0.005 ([Tracking](#tracking-registry-and-lineage)) | Lab 2 |
