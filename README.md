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

## One ruling, end to end

Ruling **103453739** from the February 2022 batch, followed through every step with its real values. It is a test-set case, so the model never saw it in training.

**1. Sample** (`make sample`, `src/courtcls/sample.py`). The register row, as drawn from `documents.csv` of the 2022 archive:

| Field | Value |
|---|---|
| `doc_id` | 103453739 |
| `cause_num` | 500/1082/22 (case number) |
| `court_code` | 1970: Тернопільський окружний адміністративний суд |
| `category_code` | **40154**: соціального захисту (крім соціального страхування), "social protection, other than social insurance": the label |
| `adjudication_date` | 2022-02-21 (ruling date; the batch month is taken from it) |
| `date_publ` | 2022-02-23 (published in the register) |
| `doc_url` | `https://od.reyestr.court.gov.ua/files/51/748d1799ea5dd94d804b6510a9a7b81b.rtf` |

The RTF file is downloaded (17,285 bytes, sha256 `2561205a…`) and stored with the row in `data/raw/sample/month=2022-02.parquet`, which DVC versions.

**2. extract / validate** (Airflow run for February 2022). `extract` reads `month=2022-02.parquet`. `validate` recomputes the sha256 of the 17,285 bytes and the md5 of the file, and checks them against the row and the DVC manifest.

**3. transform.** The RTF starts as Windows-1251 escapes:

```
{\rtf1\ansi\ansicpg1251\deff0 ... \par \f1\'d2\'c5\'d0\'cd\'ce\'cf\'b2\'cb ...
```

`rtf_to_text` turns it into 4,748 characters of text. Names and addresses of private persons arrive already replaced by the register (ОСОБА_1, АДРЕСА_1):

> ТЕРНОПІЛЬСЬКИЙ ОКРУЖНИЙ АДМІНІСТРАТИВНИЙ СУД УХВАЛА про відкриття провадження у справі Справа №500/1082/22 21 лютого 2022 року м. Тернопіль Суддя Тернопільського окружного адміністративного суду [judge's name], розглянувши позовну заяву … ОСОБА_1 … до Управління соціального захисту населення … **ВСТАНОВИВ:** 15 лютого 2022 року до Тернопільського окружного адміністративного суду надійшла позовна заява … **УХВАЛИВ:** Прийняти позовну заяву до розгляду …

`claim_section` keeps only the part between «ВСТАНОВИВ» (the court's restatement of the claim) and «УХВАЛИВ» (the decision): 1,044 characters. The header with the judge's name is cut off here. `mask` then looks for the judge's name, a category code and a case number inside the claim; this claim contains none of them, so it stays unchanged:

> 15 лютого 2022 року до Тернопільського окружного адміністративного суду надійшла позовна заява ОСОБА_1 до Управління соціального захисту населення Тернопільської районної державної адміністрації про визнання протиправними дій щодо виплати щорічної разової грошової допомоги у меншому розмірі, зобов`язання перерахувати виплати з урахуванням раніше виплаченої суми. Позовна заява відповідає вимогам статей 160, 161, 172 Кодексу адміністративного судочинства України … суд

(A person sues the district social protection office for paying the annual one-off cash assistance in a smaller amount, and asks for a recalculation.)

From the text, `transform` also derives:

| Column | Value | How |
|---|---|---|
| `filing_date` | 2022-02-15 | "15 лютого 2022 року … надійшла позовна заява" (the date the claim reached the court) |
| `event_date` | 2022-02-15 | the filing date; the ruling date if none is found |
| `available_date` | 2022-02-23 | `date_publ` |
| `defendant_type` | `social_protection` | the defendant "до **Управління соціального захисту** населення … про" matches the social-protection rule |
| `text_len` | 1,044 | |

**4. load → quality_check → build_features.** The row goes to `clean.cases`; the February batch passes the gate (500 rows, no empty claims); the feature row is written to `features.case_features`:

```
doc_id 103453739 | feature_version v1 | batch_month 2022-02 | event_date 2022-02-15 | available_date 2022-02-23
court_code 1970 | defendant_type social_protection | text_len 1044 | claim_text "15 лютого 2022 року …"
category_code 40154 | data_version 10f33f94dde1a55299d4382cc4e420ce.dir
```

**5. Split and label** (`train.py`). Event date 2022-02-15 falls in the test window [2022-01-01, 2022-03-01), and it was published (2022-02-23) before the window ends, so the case goes to **test**. 40154 is the 3rd most frequent category of the training period, so the label `y` stays 40154 (not "other").

**6. Training** (on the 3,765 training cases, 410 of them in class 40154; this case is not among them):

- the two TF-IDF vectorizers learn their vocabulary and word weights from the training claims only. Together with the one-hot columns that gives **116,069 input features**;
- logistic regression learns, for each of the 21 classes, one weight per feature plus an intercept: 21 × 116,069 weights.

**7. Prediction.** The claim becomes a sparse vector: 1,641 of the 116,069 features are non-zero (the words, word pairs and character pieces that occur in it, the court, the party type). For each class the model adds up *feature value × weight* plus the intercept. A softmax turns the 21 scores into probabilities that sum to 1. The model's output for this ruling:

| Rank | Category | Probability |
|---|---|---|
| 1 | **40154**, social protection (other than social insurance) ✓ | **0.902** |
| 2 | 40159, persons with disabilities | 0.055 |
| 3 | other | 0.012 |

The clerk would see these three, with 40154 first. The rule baseline (party type `social_protection` → its three most frequent training categories) answers 40154, 40157, 40151: also right here. The model's advantage shows on the cases the party type cannot separate.

**Why 40154.** The largest contributions to its score (total 6.78, of which the intercept is 0.45):

| Feature | Contribution |
|---|---|
| party type = `social_protection` | +2.69 |
| court = 1970 (Ternopil) | +0.31 |
| word "щорічної" (annual) | +0.07 |
| pair "щорічної разової" (annual one-off) | +0.06 |
| pair "разової грошової" (one-off cash) | +0.06 |
| pair "захисту населення", "соціального захисту" | +0.05 each |

The other ~1,600 non-zero features, mostly character pieces, add about 2.8 together.

**A case it gets wrong.** Ruling 103165141 (same court, January 2022) is labelled **40148** (mandatory state pension insurance). The model answers 40149 (persons discharged from public service, 0.74) and puts 40148 second (0.13). Its claim says only that a person sues the regional Pension Fund office "про визнання протиправною бездіяльність та зобов'язання вчинити дії" (to declare its inaction unlawful and oblige it to act). Nothing in the text says which pension is at stake, so the text cannot separate the two pension categories. This pair is the most common error: 38 of the 215 test mistakes are 40148 ↔ 40149. Top-3 accuracy still counts the case as a hit.

## Drift

A model learns the world as it was in its training months. **Drift** is any change after that which makes those months a worse guide. Four kinds matter here, each with an example from this data. **PSI** (population stability index) measures how far a distribution has moved: PSI = Σ (q − p) · ln(q / p) over the bins or categories, with p = share in training and q = share in the new data. Below 0.1 means stable, 0.1–0.25 a moderate shift, above 0.25 a large one.

**Data drift (covariate shift): the inputs change, P(x).** The claims look different, whether or not the rule for labelling them has changed. Training (2021) vs test (Jan–Feb 2022) in this sample:

| Input | Train | Test | PSI |
|---|---|---|---|
| Pension Fund as defendant | 33.5% | 38.9% | 0.036 over all party types |
| Median claim length | 2,541 chars | 2,164 chars | 0.067 over length bins |

Both are below 0.1: the inputs barely moved between these months. A large example is outside the sample: after martial law began on 24 February 2022, monthly new cases dropped from 38k (February) to 10k (March 2022): a model trained on 2021 then sees a different stream of claims.

**Label drift (prior shift): the category mix changes, P(y).** The same kinds of claims, but in different proportions:

| Category | Train | Test |
|---|---|---|
| 40149, persons discharged from public service | 16.7% | 24.2% |
| 40151, Chernobyl-related | 8.3% | 12.1% |
| "other" (outside the 20 training categories) | 18.3% | 9.7% |

PSI over the 21 classes: **0.167**, a moderate shift. The model's intercepts encode the 2021 mix, so it under-predicts categories that grew. Across whole years it is larger: Chernobyl claims were 8.0% of new cases in 2021, 22.2% in 2022 and 10.6% in 2023; category 40149 went 20.4% → 22.6% → 37.1% (`analysis/README.md`).

**Concept drift: the same input now needs a different answer, P(y | x).** The claim text looks the same, but the correct category is different. Example (hypothetical): the State Judicial Administration splits a category in two, or a new law moves the annual one-off cash assistance from the social-protection office to the Pension Fund. The 2022 claim reads like the ruling above, yet its category is no longer 40154. The register shows the beginning of this: 5 categories absent in 2021 appear in 2022 (13 cases). Concept drift is invisible in the inputs; only labelled outcomes reveal it, by accuracy falling.

**Training–serving skew: the model sees different inputs in use than in training.** It trains on the judge's restatement of a claim («ВСТАНОВИВ: … надійшла позовна заява …»), but in use it would read the claim as a lawyer or citizen wrote it: longer, different wording. This mismatch is built in from day one and does not grow over time, which is why the design starts in shadow mode (`docs/design.md` §6.9).

**Upstream changes** are not drift in the statistical sense but break the model the same way: the register changes its file format, a download is cut short, a column is renamed. The quality gate catches these per batch (see [Quality gate](#quality-gate); the broken June batch is exactly this case).

**How this project watches for it** (built in Lab 4, `docs/design.md` §6.6). Labels arrive only when the first ruling is published, so most months are monitored without them:

| Signal | Detects | Alert |
|---|---|---|
| PSI of predicted categories vs the previous 3 months | label drift, early | PSI > 0.2 |
| Input descriptors: text length, out-of-vocabulary share, party-type mix, court mix | data drift | drift on ≥ 2 descriptors |
| Accuracy for month M, computed once its labels arrive (after month M+2) | concept drift | below target |

The response is retraining on a recent window, so the alias `champion` moves to a model that knows the new mix.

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
