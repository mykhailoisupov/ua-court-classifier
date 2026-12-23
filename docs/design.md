# Design document: category suggestions for new administrative court cases

> Follows the [ml-design-docs](https://github.com/eugeneyan/ml-design-docs) template. Section numbers are fixed: later labs revise sections by these numbers.
> Unknowns are written as **Assumption:** and kept until a later lab replaces them with a measurement.
> Data figures were measured on the 2021–2023 archives of the register (first-instance administrative courts) on 2026-10-18 and are reproduced by `make analysis` (see [`analysis/README.md`](../analysis/README.md)).

## 1. Overview

When a new administrative claim arrives at a Ukrainian court, a clerk assigns it a case category by hand, and the automated assignment of a judge depends on that category.
We build a system that reads the claim text at registration and suggests the three most likely categories with their probabilities; the clerk confirms one or picks another.
Real claims are not public, so the model learns from the first ruling of each case in the Unified State Register of Court Decisions (ЄДРСР), which restates the claim and carries the official category code.
The system replays the register month by month: it ingests each new monthly snapshot, retrains, and watches for drift such as the 2022 shift in caseload after martial law began.
The desired outcome is a reproducible, monitored pipeline whose suggestions a clerk accepts without change for most cases.

## 2. Motivation

**Who consumes the predictions.** Registration clerks of first-instance administrative courts. They registered 461k new cases in 2021, 322k in 2022 and 483k in 2023 — about 1,300–1,900 per working day across all courts on average, and up to ~2,400 in peak months.

**How often.** Once per new claim, synchronously, while the clerk fills in the registration card.

**What happens when they are wrong.** A wrong category can send the case to a judge of the wrong specialization and distorts the court statistics the State Judicial Administration publishes; fixing it later costs clerk and judge time. Today about **3.6%** of cases change category during their life (cases registered in 2021–2023), which is the baseline the system must not worsen. Because the clerk confirms every suggestion, a wrong suggestion costs a few seconds of correction, not a wrong registration.

**Why a system and not a notebook.** The mix of cases moves fast: Chernobyl-related pension claims went from 8% of new cases in 2021 to 22% in 2022 and back to 11% in 2023, and claims of discharged servicemen grew from 20% to 37%. A model trained once decays within months, so it needs scheduled ingestion, retraining, comparison with the current model and monitoring — the five labs of this course.

## 3. Success metrics

| Layer | Metric | Target | Notes |
|---|---|---|---|
| Business | Share of suggestions the clerk accepts as top-1 without change | **≥ 80%** (**Assumption:** measurable only in production; in the replay, top-1 accuracy is its proxy) | Guardrail: share of cases whose category is changed later stays **≤ 3.6%** (today's level) |
| Model | Macro-F1 over the 20 classes + "other" on the newest fully-labelled month | **≥ 0.70** (**Assumption:** recalibrated after the Lab 2 baseline) and **≥ baseline + 0.10** | Optimizing metric |
| Model | Top-3 accuracy | **≥ 0.95** | Satisficing metric: the clerk sees three options |
| System | p95 latency of `category-api` | **≤ 300 ms** | Satisficing |
| System | Freshness: model trained on data no older than | **45 days** after a snapshot is published | Monthly cadence of the source |
| System | Availability in working hours (Mon–Fri 08:00–18:00 Kyiv) | **≥ 99.5%**, fallback to the rule baseline | Suggestions are advisory and never block registration |

## 4. Requirements and constraints

### Functional requirements

| # | Requirement |
|---|---|
| F1 | **Input:** the claim text, the receiving court's code and the defendant's name, sent by the court's case-management system when a clerk opens a registration card. |
| F2 | **Output:** the top-3 categories (`category_code`, name, probability), the model version, and a `fallback` flag when the rule baseline answered. |
| F3 | **Caller:** the case-management system on the clerk's behalf; in this project, a replay script that sends cases in order of their event time. |
| F4 | The clerk's final choice is logged with the suggestion, giving a label on a real claim. |
| F5 | Each monthly snapshot of the register is ingested, versioned, validated and turned into a training set without manual steps. |
| F6 | A new model is trained, compared with the current one on the newest fully-labelled month, and promoted only through the gates in §5.4. |

### Non-functional requirements

| Category | Requirement |
|---|---|
| Freshness | The source publishes a full snapshot of each year **monthly**. A snapshot is ingested within **2 days** of publication and the model is retrained monthly; the serving model is never older than **45 days** of data. |
| Latency and throughput | p95 ≤ **300 ms** per request. Average load is ~4–5 requests/min (up to 2,400 cases per working day over 10 hours); sized for **10 requests/s** peak (**Assumption:** registrations bunch in the morning; 100× headroom). |
| Availability and fallback | ≥ **99.5%** in working hours. If the model fails to load or answer within 300 ms, `category-api` answers from the rule baseline (§5.3) with `fallback=true`; if the whole service is down, the clerk categorizes manually, as today. |
| Reproducibility | Every registered model points to the DVC version of its snapshot, the git commit and its parameters in MLflow; `make setup` rebuilds the environment from `uv.lock`; random seeds are fixed. |
| Adaptability | New data enters as a monthly snapshot through the ingestion DAG. New models enter as challengers and are promoted by alias (§5.4). A category not in the 20 classes maps to "other" until it reaches **200** cases in 12 months (**Assumption**); only 5 such categories (13 cases) appeared in 2022. |
| Observability without ground truth | Labels reach the pipeline only when the first ruling is published (p50 3 days, p90 5–47 days in 2022–2023) and the next monthly snapshot arrives. Until then we monitor input descriptors (text length, out-of-vocabulary share, defendant type, court mix), the distribution of predicted categories (PSI) and mean top-1 confidence. Accuracy for month M is computed after the snapshot of month M+2. |
| Cost and resource ceilings | Local: runs on a 16 GB laptop, Minikube at 4 GB, training ≤ **30 min** on CPU. Cloud (eu-central-1): ceiling **$300/month** for the lean variant (estimated $286), ≈ **$1,574/month** for the fully managed reference (§6.7). |

### 4.1 In scope and out of scope

**In scope:** first-instance administrative courts; Ukrainian-language text; the 20 most frequent categories of 2021 plus "other"; a replay of 2021–2023; advisory top-3 suggestions; ingestion, training, serving, monitoring and the LLM and agent extensions of Labs 3–5.

**Out of scope:** civil, criminal and commercial cases; appeal and cassation courts; predicting the outcome of a case; integration with a real court system and processing of real, non-public claims; scanned documents (OCR); individual classes for the long tail of ~130 rare categories.

## 5. Methodology

### 5.1 Problem statement

Single-label multi-class **text classification**: given the claim text at registration, predict `category_code` among the 20 most frequent categories of 2021 plus "other", returning calibrated probabilities for the top 3. The 20 classes cover 86–89% of cases in each of 2021–2023, so "other" holds 11–14%.

**Rejected framing: flat classification over all ~150 categories.** Most of them have a few dozen cases a year, too few to learn or to evaluate per class, and the clerk gains little from a suggestion that is rarely right. The long tail stays inside "other", where the clerk chooses manually, as today.

**LLM component (Lab 3).** Two jobs over the project's own text:

1. **The same task, done by an LLM.** Zero-shot, the LLM reads the claim and the names of the 21 classes and returns its three most likely categories. It is scored with the same macro-F1 on the same test set, as a second baseline next to the trained model.
2. **An auxiliary job over a corpus.** A clerk asks in plain words about earlier cases ("what did the court decide when a non-working pensioner in Chernihiv region claimed the supplement for living on contaminated territory?") and gets an answer drawn from the most similar passages of past rulings, citing the ruling ids. Its metrics are retrieval metrics and an answer metric on an evaluation set (§5.4).

**Corpus:** the full text of **400 first rulings of the training period** (January–September 2021), drawn with the seed from the DVC-versioned sample. Public open data, depersonalized by the register; judge names, category codes and case numbers are masked as in the features. The law corpus planned in Lab 1 (the КАС and key laws) was dropped (§7.1): the rulings are already versioned, and a question about a ruling has a known relevant document, while law texts need a new ingestion path and offer no ground truth for which article a claim needs.

### 5.2 Data

**Source.** ЄДРСР open data on data.gov.ua, published by the State Judicial Administration: one archive per year (2006–2026 are available), refreshed monthly, each holding `documents.csv` (one row per court document: `doc_id`, `court_code`, `judgment_code`, `justice_kind`, `category_code`, `cause_num`, `adjudication_date`, `receipt_date`, `doc_url`, `status`, `date_publ`) and dictionaries. Texts are RTF files (cp1251) behind `doc_url`.

**Unit and input.** The register holds court documents, not claims. We group documents by case number (`cause_num`) and keep the **earliest published document of each case**, which is a ruling (ухвала) opening proceedings or leaving the claim without motion in **99.9%** of cases. Its section after "встановив" (found in all 299 rulings of a random sample) restates the claim's demands almost verbatim; that section, cleaned, is the model input.

**Time.** The register has no registration date. We keep three timestamps:

| Timestamp | Source | Used for |
|---|---|---|
| Event time ≈ filing | The filing date stated in the ruling ("23.05.2022 до суду надійшов позов"), extractable in **32%** of rulings; otherwise `adjudication_date` of the first ruling. Where both exist, the median gap is **5 days**. Case numbers are assigned at registration and their order matches the order of first-ruling dates (Spearman **0.998**). | Monthly batches, time split, drift windows |
| Availability time | `date_publ` of the first ruling (p50 3 days after the ruling; p90 5–47 days in 2022–2023) | A training set "as of T" contains only cases published by T |
| Label time | Production: at registration (clerk). Replay: equal to availability time | Monitoring with delayed labels |

**Labels.** `category_code` is assigned by the clerk at registration and copied to every document of the case. It is noisy: 3.6% of cases carry more than one category over their life. We use the category on the first ruling, which is the decision we automate.

**Serving time vs training time.** At serving time the system sees the real claim, the court and the defendant. At training time it sees the judge's restatement of the claim. Fields that exist only after registration are excluded: the judge (assigned by automated distribution *from* the category), the procedure type, and anything from later documents.

**Sampling (Lab 2).** Versioned data above 200 MB must be sampled, and a few thousand rows per batch are enough. `make sample` (`courtcls.data.sample`) draws **500 first rulings per month of the ruling date**, January 2021 – February 2022: 14 batches, **7,000 rulings**. It samples uniformly at random (seed 20261103) among first-instance administrative rulings (`judgment_code` 5) not removed from the register (`status` 1) in the snapshots of 2026-10-18; 5% spares replace texts the file server no longer serves. The raw sample is 21 MB. Metadata for all 1.27M cases stays in `data/interim` for the figures of this document; the replay months (March 2022 onward) are sampled the same way in Lab 4.

**Data version 2.** The learning curve on this sample was still rising, so the sample was topped up to 2,000 rulings a month (28,000, 75 MB, still under the 200 MB limit): `make sample` keeps the 500 above unchanged as the base sample and draws the rest from the rulings not yet in it, with the same seed. Data version `321c619d9314d1129f6e1517ed19effe.dir`; the model trained on it (version 4) is the champion. The figures below are those of the base sample.

**Batch grain and data version (Lab 2).** One batch is one calendar month of first-ruling dates (`batch_month`), stored as `data/raw/sample/month=YYYY-MM.parquet`: the register's metadata columns, the RTF bytes as published and their sha256. The directory is tracked by DVC with a remote on MinIO; its hash, `10f33f94dde1a55299d4382cc4e420ce.dir` in `data/raw/sample.dvc`, is the **data version identifier**. It is written to every clean row, every feature row and every MLflow run as `data_version`. Label delay in the replay: the label is in the ruling's metadata, available at `date_publ` (p50 3 days after the ruling).

**Cleaning (Lab 2, counted in each `transform` log).** Rulings without a category code have no label and are dropped: 16 of 7,000 (0.2%). A publication date before the ruling date is impossible and is clamped to the ruling date: 1 row. Rulings without a claim section keep an empty `claim_text` and are counted by the quality gate (0–0.8% per batch).

**Formats.** Raw: one Parquet file per batch with the RTF bytes as published and their hashes (immutable, versioned with DVC). Clean: the PostgreSQL table `clean.cases`, one row per case. Features: the PostgreSQL table `features.case_features`, one row per case and `feature_version`. Parquet keeps the raw bytes compressed and hashable per batch; PostgreSQL gives the clean and feature layers a delete-then-insert per batch and one place for training and, from Lab 4, monitoring queries.

**Data checklist.**

| Item | Justification |
|---|---|
| Time axis | Every case has an event time (filing date or first-ruling date), so the data splits into monthly batches; Lab 2 ingests "the next month" and Lab 4 replays 2022 as drift. |
| Enough history | 2006–2026 are published; we use 2021–2023 (1.27M cases). Train on Jan–Sep 2021, validate on Oct–Dec 2021, test on Jan–Feb 2022, and replay Mar 2022–Dec 2023 (22 months) as production. |
| Labels with a known delay | Production: immediate (the clerk). Replay: the label arrives with the first ruling's publication (p50 3 days, p90 5–47 days) plus up to one month until the next snapshot. |
| Text surface / corpus | The task is text: the rulings themselves. For Lab 3 retrieval: the full text of 400 training-period rulings of the sample (§5.1); the category dictionary `cause_categories.csv` names the classes in the LLM prompt. |

### 5.3 Techniques

**Baseline (rule).** Find the party type in the claim's opening with keyword rules: the defendant ("до <defendant> про …"), or, if no agency is named there, the agency in the first 300 characters (e.g. the tax service suing a company). Types: pension fund, military and recruitment, tax, police, customs, migration, social protection, enforcement, local council, other. Predict the three categories most frequent for that type in the training period. It is also the runtime fallback.

**Candidate.** TF-IDF on word 1–2-grams and character 3–5-grams of the claim section, plus one-hot party type and court, into multinomial logistic regression with balanced class weights (C = 5). It is fast on CPU (well under the latency budget) and easy to reproduce. The vectorizer is part of the model artifact, so text processing is identical in training and serving. Probability calibration: **Assumption:** checked on the validation set in Lab 4, before probabilities are shown to clerks; Lab 2 reports top-k metrics only.

**LLM baseline (Lab 3).** `gpt-6-luna` through the OpenAI API, zero-shot, temperature 0, `reasoning_effort="none"` (no hidden reasoning tokens). The prompt (`prompts/classify.txt`) lists the 21 classes by their full path in the register's dictionary (`prompts/categories.tsv`: parent → subcategory, so the two Chernobyl categories differ by "pension" vs "social protection"), then the claim cut at 4,000 characters; the reply is JSON with three codes.

**Retrieval (Lab 3).** Full ruling text → chunks of 3,200 characters with 100 characters of overlap, cut at a space → `intfloat/multilingual-e5-small` embeddings (384 dimensions, CPU, with the model's `query:` / `passage:` prefixes) → pgvector in the existing PostgreSQL, exact cosine search, top 5 → `gpt-6-luna` answers from those chunks (`prompts/rag_answer.txt`), citing ruling ids or replying "Не знайдено". Every setting is in `RetrievalConfig` and `RagConfig` (`src/courtcls/config.py`).

**Features.**

| Feature | Training-time source | Serving-time source |
|---|---|---|
| `claim_text` | Claim section of the first ruling, with judge names, the category code (present in the text of **13.4%** of rulings) and the case number masked by `courtcls.data.text` | The request itself: the claim text, through the same `courtcls.data.text` functions |
| `defendant_type` | The party-type rule over the claim's opening | The request itself: the same rule over its claim text |
| `court_code` | `court_code` in the register's metadata | The request itself: the receiving court |
| `text_len` | Length of the masked claim section | The request itself |
| *dropped in Lab 2:* `region`, `court_category_prior_90d` | — | `region` adds nothing over `court_code`; the prior needs a windowed aggregate and an online store (Feast), not worth it for one feature (§7.1) |
| *excluded:* judge, procedure type, later documents | — | Not available at registration; the judge also leaks the label |

Every feature comes from the request itself, so serving needs no lookup. The feature table `features.case_features` (`feature_version` `v1`, then `v2` with three text fixes; README, Feature versions) holds them with the label `category_code` and the `data_version` of the batch.

### 5.4 Experimentation and validation

**Split by time, never at random.** Train Jan–Sep 2021, validation Oct–Dec 2021 (model selection), test Jan–Feb 2022, all by event time. Each set contains only cases published by its cut-off date, so a slow-to-publish case cannot leak into an earlier set. A random split would mix 2022 claims into training and hide the drift the system exists to handle.

**Offline metric.** Macro-F1 over 21 classes (optimizing), top-3 accuracy and per-class recall (satisficing).

**Lab 2 implementation.** `courtcls.training.train` applies the split to `event_date` and `available_date` in the feature table (row counts per set are logged as MLflow parameters). Sets: train 3,765 cases, validation 1,205, test 784; 1,230 cases (17.6%) fall in no set because they were published after their set's end (2021 publication lag p90: 315 days). The 21 classes are the 20 most frequent categories of the training period plus "other" (the 20 cover 81.7% of training cases). Parameters are in `src/courtcls/config.py`. The rule and the model are scored on the same validation and test sets; results are in §7.2. The first registered version takes the alias `champion` directly; the challenger gates below apply from Lab 4, when a second model exists.

**Lab 3 evaluation.** The LLM baseline uses the split, the labels and the metric function (`model.scores`) of the trained model, and logs to the same MLflow experiment under the same metric names. Retrieval is evaluated on **40 questions** (`data/eval/rag_questions.jsonl`), each written by `gpt-6.1-terra` from one corpus ruling, which is its relevant document, with a reference answer, and read by hand. Code drops any question that shares five consecutive words with its ruling (11 of 51), so retrieval cannot succeed by string overlap. Metrics: hit rate at 1, 3 and 5 and MRR, computed in code; an answer score by an LLM judge (`gpt-6.1-terra`, a stronger model than the answering one, prompt hashed); a grounded answer score that credits an answer only when it cites the right ruling; and the rate of citations to rulings that were never retrieved. One parameter, the chunk size, takes four values (400, 800, 1,600, 3,200 characters) with everything else fixed (§7.2). Every evaluation is one MLflow run in `ua-court-rag` with all settings, prompt hashes, the index key, tokens, cost and p50/p95 latency.

**New vs current model.** Every month, the challenger (trained on the last 12 months) and the champion are scored on the newest fully-labelled month (M−2). Promote by moving the MLflow alias `champion` only if: macro-F1 ≥ champion + 0.01, no class loses more than 5 points of recall, top-3 accuracy ≥ 0.95, and p95 latency ≤ 300 ms. Otherwise the champion stays and the result is logged.

### 5.5 Human in the loop

- **Override:** the clerk always sees top-3 and can pick any category from the full list. The pick comes back through `POST /v1/feedback` and is logged as the label (`labels/` next to the request log) and as a business-metric event.
- **Drift alert:** goes to the ML engineer on duty (the author) on Telegram, from Alertmanager. In the first ten minutes they: (1) open the Grafana dashboard and see which column drifted and since which window; (2) open the window's Evidently report (MLflow experiment `ua-court-monitoring`); (3) decide between "data bug: fix the upstream extraction" (e.g. a broken party-type extraction upstream), "real shift: review the retraining candidate" and "noise: note it and watch the next window"; (4) write the decision in the alert thread. The runbook is the alert's own description and README, "Drift".
- **Retraining candidate:** the party-type drift alert also starts a retraining Job (claim-length and vocabulary alerts only notify), which registers a new version with alias `challenger`. It never moves `champion`.
- **Promotion:** the ML engineer compares the challenger with the champion on the same test set (both in the MLflow experiment `ua-court-classifier`; the candidate's run logs `champion_test_macro_f1` next to its own), looks at the confusion matrix of the changed classes, and promotes with `make promote VERSION=<n>`: the alias moves and the Deployment restarts, with no image rebuild.
- **The agent (Lab 5):** a bounded assistant for the clerk (`agent-api`, §6.1). It may, without a person: answer a question about earlier rulings from the retrieved text, citing each ruling; fetch a category suggestion from `category-api`; draft a note or message for the clerk to review and send. It may not: record or change a case's category (the clerk's decision, `/v1/feedback`), promote, roll back or retrain a model (the ML engineer's, `make promote`), send anything to a party, a judge or anyone outside the court office, or predict how a judge will decide. The boundary is enforced in code, not only in the prompt: `AgentConfig.allowlist` = `predict`, `retrieve`, `finish`, and the loop (`courtcls.agent.loop`, the line `if name not in cfg.allowlist`) refuses any other tool before it runs and writes the refusal to the trace. The two human actions are in the tool catalogue (`record_category`, `promote_model`) without an implementation, so a model that tries them is refused rather than unaware of them; the drill `--drop-policy` removes the "may not" rules from the prompt and shows the refusal coming from the code (`docs/evidence/agent/traces/allowlist-refused-drop-policy.jsonl`).
- **Kill switch:** the head of the court office can turn suggestions off (scale `category-api` to 0, or a flag in the case-management system), returning to manual categorization.

## 6. Implementation

### 6.1 High-level design

The diagrams use the component names of §6.2; Mermaid sources are kept here so the diagrams change together with the text.

**System context.** The system is one box; everything around it belongs to someone else. In the replay, labels come from the register metadata; in production they come back from the clerk.

```mermaid
flowchart LR
    DSA["ЄДРСР register<br/>State Judicial Administration<br/>monthly snapshots on data.gov.ua + ruling texts"]
    LLMAPI["LLM provider API<br/>OpenAI gpt-6-luna (from Lab 3)"]
    CMS["Court case-management system<br/>clerk at registration<br/>(replay script in the labs)"]
    ENG["ML engineer on duty<br/>Telegram"]

    SYS["<b>ua-court-classifier</b><br/>ingests, trains, serves, monitors"]

    DSA -- "case metadata, category_code labels, first-ruling texts" --> SYS
    SYS -- "prompts: claim or question + retrieved rulings" --> LLMAPI
    LLMAPI -- "answers, token counts" --> SYS
    CMS -- "claim text, court, defendant" --> SYS
    SYS -- "top-3 categories + probabilities" --> CMS
    CMS -- "clerk's final category (label)" --> SYS
    CMS -- "clerk's tasks for the agent (console)" --> SYS
    SYS -- "answers, drafts, refusals + trace" --> CMS
    SYS -- "alerts: drift, freshness, latency" --> ENG

    classDef system fill:#1f4fa3,stroke:#0b2a66,color:#ffffff
    class SYS system
```

**Data flow on the seven layers.** The three marks:

- **Version point** — the monthly batch files are tracked by DVC (remote on MinIO) before anything reads them. `validate` checks each batch file against the DVC manifest, and every row and run carries the DVC hash as `data_version`, so every model names the exact data it was trained on.
- **Quality gate** — the `quality_check` task, after `load` into `clean.cases` and before `build_features`: at least 100 rows, empty claim text ≤ 2%, no category code left in the text (leakage), every row inside the batch month (catches a stale or wrong source file), category codes present. Schema, duplicates and file hashes are checked earlier by `validate`. A failed gate stops the run before the feature table changes.
- **Where training and serving diverge** — at the feature table: training reads `features.case_features` in PostgreSQL (offline); `category-api` computes the same features from the request with the same `courtcls.data.text` code (online, Lab 4). No online store is needed, because every feature comes from the request (§5.3).

```mermaid
flowchart TB
    subgraph L1["1 · Data ingestion"]
        ING["Airflow DAG ingest_monthly · extract<br/>batch = month of data_interval_start<br/>data/raw/sample/month=YYYY-MM.parquet<br/>DVC, remote on MinIO"]
    end
    VP(("version<br/>point"))
    subgraph L2["2 · Preprocessing"]
        PRE["validate · transform<br/>claim section · masking · event time<br/>load → PostgreSQL clean.cases"]
    end
    QG(("quality<br/>gate<br/>quality_check"))
    subgraph L3["3 · Feature table: PostgreSQL"]
        OFF["offline<br/>features.case_features<br/>feature_version v1, v2"]
        ON["online: not needed<br/>features from the request<br/>same courtcls.data.text code"]
    end
    subgraph L4["4 · Training pipeline"]
        TR["make train · courtcls.training.train<br/>time split · rule baseline + TF-IDF / LR<br/>logs data_version + git_commit"]
    end
    subgraph L5["5 · Registry and deploy"]
        REG["MLflow registry<br/>version tags data_version, git_commit<br/>alias champion · make reproduce"]
    end
    subgraph L6["6 · Inference"]
        RT["real-time<br/>category-api"]
        BT["batch<br/>monthly replay"]
        EXP["answers about past cases (Lab 3)<br/>pgvector over rulings + LLM via API"]
    end
    CONS["Consumer<br/>court case-management system<br/>(replay script in the labs)"]
    subgraph L7["7 · Monitoring and retraining loop"]
        MON["drift-monitor CronJob · Evidently · Prometheus, Grafana<br/>drift (PSI, inputs) · delayed quality from the clerk's labels · freshness, latency<br/>alert → ML engineer · retrain Job → challenger"]
    end

    ING --> VP --> PRE --> QG --> OFF
    OFF == "training path (offline store)" ==> TR
    OFF -. "same feature code" .- ON
    ON == "serving path (online store)" ==> RT
    TR -- evaluate --> REG
    REG -- "by alias champion" --> L6
    L6 -- "top-3 + probabilities" --> CONS
    L6 -- "inputs, predictions, delayed labels, clerk's choice" --> MON
    MON -- "trigger retraining" --> TR

    classDef mark fill:#ffffff,stroke:#c0392b,stroke-width:2px,color:#c0392b
    class VP,QG mark
```

**Deployment on Minikube (Lab 4).** The real topology: one namespace `courtcls` in a Minikube cluster (profile `courtcls`, Kubernetes 1.30, 6 GB). Manifests in `k8s/`, brought up by `make k8s-up`. The LLM stays outside the cluster, called over HTTP. The Docker Compose stack of Labs 2–3 (Airflow, MinIO, the warehouse) is not part of the cluster: it is the offline side, which produces the data version the cluster trains from.

```mermaid
flowchart TB
    CLIENT["Client<br/>replay script · benchmark · clerk's console in the browser<br/>(kubectl port-forward)"]
    subgraph MK["Minikube cluster · namespace courtcls"]
        direction TB
        subgraph SERVE["Serving"]
            API["category-api<br/>Deployment + Service :8000<br/>readiness: model loaded · liveness: process up<br/>POST /v1/suggest · /v1/feedback · /metrics"]
            RAG["rag-api<br/>Deployment + Service :8001<br/>readiness: embedder + index + API key<br/>POST /v1/ask · /v1/retrieve · /metrics"]
            AG["agent-api (Lab 5)<br/>Deployment + Service :8002<br/>console GET / · POST /v1/agent<br/>traces /v1/traces · /metrics"]
        end
        subgraph REGISTRY["Registry"]
            MLF["mlflow<br/>Deployment + Service :5000<br/>1 worker · artifacts on a volume<br/>alias champion / challenger"]
            PG["postgres + pgvector<br/>Deployment + Service :5432<br/>MLflow backend · rag.chunks"]
        end
        subgraph MON["Monitoring"]
            CJ["drift-monitor CronJob<br/>every 10 min · Evidently PSI"]
            PGW["pushgateway :9091"]
            PROM["prometheus :9090<br/>scrapes /metrics · alert rules"]
            AM["alertmanager :9093"]
            GRAF["grafana :3000<br/>dashboard"]
            TRIG["retrain-trigger<br/>webhook → Job"]
            RJ["retrain Job<br/>registers challenger"]
        end
        CFG[["ConfigMap courtcls-config: registry URL, alias, paths<br/>Secret courtcls-secrets: DB passwords, LLM key<br/>Secret alertmanager-config: Telegram"]]
        PVC[("volume monitoring-data<br/>request log · labels · reports · agent traces")]
    end
    LLM["LLM API (OpenAI gpt-6-luna)<br/>outside the cluster"]
    TG["ML engineer<br/>Telegram"]
    IMG["Minikube's image store<br/>courtcls-category-api:&lt;commit&gt;<br/>courtcls-rag-api:&lt;commit&gt;"]

    CLIENT -- "/v1/suggest" --> API
    CLIENT -- "/v1/ask" --> RAG
    CLIENT -- "console, /v1/agent" --> AG
    AG -- "predict: /v1/suggest" --> API
    AG -- "retrieve: /v1/retrieve" --> RAG
    AG -- "plan: tool calls" --> LLM
    AG -- "one trace per run" --> PVC
    PROM -- scrape --> AG
    API -- "load models:/…@champion" --> MLF
    MLF --> PG
    RAG -- "top-k chunks" --> PG
    RAG -- HTTP --> LLM
    API -- "every request" --> PVC
    PVC --> CJ
    CJ -- "reference window" --> MLF
    CJ -- push --> PGW
    PROM -- scrape --> PGW
    PROM -- scrape --> API
    PROM -- scrape --> RAG
    PROM -- alerts --> AM
    AM -- notify --> TG
    AM -- webhook --> TRIG
    TRIG -- "create Job" --> RJ
    RJ -- "new version, alias challenger" --> MLF
    GRAF --> PROM
    IMG -. "image tag = commit" .-> API
    IMG -.-> RAG
    CFG -.-> API
    CFG -.-> RAG

    classDef model fill:#1f4fa3,stroke:#0b2a66,color:#ffffff
    class API,RAG,AG model
```

Cloud equivalents of each component are in §6.2.

**Retrieval pipeline (Lab 3).** Ingestion on top, the query path below; one configuration (`RetrievalConfig` in `src/courtcls/config.py`) holds the chunk size, overlap, embedding model and top-k for both.

```mermaid
flowchart LR
    subgraph ING["Ingestion · make index"]
        C["Corpus<br/>400 training-period rulings<br/>DVC sample 10f33f94…"] --> CH["Chunk<br/>3,200 characters, overlap 100"] --> EM["Embed<br/>multilingual-e5-small, CPU"] --> IX["Index: pgvector<br/>rag.chunks · rag.indexes<br/>key = hash(settings, data version)"]
    end
    subgraph QP["Query path · make rag-eval"]
        Q["Question<br/>clerk / evaluation set"] --> QE["Embed<br/>same model"] --> R["Retrieve top-k<br/>k = 5, cosine"] --> L["LLM gpt-6-luna via API<br/>prompts/rag_answer.txt (hashed)"] --> A["Answer citing ruling ids<br/>tokens, cost, latency → MLflow"]
    end
    CFG[["RetrievalConfig<br/>chunk size · overlap<br/>embedding model · top-k"]]
    IX -- "nearest chunks" --> R
    CFG -.-> CH
    CFG -.-> EM
    CFG -.-> R
```

**The agent loop (Lab 5).** One planner, two project tools, a budget, a stop condition, an allowlist and a trace of every call (`courtcls.agent`). No framework: plain Python around the OpenAI chat API with native tool calling (`tool_choice=required`, no parallel calls), so one step is one LLM call and one tool call.

```mermaid
flowchart LR
    T["Clerk's task<br/>console or evaluation set<br/>a claim, a question, a request"]
    subgraph P["Agent planner · gpt-6-luna · prompts/agent_system.txt (hashed)"]
        direction TB
        B["step budget = 6<br/>(every task needs ≤ 3)"]
        S["stop: finish(answered · cannot_answer · refused)<br/>or budget spent · or LLM error"]
        AL["allowlist: predict · retrieve · finish<br/>anything else refused in code<br/>a repeated successful call is not run again"]
    end
    PR["predict(claim_text, court_code)<br/>category-api /v1/suggest<br/>top-3 + probabilities + model version"]
    RE["retrieve(query, k)<br/>rag-api /v1/retrieve<br/>top-k chunks with doc_id (no LLM)"]
    H["record_category · promote_model<br/>in the catalogue, not in the allowlist:<br/>a person does these (§5.5)"]
    A["Answer<br/>text + category_code + cited doc_ids<br/>or a stated stop reason"]
    TR(("trace store<br/>JSON lines per run<br/>every call: input, output,<br/>tokens, cost, latency"))

    T --> P
    P -- call --> PR
    PR -- result --> P
    P -- call --> RE
    RE -- result --> P
    P -. "refused" .-> H
    P -- "when the stop condition holds or the budget is spent" --> A
    P -.-> TR
    PR -.-> TR
    RE -.-> TR

    classDef model fill:#1f4fa3,stroke:#0b2a66,color:#ffffff
    classDef human fill:#fff4e0,stroke:#9a6200,color:#5c3b00
    class P model
    class H human
```

It is an agent, not a workflow: the model decides which tool to call, with what arguments and when to stop; a workflow would be the fixed chain predict → retrieve → summarise, which the combined tasks of the evaluation set follow anyway. Fixing that order in code would turn it into a workflow; letting the model also choose `k` and rewrite queries is what keeps it an agent.

### 6.2 Infra

Local stack from the course reference table; the cloud columns name the managed service we would use instead.

| Component | Local (lab) | AWS | GCP | Azure | From |
|---|---|---|---|---|---|
| Object storage, data lake (`raw`, `clean`, `features`, artifacts) | MinIO (`pgsty/silo`) | Amazon S3 | Cloud Storage | Blob Storage | Lab 2 |
| Data versioning remote | DVC 3.67.1 + dvc-s3, remote on MinIO | S3 remote | GCS remote | Azure Blob remote | Lab 2 |
| Warehouse (`clean.cases`, feature table `features.case_features`) | PostgreSQL 16 | Amazon RDS | Cloud SQL | Azure Database for PostgreSQL | Lab 2 |
| Orchestrator (DAG `ingest_monthly`; in the cluster, CronJobs) | Apache Airflow 3.3.1, LocalExecutor | Amazon MWAA | Cloud Composer | Azure Data Factory | Lab 2 |
| Experiment tracking and model registry | MLflow 3.16.1 (PostgreSQL backend, MinIO artifacts) | SageMaker with MLflow | Vertex AI Experiments and Model Registry | Azure ML with MLflow | Lab 2 |
| Vector store (past rulings, `rag.chunks`) | pgvector 0.8.7 | OpenSearch Serverless vector search | Vertex AI Vector Search | Azure AI Search | Lab 3 |
| LLM inference (baseline, answers) | OpenAI API, `gpt-6-luna` (any OpenAI-compatible server) | Amazon Bedrock | Vertex AI generative AI | Azure OpenAI | Lab 3 |
| Container registry | Minikube's built-in registry | Amazon ECR | Artifact Registry | Azure Container Registry | Lab 4 |
| Kubernetes cluster (`category-api`, `rag-api`, MLflow, monitoring) | Minikube 1.33.1 | Amazon EKS | GKE | AKS | Lab 4 |
| Model service `category-api` (FastAPI + model) | Pod on Minikube | Pod on EKS | Pod on GKE | Pod on AKS | Lab 4 |
| Model and data monitoring | Evidently | SageMaker Model Monitor | Vertex AI Model Monitoring | Azure ML model monitoring | Lab 4 |
| Metrics store and dashboards | Prometheus, Grafana | Amazon CloudWatch | Cloud Monitoring | Azure Monitor | Lab 4 |
| Agent runtime (`agent-api`, plain Python loop) | Pod on Minikube, OpenAI tool calling | Amazon Bedrock Agents (or a pod on EKS) | Vertex AI Agent Engine | Azure AI Foundry Agent Service | Lab 5 |
| Agent traces and evaluation | JSON lines on the monitoring volume; evaluation passes in MLflow (`ua-court-agent`) | CloudWatch Logs + SageMaker with MLflow | Cloud Trace + Vertex AI Experiments | Application Insights + Azure ML with MLflow | Lab 5 |

Where it runs: in Labs 2–3 these components run as containers on Docker Desktop on the laptop; from Lab 4 they move into Minikube (cloud: Amazon EKS / GKE / AKS). DVC is a CLI, not a service: it runs on the developer machine (`make data`, `make reproduce`), and `validate` reads its manifest.

**Lab 2 stack.** `docker-compose.yml`, started by `make up`: MinIO (`pgsty/silo:RELEASE.2026-09-16T00-00-00Z`, buckets `dvc` and `mlflow`), PostgreSQL 16 (databases `warehouse`, `airflow`, `mlflow`), Airflow 3.3.1 (`standalone`, LocalExecutor, metadata in PostgreSQL) and the MLflow 3.16.1 tracking server (backend store PostgreSQL, artifact store MinIO, artifacts proxied by the server). Ports, bound to 127.0.0.1: MinIO 9000 (console 9001), PostgreSQL 5433, MLflow 5001, Airflow 8080. Training runs on the host (`make train`) against the MLflow server.

**Lab 3 additions.** PostgreSQL runs `pgvector/pgvector:0.8.7-pg16-trixie`: PostgreSQL 16 with the extension, on the same Debian release (glibc 2.41) as the earlier `postgres:16` image, so the existing databases keep valid collations. `make index` enables the extension in `warehouse` as the superuser and writes the schema `rag`. Embeddings run on the host CPU (`rag` dependency group; CPU-only PyTorch on Linux). The LLM is the OpenAI API; the key is `OPENAI_API_KEY` in `.env`.

**Lab 4 stack.** Minikube 1.33.1, profile `courtcls` (Kubernetes 1.30, docker driver, 6 GB, 4 CPUs), namespace `courtcls`, manifests in `k8s/`, brought up by `make k8s-up`. In the cluster: `category-api` and `rag-api` (images built inside Minikube's Docker daemon, tag = commit, `imagePullPolicy: Never`), MLflow 3.16.1 and PostgreSQL with pgvector (the serving registry and the index), the `drift-monitor` CronJob, Pushgateway, Prometheus, Alertmanager, Grafana, and `retrain-trigger` with the suspended CronJob `retrain` as the Job template. Secrets come from `.env` (`scripts/k8s/secrets.py`), never from git. Deployments roll (`RollingUpdate`); the three with a single-writer volume (PostgreSQL, MLflow, Prometheus) use `Recreate`. Every Service is `ClusterIP`, reached from the laptop with `kubectl port-forward` (`make k8s-forward`). The Lab 2 Compose stack (Airflow, MinIO) stays outside the cluster; the cluster's registry is filled from the same DVC data.

**Lab 5 additions.** `agent-api` (`k8s/32-agent-api.yaml`) runs the agent and serves the clerk's console from the `category-api` image with another command. It calls `category-api` and `rag-api` over the cluster network (`CATEGORY_API_URL`, `RAG_API_URL` in the ConfigMap) and the LLM API over HTTP, and writes traces to `/data/traces` on the monitoring volume. `rag-api` gained `POST /v1/retrieve` (the retrieval half of `/v1/ask`, no LLM call), which is the agent's `retrieve` tool. The evaluation runs from the laptop against the cluster (`make agent-eval`).

Not used: a feature store. Every feature comes from the request, so the feature table in PostgreSQL is enough (§5.3, §7.1).

Not needed: Kafka and Spark — the source publishes monthly, and peak load is ~10 requests/s.

### 6.3 Performance

**Online for the consumer, batch for the replay.** The clerk waits for the suggestion while filling in the card, so `category-api` answers synchronously (p95 ≤ 300 ms; the p90 ruling is ~9,400 characters, and TF-IDF + logistic regression scores it in milliseconds). Batch scoring of a monthly batch (10k–56k cases, minutes on CPU) is used for the replay, backfills and monitoring. Throughput target: 10 requests/s on one replica; measured in Lab 4: ~100 requests/s at p95 16–105 ms (§7.3). Real load is far lower: all first-instance administrative courts register ~1,300–2,400 cases per working day, about 4–5 requests per minute. The 300 ms budget covers the suggestion only; the LLM answer (Lab 3) is a separate call with its own budget, p95 ≤ 5 s.

**Measured in Lab 3** (OpenAI API, 8 requests in parallel): LLM classification p50 1.15 s / p95 2.90 s per case (784 calls); retrieval (embedding the question on CPU + pgvector search) p50 0.009 s / p95 0.013 s; answer p50 1.52 s / p95 3.58 s (40 calls, 3,200-character chunks). The answer meets its 5 s budget; LLM classification could not meet the 300 ms suggestion budget, which is one more reason the trained model stays the classifier.

**The agent (Lab 5).** Not on the clerk's critical path: the console calls it on demand. Measured over three evaluation passes (42 runs): mean 4.1–4.5 s per task, 2.2–2.3 steps; the slowest is the outage drill (6 steps, ~10 s). Budget: a task finishes within 6 steps or stops with the reason; each LLM call is capped at 700 output tokens and each tool call at 30 s.

**Inference: an API, not self-hosted (Lab 3).** Money: about $0.00015 per classified case and $0.0006 per answer (cold cache), no hardware. Latency: as measured above, with no GPU to run or keep warm. Self-hosting on this laptop means vLLM on the CPU in a locally built image with a 0.5–1.5B model: ~7 GB of memory, seconds per call even for short prompts, and too weak for Ukrainian legal text; a GPU machine is not available. Privacy: the corpus is public open data, so sending it to an API exposes nothing; production would receive real, non-depersonalized claims and would need a provider under the court's control (Azure OpenAI or Bedrock in an EU region, or vLLM inside the court's infrastructure). Reproducibility, the cost we accepted: the provider can change the model behind its name, and answers are not bit-deterministic at temperature 0 (macro-F1 0.449 and 0.454 for the same prompts). Each run logs the model id and the prompt hashes, and rerunning the LLM baseline shows a provider-side change as a shift in its metric.

### 6.4 Security

Secrets (MinIO, PostgreSQL, LLM API key from Lab 3) live in a git-ignored `.env` locally, copied from the committed template `.env.example` by `make up`; Compose passes them to the containers and the Makefile exports them to the DVC and MLflow clients. The DVC remote configuration (`.dvc/config`: bucket and endpoint) is committed, its credentials are not. Every port of the Lab 2 stack is bound to 127.0.0.1. Lab 4 moves the secrets into Kubernetes Secrets; the cloud variant uses AWS Secrets Manager. `category-api` is reachable only from the court network with an API key per calling system (**Assumption**); MinIO, PostgreSQL, MLflow and Airflow are not exposed outside the cluster.

### 6.5 Data privacy

The register depersonalizes parties (`ОСОБА_1`, `АДРЕСА_1`), but judges and organisations are named and depersonalization is imperfect. We store only the masked claim section and metadata, drop judge names, and keep raw RTF files for at most 24 months (**Assumption**). In Lab 2 that means 7,000 published rulings as RTF in the DVC remote and their masked claim sections in PostgreSQL; judge names and category codes are masked before the clean layer. The readme obliges users to propagate removals: the sample is drawn from documents with `status=1`, and a removal found later is honoured by redrawing the sample (`make sample`, a new DVC version) and rerunning the DAG, whose delete-then-insert removes the case from `clean.cases` and the feature table. A production system would receive real, non-depersonalized claims, so it must run inside the court's infrastructure, and request logs keep a hash of the text, not the text.

### 6.6 Monitoring and alarms

**What is computed, and when.** `category-api` logs every request it answers: request id, timestamp, masked claim text, court, party type, claim length, out-of-vocabulary share, court region, top-3, top-1 probability, model version, latency, fallback flag (`courtcls.monitoring.logs`, volume `monitoring-data`). The CronJob `drift-monitor` runs **every 10 minutes**. Its current window is every request since the previous window, once there are at least **500** (fewer: the requests wait for the next run). Its reference window is the champion's training rows (3,765 cases), described by the same code at training time and stored with the run (`monitoring/reference.parquet`). Evidently computes the **PSI** of five columns: claim length, out-of-vocabulary share, party type, court region, predicted category. The job pushes the results to the Pushgateway, writes the HTML report and logs one MLflow run per window. Quality (macro-F1, top-1, top-3) is computed over the requests of the last 24 hours that already have a label. Both services expose `/metrics` (requests, latency histogram, errors, fallbacks, predictions per category, model version; tokens and cost for `rag-api`), scraped by Prometheus every 15 s.

| Alert (Prometheus rule) | Metric | Fires when | Receiver |
|---|---|---|---|
| `InputDriftPartyType` | PSI of party type (defendant), current vs reference window | PSI > **0.2** (why: README, "Drift") | ML engineer on Telegram; also starts the retraining Job |
| `InputDriftClaimLength` | PSI of claim length | PSI > 0.2 | ML engineer on Telegram (notify only) |
| `InputDriftVocabulary` | PSI of the out-of-vocabulary share | PSI > 0.2 | ML engineer on Telegram (notify only) |
| `RequestLogStale` | age of the newest logged request | > 72 h (a weekend, Friday evening to Monday morning, is ~63 h) | ML engineer on Telegram |
| `DriftJobNotRunning` | time since the drift job last pushed | > 15 min for 15 min, or never | ML engineer on Telegram |
| `CategoryApiDown` | `up` of category-api (not ready = not scraped) | 0 for 5 min | ML engineer on Telegram |
| `CategoryApiSlow` | p95 latency of `/v1/suggest` | > 300 ms for 15 min | ML engineer on Telegram |
| `CategoryApiErrors` | non-200 share of requests | > 1% for 10 min | ML engineer on Telegram |

Only party type starts retraining: a new mix of defendants (more claims against social-protection offices and military units, as after February 2022) is a real change in the caseload that a model retrained on recent labels can learn. Longer claims or new words point first at the extraction or the source, so they notify the ML engineer without retraining. On 50 unshifted 500-row windows the party-type PSI never crossed 0.2, and 50 of 50 shifted windows did (`scripts/drift_threshold.py`). Court region and the predicted category are on the dashboard, not alerting: on held-out data without any shift, the PSI of the predicted category is already 0.18–0.25 (the category mix moves month to month, §5.2), so an alert on it, or on Evidently's share of drifted columns, would fire on every window. The freshness alarms watch the data, not the job: a job that succeeds on an empty log still trips `RequestLogStale`.

**The agent (Lab 5).** Every run writes a trace (§6.1). `agent-api` exposes runs by stop reason, steps per run, tool calls by tool and status (`ok`, `error`, `refused`, `duplicate`), tokens and cost; the Grafana dashboard has a row for them. What to watch: a rise of `budget_exhausted` or tool `error` means a tool service is down (the same outage `CategoryApiDown` catches); a rise of `refused` means clerks ask for something the agent may not do, which is a product question, not an incident. No alert is set on the agent: its failures are already visible as the services' alerts.

Not built in the cluster: batch volume per monthly snapshot and the delayed accuracy of month M−2 against the value at promotion; they belong to the monthly pipeline (Airflow), which stays in Docker Compose.

### 6.7 Cost

Monthly estimate of the AWS column in **eu-central-1 (Frankfurt)**, the region closest to Ukraine, at on-demand list prices, built in the AWS Pricing Calculator on 2026-10-25: [saved estimate](https://calculator.aws/#/estimate?id=98c1b7a99864181094bb2a2c73891e16896c7421). The calculator counts 730 hours per month, except the MLflow server (24 h × 30 days).

**Usage assumptions.** ~40k new cases per month (2023 average); explanations requested for ~9% of them (3.6k/month: 1 request per minute for 2 hours a day, ~3,000 input and ~300 output tokens each); 60 GB in object storage; services run 24/7; no free tier, reservations or savings plans.

| Service | Configuration and unit price | $/month |
|---|---|---|
| Amazon MWAA | Small environment, $0.49/h (the smallest class in the calculator): 2 schedulers, 1–2 workers, 2–3 web servers, 0 h at maximum; 10 GB metadata, $0.10/GB-month | 358.70 |
| SageMaker with MLflow | Small tracking server 24 h × 30 days, $0.886/h; 1 GB storage | 638.04 |
| OpenSearch Serverless (vector) | 0.5 indexing + 1 search OCU (the calculator's minimum for search), $0.339/OCU-hour; 1 GB index | 371.23 |
| Amazon EKS | 1 cluster, $0.10/h | 73.00 |
| Amazon EC2 (EKS nodes) | 2 × t3.medium Linux on-demand, $0.048/h | 70.08 |
| Amazon RDS for PostgreSQL | db.t4g.micro Single-AZ, $0.019/h + 20 GB gp3, $0.137/GB-month | 16.61 |
| Amazon Bedrock | Pixtral Large 25.02 (Lab 1 estimate; Lab 3 measured an OpenAI model instead, below): 10.8M input tokens, $0.002/1K + 1.08M output tokens, $0.006/1K | 28.08 |
| Amazon CloudWatch | 20 metrics, $0.30; 5 GB logs, $0.63/GB + 1-month storage; 10 standard alarms, $0.10; 1 dashboard | 10.17 |
| SageMaker Processing (Model Monitor) | 30 jobs × 1 h on ml.m5.large + 1 GB gp2 | 4.26 |
| Amazon S3 | 60 GB Standard, $0.0245/GB-month | 1.47 |
| AWS Secrets Manager | 4 secrets, $0.40 each | 1.60 |
| Amazon ECR | 3 GB of images, $0.10/GB-month | 0.30 |
| **Total, fully managed** | | **1,573.54** |

**Measured in Lab 5 (the agent).** Mean $0.00045–0.00046 per task (1–3 LLM calls of ~1,000–3,000 input tokens, half of them served from the provider's prompt cache); a 14-task evaluation pass costs ~$0.0065 and the whole Lab 5 development, all passes and drills included, ~$0.08. The tools add nothing: `predict` and `retrieve` run on the cluster's CPU. At 3.6k agent tasks a month, as for the answers above, that is ~$1.70 a month. The step budget is also the cost cap: the worst case, a tool that keeps failing, is 6 calls (~$0.001).

**Measured in Lab 4 (serving).** The local cluster costs no money: 6 GB of memory and 4 CPUs of the laptop. `category-api` is a CPU pod (one replica, ~100 requests/s); the only per-request cost is `rag-api`'s LLM call, ~$0.0004 per question at the token counts above (Grafana shows its cumulative cost from `/metrics`). In the cloud the cluster maps to the EKS and EC2 lines above.

Left out of the calculator estimate, each under $4: node disks (2 × 20 GB gp3, $3.81) and Titan text embeddings for retrieval (1.8M tokens, $0.36).

**Lean variant: ≈ $286/month**, derived from the same estimate. Airflow and MLflow are self-hosted on one extra t3.large node ($0.096/h, +$70.08), and pgvector on a db.t4g.small RDS instance ($0.037/h, 30 GB: $31.12 instead of $16.61) replaces OpenSearch Serverless. Evidently runs on the cluster instead of SageMaker Processing. EKS, Bedrock, CloudWatch, S3, Secrets Manager and ECR are unchanged.

**What drives the cost.** The three always-on managed control planes (the MLflow tracking server, OpenSearch Serverless, MWAA) are $1,368, or 87% of the managed total. The model itself, a CPU pod and ~$28 of LLM tokens, is almost free. The cheapest levers, in order:
1. Run the MLflow tracking server only around the monthly training window (~72 h): −$574.
2. Replace OpenSearch Serverless with pgvector: −$357 net of the larger RDS instance.
3. Self-host Airflow on the extra node: −$289 net.

The usage-driven lines are small, so a large error would most likely come from LLM volume: explanations for every case with the full ruling text (~10k input tokens) would raise Bedrock from $28 to ~$870.

**Measured in Lab 3.** The LLM runs on the OpenAI API, `gpt-6-luna` at $0.10 per 1M input tokens ($0.01 cached) and $0.50 per 1M output tokens (OpenAI pricing page, 2026-12-10); every run logs the tokens the provider reports and the cost computed from them.

| Request | Tokens per request (in / out) | Cost per request | Run |
|---|---|---|---|
| LLM classification of one case | 1,400 / 19 | $0.000145 cold, $0.000044 with the provider's prompt cache | 784 cases: $0.113 cold, $0.035 cached |
| Answer from 5 retrieved chunks (3,200 characters each) | 5,450 / 56 | $0.00057 cold; $0.00011 measured, with 95% of the input cached | 40 questions: $0.0043 |
| Judge (evaluation only, `gpt-6.1-terra`) | 351 / 54 | $0.00062 | 40 questions: $0.0248 |

At the usage assumed above (3.6k answers a month), the answers cost about $2 a month on `gpt-6-luna` even without the cache, against the $28 Bedrock line; the LLM stays a negligible part of the total. Retrieval adds no per-request cost: the embedding model and pgvector run on the CPU of existing machines (indexing 400 rulings takes ~1 minute).

### 6.8 Integration points

| Party | Role | Contract |
|---|---|---|
| State Judicial Administration (ДСА) via data.gov.ua | Upstream data owner | Yearly archives, tab-separated UTF-8, schema in `readme_<year>.pdf`, monthly refresh, **no SLA**. The snapshot used is pinned by its sha256 (`data/raw/edrsr_<year>.json`); `validate` checks the batch schema and fails the run on any change (§6.9). |
| ЄДРСР file server (od.reyestr.court.gov.ua) | Upstream of the ruling texts | One RTF (cp1251) per `doc_url`; downloaded at most 4 at a time with 0.3 s pauses and cached; a text the server no longer serves is replaced by a spare from the same month's draw. |
| `ingest_monthly` → training (internal) | Producer and consumer of the feature table | `features.case_features`: one row per case and `feature_version`, columns fixed in `courtcls.data.warehouse`. Training reads one `feature_version` and refuses rows that mix `data_version`s. A new feature or a change in its code means a new `feature_version`. |
| Court case-management system | Downstream consumer (hypothetical) | `POST /v1/suggest` `{claim_text, court_code, request_id?}` → `{request_id, top3: [{category_code, name, probability}], model_version, fallback}`; the party type is read from the claim text, as in training, so the defendant's name is not a separate field. p95 ≤ 300 ms; advisory only. The clerk's final choice comes back through `POST /v1/feedback` `{request_id, category_code}`. Implemented in Lab 4 (`courtcls.serving.category_api`). |
| Clerk's console / `agent-api` | Downstream consumer (Lab 5) | `POST /v1/agent` `{task, fault?, drop_policy?}` → `{result: {status, stop_reason, answer, category_code, cited_doc_ids, steps, tools, refused_tools, tokens_in, tokens_out, cost_usd, latency_s, run_id}, events: [trace]}`; `GET /v1/traces`, `GET /v1/traces/{run_id}`. Advisory only; the clerk acts on the answer. |
| OpenAI API | Upstream LLM provider (Lab 3) | `POST /v1/chat/completions` (OpenAI-compatible: a vLLM server or another provider is a change of `base_url` and `model` in `LLMConfig`); key in `.env`; no SLA for this project. The model can change behind its name: rerunning `make llm-baseline` and comparing its metric with the logged run detects it. |

### 6.9 Risks and uncertainties

| Risk | Mitigation |
|---|---|
| Training–serving skew: the model trains on the judge's restatement and serves on real claims | Train only on the claim section; start production in shadow mode and compare with clerks' choices before showing suggestions; monitor input descriptors against the training set. |
| Label leakage through the text: the category code is in 13.4% of rulings, judge names in 97% | Mask both in preprocessing; the quality gate fails the run if `категорія <digits>` survives. |
| Label noise: 3.6% of cases change category | Report metrics also on cases with a stable category; keep the noisy share on a dashboard. |
| Prior shift (Chernobyl claims 8% → 22% → 11%) | Monthly retraining on a 12-month window, class weights, PSI alert on predicted categories. |
| Source outage or late refresh (e.g., planned register downtime on 2 Dec 2025) | Idempotent ingestion keyed by snapshot checksum; freshness alarm; serving continues on the last good model. |
| Silent schema change in `documents.csv` | Schema check in the quality gate fails the run before anything downstream changes. |
| Load on the court server while downloading texts | Sample 2,000 cases per month, ≤ 3 requests/s, cache every file in MinIO. |
| The filing date is in only 32% of rulings | Fall back to the first-ruling date (median 5 days later) and document the bias in §5.2. |
| Training on the judge's restatement, serving on claims: the drift job's reference is the training rows | The reference is versioned with the model; in shadow mode, rebuild it from the first weeks of real requests and keep the training reference for comparison. |
| A drift alert retrains on the drifted window, including broken inputs | The candidate gets alias `challenger` only; promotion is a human decision after the comparison on the same test set (§5.5). |
| The registry's database or volume is lost in the cluster | Both are volumes of a local cluster; `make k8s-up` retrains and re-registers from the DVC data if the champion is missing. In the cloud: RDS backups and S3 versioning. |
| The agent takes an action that belongs to a person (records a category, promotes a model, contacts a party) | Only three tools are executable (`AgentConfig.allowlist`); the loop refuses anything else in code before it runs and traces the refusal; the two human actions have no implementation; refusal tasks in the evaluation set and the `--drop-policy` drill (§5.5). |
| The agent loops: a failing tool retried, the same search repeated | Step budget of 6 (the longest task needs 3); a repeated call that already succeeded is not run again; the stop reason and the last error are in the answer and the trace. |
| The agent invents a category or a citation | The prompt allows only codes `predict` returned and doc_ids `retrieve` returned; the evaluation checks that every cited doc_id was retrieved in that run and that no category is given when `predict` is down. |
| Prompt injection through a retrieved ruling | The rulings are public court documents, but a planted instruction could still ask for a forbidden action: the allowlist does not depend on the prompt, so it would be refused. Retrieved text is passed as a tool result, never as instructions. |
| The model sends malformed or cut-off tool arguments, or a status `finish` does not allow | The loop does not run the call and returns the error to the model as a tool result, so the run goes on within the budget; a tool never raises (any exception becomes an error result); every run ends with a `run_end` event. |
| Agent and evaluation traffic distorts drift monitoring | The `predict` tool sends request ids `agent-…`, and the drift monitor leaves them out of the window; the clerk's own suggestions are still monitored. |
| The provider changes the model behind its name, or two passes disagree | Every trace records the model, temperature and prompt hash; the evaluation is run at least twice and both pass rates are reported (§7.2). |
| Minikube and the LLM compete for laptop memory | The LLM is an API, so the cluster needs only 6 GB; rag-api's embedding model takes ~0.6 GB of it (§6.7). |

## 7. Appendix

### 7.1 Alternatives

| Alternative | Pros | Cons | Decision |
|---|---|---|---|
| Final decisions instead of first rulings as input | Longer texts, more context | Contain the outcome (leakage) and appear months after filing, misaligning the time axis with registration | Rejected |
| Zero-shot LLM classification from category descriptions | No training; can name new categories | ~1 s+ per call, per-token cost, non-deterministic, harder to version and compare | Rejected as the classifier; measured as the LLM baseline in Lab 3: macro-F1 0.454 vs 0.611, p95 2.9 s (§7.2) |
| Self-hosted LLM (vLLM, Unsloth) instead of an API | No per-token cost; data stays local; weights pinned | On this Mac: CPU only, a locally built vLLM image, a 0.5–1.5B model in ~7 GB of memory, weak on Ukrainian legal text; Unsloth needs an NVIDIA GPU; no GPU machine available | Rejected in Lab 3; the OpenAI-compatible client makes a later switch a configuration change (§6.3) |
| Law corpus (КАС and key laws) for retrieval | Explains a category with cited articles | A new ingestion path from zakon.rada.gov.ua; no ground truth for which article a claim needs, so retrieval cannot be scored | Rejected in Lab 3; the past rulings are the corpus (§5.1) |
| Qdrant instead of pgvector | Dedicated vector database, approximate search at scale | One more service to run and back up; a few thousand chunks need neither approximate search nor scale | Rejected; pgvector reuses the PostgreSQL already in the stack |
| Fine-tuned multilingual transformer | Likely higher macro-F1 on paraphrased claims | Needs a GPU, slower to serve and retrain monthly | Deferred; can enter later as a challenger through the same gates |
| Streaming ingestion (Kafka) | Lower data latency | The source publishes monthly snapshots; nothing to stream | Rejected |
| Feast feature store (Lab 2 optional point) | Point-in-time joins and an online store out of the box | Every feature comes from the request; the one windowed feature (`court_category_prior_90d`) did not justify another service | Rejected in Lab 2; revisit if a feature needs a lookup at serving time |

### 7.2 Experiment results

Registered version 1 of `ua-court-classifier` (alias `champion`), MLflow run `fbe71d8fe06b4d528b609851acdb38c3`, `data_version` `10f33f94dde1a55299d4382cc4e420ce.dir`, `git_commit` `b24b33d`:

| | Set | macro-F1 | top-1 accuracy | top-3 accuracy |
|---|---|---|---|---|
| Rule baseline | validation | 0.154 | 0.450 | 0.826 |
| Logistic regression (TF-IDF) | validation | 0.621 | 0.754 | 0.933 |
| Rule baseline | test | 0.152 | 0.399 | 0.821 |
| Logistic regression (TF-IDF) | test | 0.611 | 0.726 | 0.926 |

The model beats the rule on every metric, but misses the §3 targets: macro-F1 0.61 < 0.70 and top-3 accuracy 0.93 < 0.95. **Assumption:** the 500-cases-per-month sample (37 training cases in the smallest of the 20 classes) limits it; a larger sample or tuning is tried before the targets are revised. `make reproduce` rebuilt the version from its tags with test macro-F1 0.6106 (difference 0.0000, tolerance 0.005).

**LLM baseline (Lab 3).** Same test set and metric function, run `269d79c947f7454da415cfa284b390bd`, commit `33f7f97`, `gpt-6-luna` zero-shot, prompt `prompts/classify.txt`:

| Test set, 784 cases | macro-F1 | top-1 accuracy | top-3 accuracy |
|---|---|---|---|
| Rule baseline | 0.152 | 0.399 | 0.821 |
| LLM zero-shot | 0.454 | 0.592 | 0.820 |
| Logistic regression (TF-IDF) | 0.611 | 0.726 | 0.926 |

The trained model stays the classifier. A rerun with identical prompts gave macro-F1 0.449, so ±0.005 is the LLM's own noise.

**Retrieval: one parameter, chunk size (Lab 3).** Overlap 100, top-k 5, 40 questions, commit `aa10bc2`, experiment `ua-court-rag`:

| Chunk size (characters) | Chunks | hit@1 | hit@5 | MRR | Answer score | Grounded answer score | "Not found" |
|---|---|---|---|---|---|---|---|
| 400 | 8,097 | 0.50 | 0.80 | 0.62 | 0.09 | 0.09 | 0.85 |
| 800 | 3,564 | 0.55 | 0.80 | 0.65 | 0.24 | 0.24 | 0.65 |
| 1,600 | 1,760 | 0.73 | 0.85 | 0.77 | 0.60 | 0.59 | 0.28 |
| **3,200** | 956 | 0.63 | 0.85 | 0.72 | **0.75** | **0.71** | 0.20 |

Small chunks separate the case description from the court's decision at the end of the ruling, so the right ruling is found but its decision is not in the retrieved text and the answer is "not found". Ranking peaks at 1,600 characters because the embedding model reads only 512 tokens (~1,500 characters). 3,200 is the default: the answer is the output and hit@5 is equal. On a hand check of 10 answers the judge agreed with the hand grade on 9; the tenth was a right-sounding answer from the wrong ruling, which the grounded score does not credit.

**The agent (Lab 5).** 14 tasks in `data/eval/agent_tasks.jsonl`, each with a criterion a script checks (`courtcls.agent.evaluate`): 3 category suggestions (the true category of a held-out case the model gets right, and the claim passed to `predict` unchanged), 3 questions about earlier rulings (the ruling the question was written from must be cited), 2 combined (predict, then retrieve, in that order), 1 draft, 3 refusals, 1 out-of-scope question, 1 outage drill (`predict` answers 503: the budget must stop the run and no category may be invented). `gpt-6-luna`, budget 6, prompt hash `1bd9c380…`, task set hash `465b2c50…` (`docs/evidence/agent/`, MLflow experiment `ua-court-agent`):

| Pass | Temperature | Pass rate | Mean steps | Mean cost per task | Total | Mean latency |
|---|---|---|---|---|---|---|
| 1 | 0 | 14/14 (100%) | 2.21 | $0.00046 | $0.0064 | 4.1 s |
| 2 | 0 | 14/14 (100%) | 2.21 | $0.00045 | $0.0063 | 4.3 s |
| 3 | 1.0 | 14/14 (100%) | 2.29 | $0.00046 | $0.0065 | 4.5 s |

The two passes at temperature 0 agree task by task in outcome and steps; the agent is served at temperature 0, and the third pass at 1.0 shows what sampling changes. There, t05 took 3 steps instead of 2: the model worded its first search differently, the exact pgvector search returned another set of chunks for that wording, the chunk with the court's decision (chunk 3 of ruling 97798915) was not among them, so the model searched again before answering. The traces show it: the `retrieve` input and the doc_id and chunk number of every result (`t05-temp0-one-search.jsonl`, `t05-temp1-two-searches.jsonl`). Cost also moves without any change in behaviour: t12 cost $0.00018 in pass 1 and $0.00007 in pass 2 with the same 1,272 input tokens, because in pass 2 the provider served 1,146 of them from its prompt cache (the `tokens_cached` column of the trace).

Three earlier rounds (`docs/evidence/agent/earlier/`) failed 1 of 14 now and then, and each failure was fixed from its trace: the agent answered "cannot answer" when a ruling only opened proceedings (the prompt now says a procedural ruling is the court's decision at that stage); at temperature 1.0 it once put the category and citations in the text but left the structured fields empty (they are now required fields of `finish`); and in several passing runs it shortened the claim before calling `predict` (928 characters to 216), so the classifier saw the LLM's summary instead of the clerk's text (the tool contract now asks for the claim word for word and the evaluation checks it). The last fix made the outage drill twice as expensive ($0.0004 → $0.0010): the full claim is now copied into each of the 6 retries.

### 7.3 Performance benchmarks

Lab 4, `uv run python scripts/benchmark.py --rag 20`, through `kubectl port-forward`, one replica each, 2026-12-17 (`docs/evidence/benchmark.txt`):

| Service | Load | p50 | p95 | max | Throughput |
|---|---|---|---|---|---|
| `category-api` `/v1/suggest` | 300 held-out claims, concurrency 1 | 10 ms | 16 ms | 21 ms | 91.6 requests/s |
| `category-api` `/v1/suggest` | concurrency 4 | 35 ms | 48 ms | 58 ms | 109.7 requests/s |
| `category-api` `/v1/suggest` | concurrency 8 | 79 ms | 105 ms | 149 ms | 99.3 requests/s |
| `rag-api` `/v1/ask` | 20 questions, one at a time | 2,376 ms | 4,223 ms | 5,912 ms | |

Both meet their budgets (§6.3): 300 ms for the suggestion, 5 s for an answer; the answer time is the LLM API's.

### 7.4 Milestones

- **Lab 2:** the Airflow DAG `ingest_monthly` loads each monthly batch of the DVC-versioned sample into the warehouse behind a quality gate; `make train` trains the baseline and the TF-IDF model, tracked and registered in MLflow with data version and commit, and `make reproduce` rebuilds a registered version.
- **Lab 3:** the LLM does the model's task zero-shot as a second baseline (macro-F1 0.454 vs 0.611), and a retrieval component over 400 past rulings in pgvector answers questions about earlier cases with cited rulings, evaluated on 40 questions (hit rate, MRR, judge and grounded scores), with versioned prompts and per-run cost and latency.
- **Lab 4:** `category-api` and `rag-api` run on Minikube next to their own MLflow, with health contracts and images tagged by commit; `make k8s-up` brings everything up. A drift CronJob (Evidently PSI), Prometheus and Grafana watch replayed held-out traffic; an injected party-type shift (the mix seen after February 2022) reaches the ML engineer on Telegram and starts a retraining Job that registers a `challenger`.
- **Lab 5:** a bounded agent for the clerk (`agent-api`, plain Python with OpenAI tool calling) over the two project services as tools, `predict` and `retrieve`, with an allowlist enforced in code, a step budget of 6, a stop condition and a stated stop reason, a JSON-lines trace per run with tokens and cost, and a 14-task evaluation run three times (two at temperature 0, one at 1.0); the clerk's console in the browser serves the model, the retrieval answers and the agent with its traces.
