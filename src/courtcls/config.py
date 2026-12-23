"""Every name, path and parameter of the project in one place.

Each training run logs its TrainConfig to MLflow (one parameter per field, plus config.json),
so a registered version shows the settings it was trained with. The LLM runs log
LLMBaselineConfig or RagConfig the same way.
"""

from dataclasses import dataclass, field
from pathlib import Path

# MLflow
EXPERIMENT = "ua-court-classifier"      # experiment of every training run and the LLM baseline
RAG_EXPERIMENT = "ua-court-rag"         # experiment of the retrieval evaluation runs
SEARCH_EXPERIMENT = "ua-court-model-search"     # candidate models compared on validation
MODEL_NAME = "ua-court-classifier"      # registered model
CHAMPION = "champion"                   # alias of the version in use; serving loads it

# Data
DVC_FILE = Path("data/raw/sample.dvc")  # holds the data version (the DVC hash of data/raw/sample)
SAMPLE_DIR = Path("data/raw/sample")    # one parquet file per month
FEATURE_VERSION = "v2"                  # text rules the pipeline and new models use (data/text.py)


@dataclass
class QualityConfig:    # pipeline.quality_check: a failing batch never reaches the features
    min_rows: int = 100
    max_empty_claim_rate: float = 0.02  # share of claims whose claim section was not found


QUALITY = QualityConfig()


@dataclass
class SplitConfig:      # train.split: [start, end) of the event date; a set keeps only cases
    train: tuple[str, str] = ("2000-01-01", "2021-10-01")       # published before its end
    val: tuple[str, str] = ("2021-10-01", "2022-01-01")
    test: tuple[str, str] = ("2022-01-01", "2022-03-01")


@dataclass
class BacktestConfig:   # search --backtest: train on everything before a window, score the window
    windows: tuple[tuple[str, str], ...] = (("2021-04-01", "2021-07-01"),
                                            ("2021-07-01", "2021-10-01"),
                                            ("2021-10-01", "2022-01-01"))   # the last = validation


@dataclass
class LabelConfig:      # train.add_labels
    n_classes: int = 20             # the most frequent categories of the training period ...
    other: str = "other"            # ... every other category becomes this class


@dataclass
class FeatureConfig:    # model.model_pipeline: the columns the model reads
    text: str = "claim_text"
    categorical: tuple[str, ...] = ("defendant_type", "court_code")    # one-hot encoded


@dataclass
class TfidfConfig:      # model.model_pipeline: one TfidfVectorizer over the claim text
    analyzer: str = "word"          # word | char_wb (character pieces inside words)
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int = 2                 # ignore terms seen in fewer claims
    max_features: int = 50_000      # keep the most frequent terms
    sublinear_tf: bool = True       # 1 + log(count) instead of the raw count


@dataclass
class LogRegConfig:     # model.model_pipeline: multinomial logistic regression
    C: float = 5.0                  # inverse regularisation strength: higher = closer fit to train
    class_weight: str = "balanced"  # rare categories weigh more, so they are not ignored
    max_iter: int = 3000


@dataclass
class SvmConfig:        # model "svm": linear SVM, probabilities by sigmoid calibration
    C: float = 0.5
    class_weight: str = "balanced"
    calibration_folds: int = 3


@dataclass
class NbConfig:         # model "cnb": complement naive Bayes
    alpha: float = 0.3


@dataclass
class EmbedConfig:      # block "embed": sentence embedding of the claim (rag dependency group)
    model: str = "intfloat/multilingual-e5-small"
    prefix: str = "query: "
    max_tokens: int = 512           # the claim is cut to its first max_tokens tokens


@dataclass
class ReproduceConfig:  # reproduce: when a rebuilt version counts as the same
    metric: str = "model_test_macro_f1"
    tolerance: float = 0.005        # allowed |reproduced - registered|


@dataclass
class TrainConfig:
    seed: int = 20261103
    feature_version: str = FEATURE_VERSION
    split: SplitConfig = field(default_factory=SplitConfig)
    labels: LabelConfig = field(default_factory=LabelConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    words: TfidfConfig = field(default_factory=TfidfConfig)     # single words and word pairs
    chars: TfidfConfig = field(default_factory=lambda: TfidfConfig(    # 3-5 letter pieces:
        analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=100_000))  # word endings
    logreg: LogRegConfig = field(default_factory=LogRegConfig)
    # The model: its input blocks (words, chars, cats, embed) and its classifier: logreg, svm, cnb,
    # or vote (soft vote of logreg on the tf-idf blocks and logreg on embed + cats). The default is
    # the registered model; courtcls.training.search compares the others.
    model: str = "logreg"
    blocks: tuple[str, ...] = ("words", "chars", "cats")
    svm: SvmConfig = field(default_factory=SvmConfig)
    nb: NbConfig = field(default_factory=NbConfig)
    embed: EmbedConfig = field(default_factory=EmbedConfig)
    reproduce: ReproduceConfig = field(default_factory=ReproduceConfig)


# LLM component. The API key is read from the environment variable named here (.env), never
# from this file. Any OpenAI-compatible server works: change base_url and model (a vLLM server,
# a Databricks serving endpoint).

@dataclass
class LLMConfig:
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    model: str = "gpt-6-luna"
    reasoning_effort: str = "none"  # no hidden reasoning tokens; "" for servers without it
    temperature: float = 0.0
    seed: int = 20261103
    price_in: float = 0.10          # USD per 1M input tokens (OpenAI pricing page, 2026-12-10)
    price_cached_in: float = 0.01   # USD per 1M input tokens served from the provider's cache
    price_out: float = 0.50         # USD per 1M output tokens
    workers: int = 8                # requests in parallel
    timeout_s: float = 60.0
    max_retries: int = 3


def judge_llm() -> LLMConfig:   # a stronger model than the answering one writes and grades
    return LLMConfig(model="gpt-6.1-terra", price_in=1.00, price_cached_in=0.05, price_out=5.00)


@dataclass
class LLMBaselineConfig:    # llm.baseline: the LLM does the model's task, zero-shot
    llm: LLMConfig = field(default_factory=LLMConfig)
    prompt: str = "prompts/classify.txt"
    categories: str = "prompts/categories.tsv"  # code and full name of the 21 classes
    max_claim_chars: int = 4000     # the claim is cut here (median 2,500, 90th percentile 8,600)
    max_tokens: int = 60


@dataclass
class RetrievalConfig:      # rag: corpus -> chunks -> embeddings -> pgvector -> top-k
    corpus_docs: int = 400          # training-period rulings, sampled with the seed
    chunk_size: int = 3200          # characters per chunk (sweep 400/800/1600/3200: README)
    overlap: int = 100              # characters shared by neighbouring chunks
    embedding_model: str = "intfloat/multilingual-e5-small"     # 384 dimensions, CPU
    query_prefix: str = "query: "       # e5 models are trained with these two prefixes
    passage_prefix: str = "passage: "
    top_k: int = 5
    seed: int = 20261103
    feature_version: str = "v2"     # text rules of the corpus (v1 = the first index, af78c5af3118)


@dataclass
class RagConfig:            # rag_questions and rag_eval
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)           # answers the question
    judge: LLMConfig = field(default_factory=judge_llm)         # grades the answer
    generator: LLMConfig = field(default_factory=judge_llm)     # writes the evaluation set
    questions: str = "data/eval/rag_questions.jsonl"
    n_questions: int = 40
    question_prompt: str = "prompts/rag_question.txt"
    answer_prompt: str = "prompts/rag_answer.txt"
    judge_prompt: str = "prompts/rag_judge.txt"
    question_doc_chars: int = 8000  # the ruling text the generator sees is cut here
    answer_max_tokens: int = 300
    judge_max_tokens: int = 150
    question_max_tokens: int = 400


# Serving and monitoring. The services and jobs read these defaults; inside the cluster the
# ConfigMap `courtcls-config` sets the addresses (MLFLOW_TRACKING_URI, WAREHOUSE_URL, ...) and
# MODEL_ALIAS as environment variables, and the Secret sets the passwords and the API key.

@dataclass
class ServingConfig:    # serving.category_api and serving.rag_api
    model_name: str = MODEL_NAME
    alias: str = CHAMPION           # env MODEL_ALIAS; promotion = moving this alias
    load_retry_s: float = 15.0      # the model is missing: stay not ready, retry after this
    monitor_dir: str = "monitoring-data"    # env MONITOR_DIR: request log, labels, reports
    categories: str = "prompts/categories.tsv"


@dataclass
class MonitorConfig:    # monitoring.drift: the current window against the reference window
    experiment: str = "ua-court-monitoring"     # one MLflow run per window, with the HTML report
    min_rows: int = 500             # fewer requests since the last window: wait for more
    method: str = "psi"             # population stability index for every column
    threshold: float = 0.2          # PSI above which a column counts as drifted (README, "Drift")
    alert_column: str = "defendant_type"    # its PSI fires the retraining alert (Prometheus rule)
    numerical: tuple[str, ...] = ("claim_chars", "oov_rate")
    categorical: tuple[str, ...] = ("defendant_type", "court_region", "prediction")
    quality_hours: int = 24         # labelled requests of the last N hours give the quality metrics
    retrain_hours: int = 24         # labelled requests of the last N hours: the new data
    new_holdout_share: float = 0.3  # the latest share of them scores both models, not trained on


# Agent: a bounded tool-calling loop over the two services (courtcls.agent). Inside the cluster
# the ConfigMap sets CATEGORY_API_URL, RAG_API_URL and AGENT_TRACE_DIR.

@dataclass
class AgentConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)    # plans and writes the answer
    system_prompt: str = "prompts/agent_system.txt"
    tasks: str = "data/eval/agent_tasks.jsonl"          # the evaluation set
    experiment: str = "ua-court-agent"      # one MLflow run per evaluation pass
    # The step budget: one step = one LLM call and the tool call it asks for. Every task in the
    # evaluation set needs at most 3 (predict, retrieve, finish); 6 leaves room for one retry of
    # each tool and stops a loop that keeps retrying a failing tool after 6 calls.
    max_steps: int = 6
    # The only tools the loop executes. Every other tool in the catalogue (tools.CATALOGUE) is
    # an action for a human, design doc 5.5: a call to it is refused and written to the trace.
    allowlist: tuple[str, ...] = ("predict", "retrieve", "finish")
    max_tokens: int = 700           # per LLM call
    retrieve_k: int = 5             # chunks the retrieve tool returns by default
    retrieve_chars: int = 1200      # each chunk is cut here (tokens are the cost)
    tool_timeout_s: float = 30.0
    category_api_url: str = "http://localhost:8000"     # env CATEGORY_API_URL
    rag_api_url: str = "http://localhost:8001"          # env RAG_API_URL
    trace_dir: str = "traces/agent"     # env AGENT_TRACE_DIR: one JSON-lines file per run
