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
MODEL_NAME = "ua-court-classifier"      # registered model
CHAMPION = "champion"                   # alias of the version in use; serving loads it

# Data
DVC_FILE = Path("data/raw/sample.dvc")  # holds the data version (the DVC hash of data/raw/sample)
SAMPLE_DIR = Path("data/raw/sample")    # one parquet file per month
FEATURE_VERSION = "v1"                  # rows of features.case_features to write and to train on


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
class LLMBaselineConfig:    # llm_baseline: the LLM does the model's task, zero-shot
    llm: LLMConfig = field(default_factory=LLMConfig)
    prompt: str = "prompts/classify.txt"
    categories: str = "prompts/categories.tsv"  # code and full name of the 21 classes
    max_claim_chars: int = 4000     # the claim is cut here (median 2,500, 90th percentile 8,600)
    max_tokens: int = 60


@dataclass
class RetrievalConfig:      # rag: corpus -> chunks -> embeddings -> pgvector -> top-k
    corpus_docs: int = 400          # training-period rulings, sampled with the seed
    chunk_size: int = 1600          # characters per chunk (sweep 400/800/1600/3200: README)
    overlap: int = 100              # characters shared by neighbouring chunks
    embedding_model: str = "intfloat/multilingual-e5-small"     # 384 dimensions, CPU
    query_prefix: str = "query: "       # e5 models are trained with these two prefixes
    passage_prefix: str = "passage: "
    top_k: int = 5
    seed: int = 20261103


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
