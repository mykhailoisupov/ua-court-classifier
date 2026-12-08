"""Every name, path and parameter of the project in one place.

Each training run logs its TrainConfig to MLflow (one parameter per field, plus config.json),
so a registered version shows the settings it was trained with.
"""

from dataclasses import dataclass, field
from pathlib import Path

# MLflow
EXPERIMENT = "ua-court-classifier"      # experiment every training run is logged to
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
