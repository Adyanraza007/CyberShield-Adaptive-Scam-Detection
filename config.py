import os

# CYBERSHIELD_BASE_DIR lets the smoke tests redirect all data/model/report paths to a temp folder.
BASE_DIR = os.environ.get("CYBERSHIELD_BASE_DIR") or os.path.dirname(os.path.abspath(__file__))

# Data paths
RAW_DATA_DIR       = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
SPLITS_DIR         = os.path.join(BASE_DIR, "data", "splits")

# Model paths
MODELS_DIR         = os.path.join(BASE_DIR, "models")
MODEL_PATH         = os.path.join(MODELS_DIR, "model.pkl")
# DEPRECATED: replaced by the FeatureBuilder pickles below (kept so old imports do not break)
VECTORIZER_PATH    = os.path.join(MODELS_DIR, "vectorizer.pkl")
FEATURE_BUILDER_PATH         = os.path.join(MODELS_DIR, "feature_builder.pkl")
FEATURE_BUILDER_ADAPTED_PATH = os.path.join(MODELS_DIR, "feature_builder_adapted.pkl")
MODEL_ADAPTED_PATH           = os.path.join(MODELS_DIR, "model_adapted.pkl")
LABEL_ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.pkl")

# Output paths
REPORTS_DIR        = os.path.join(BASE_DIR, "outputs", "reports")
SCREENSHOTS_DIR    = os.path.join(BASE_DIR, "outputs", "screenshots")

# Dataset filenames
FINAL_DATASET      = os.path.join(PROCESSED_DATA_DIR, "final_clean_dataset.csv")
T1_TRAIN           = os.path.join(SPLITS_DIR, "T1_train.csv")
T2A_DRIFT          = os.path.join(SPLITS_DIR, "T2a_drift.csv")
T2B_TEST           = os.path.join(SPLITS_DIR, "T2b_test.csv")

# Attack categories (7 classes)
CATEGORIES = [
    "safe",
    "phishing",
    "urgency_manipulation",
    "authority_impersonation",
    "financial_scam",
    "malware_suspicious_link",
    "credential_theft"
]

# Model parameters
RANDOM_STATE = 42
TEST_SIZE    = 0.2
MAX_FEATURES = 10000

# One set of Random Forest hyper-parameters shared by train_model.py and adaptive_experiment.py
# (they previously differed: min_samples_leaf=2 in one, default in the other, which alone moved
# accuracy by ~1 point and made the two reported numbers incomparable).
RF_PARAMS = dict(n_estimators=200, max_depth=None, min_samples_leaf=2,
                 random_state=RANDOM_STATE, n_jobs=-1)