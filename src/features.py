"""
features.py  --  single source of truth for text cleaning and feature extraction
=================================================================================
Adaptive Detection of Evolving Language-Based Cyber Attacks  (sem-7 branch)

WHY THIS FILE EXISTS
--------------------
Before this module, the same feature code lived in three places
(feature_engineering.py, train_model.py, adaptive_experiment.py) and a fourth,
*different* copy lived in app.py.  That caused:

  1. Train/serve skew   - training computed hand-crafted features on CLEANED text,
                          the app computed them on RAW text, with smaller keyword lists.
  2. Dead features      - phrases such as "verify your account" can never appear in
                          text whose stopwords ("your") were removed, and obfuscation
                          patterns (digits, symbols, zero-width chars) can never appear
                          in text whose non-letters were stripped.
  3. Substring noise    - `'pin' in text` matched "shipping", `'win'` matched "window".
  4. Scale mismatch     - hand features were multiplied by hand-picked factors
                          (x5, x4, x2, x10) and stacked next to TF-IDF values < 1,
                          which cripples scale-sensitive models (Logistic Regression).

DESIGN DECISIONS
----------------
  * TF-IDF is computed on CLEANED text (stopwords removed, lemmatised).
  * Hand-crafted features are computed on RAW text, so phrases and obfuscation survive.
  * Keywords are matched with word boundaries (plus simple inflections: click ->
    clicks/clicked/clicking), never as raw substrings.
  * Each lexicon feature = number of DISTINCT lexicon terms present (same semantics as
    before, so it is bounded and independent of email length).
  * The old x5/x4/x2/x10 multipliers are replaced by a MaxAbsScaler fitted on the
    training data only.  Random Forest is unaffected by this; Logistic Regression / SVM
    become usable.
  * ONE object (FeatureBuilder) is fitted once, pickled, and used by training,
    experiments and the app, so skew cannot reappear.

The keyword lists below are copied UNCHANGED from train_model.py (the lists that
produced the reported results).  Improving / de-correlating them from the labelling
rules is a separate step (the "circularity" fix) and deliberately NOT done here.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import warnings
from functools import lru_cache
from typing import Dict, List, Sequence

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MaxAbsScaler

# =============================================================================
# 1. LEXICONS  (copied unchanged from train_model.py)
# =============================================================================

URGENCY_WORDS = [
    'urgent', 'immediately', 'now', 'hurry', 'fast', 'quickly',
    'limited', 'expire', 'deadline', 'asap', 'instant', 'critical',
    'emergency', 'act now', 'last chance', 'final notice',
]
FEAR_WORDS = [
    'blocked', 'suspended', 'terminated', 'closed', 'illegal', 'lawsuit',
    'arrested', 'virus', 'hacked', 'compromised', 'stolen', 'fraud',
    'unauthorized', 'suspicious', 'alert', 'warning', 'danger', 'locked',
]
AUTHORITY_WORDS = [
    'bank', 'rbi', 'sbi', 'hdfc', 'icici', 'government', 'police', 'irs',
    'fbi', 'ceo', 'manager', 'admin', 'official', 'support', 'helpdesk',
    'microsoft', 'apple', 'paypal', 'amazon', 'netflix', 'google',
    'security team', 'it department', 'income tax',
]
GREED_WORDS = [
    'free', 'win', 'winner', 'prize', 'reward', 'bonus', 'lottery', 'million',
    'cash', 'money', 'earn', 'investment', 'profit', 'guaranteed', 'offer',
    'discount', 'congratulation', 'selected', 'commission', 'inheritance',
    'transfer funds', 'unclaimed', 'claim now',
]
CREDENTIAL_WORDS = [
    'password', 'username', 'login', 'credential', 'verify', 'verification',
    'confirm', 'otp', 'pin', 'ssn', 'credit card', 'account number', 'cvv',
    'expiry', 'bank detail', 'card detail', 'authentication', 'passcode',
    'security code', 'access code', 'secret',
]
LINK_WORDS = [
    'click', 'link', 'http', 'www', 'download', 'attachment', 'open', 'visit',
    'follow', 'tap', 'access', 'install', 'exe', 'apk', 'zip', 'update now',
]
PHISHING_PHRASES = [
    "verify your account", "click here to verify", "account will be suspended",
    "confirm your details", "update your information", "immediate action required",
    "validate your account", "confirm your login", "upload your credentials",
    "enter your password", "provide your otp", "share your otp",
]
SUBTLE_ATTACK_PHRASES = [
    "as discussed", "to proceed", "to continue", "no rush but", "when you can",
    "kindly provide", "please confirm", "as per our records", "on behalf of",
]

# Order matters: it defines the column order of the hand-crafted feature block
# (same order as the original extract_psych_features).
LEXICONS: Dict[str, List[str]] = {
    'credential_words': CREDENTIAL_WORDS,
    'authority_words': AUTHORITY_WORDS,
    'link_words': LINK_WORDS,
    'phishing_phrases': PHISHING_PHRASES,
    'subtle_phrases': SUBTLE_ATTACK_PHRASES,
    'fear_words': FEAR_WORDS,
    'urgency_words': URGENCY_WORDS,
    'greed_words': GREED_WORDS,
}

# --- Attack-pattern regexes ---------------------------------------------------
# MIXED / SUBTLE / CONTEXT are unchanged from train_model.py.
# OBFUSCATION: patterns 3, 4 and 6 are TIGHTENED because they were written for
# cleaned text (where they could never fire) and are far too noisy on raw text:
#   3. "8+ hex chars"      matched every 8+ digit number (phone / order numbers)
#      -> now requires BOTH a digit and an a-f letter.
#   4. "20+ base64 chars"  matched any long URL path or long word
#      -> now requires lowercase + uppercase + digit (base64-like), 24+ chars.
#   6. "same char x5"      matched "-----", "=====", "1000000"
#      -> now letters only ("freeeeeee").
# Inline (?i:...) is used where case-insensitivity is wanted, because patterns 4 and 6
# need real case sensitivity.
OBFUSCATION_PATTERNS = [
    r'(?i:[0-9@$!]{2,}[a-z]{1,3}[0-9@$!]{2,})',
    r'(?i:\b[a-z]*[0-9]+[a-z]+[0-9]+[a-z]*\b)',
    r'(?i:\b(?=[a-f0-9]*[a-f])(?=[a-f0-9]*[0-9])(?:[a-f0-9]{2}){4,}[a-f0-9]?\b)',
    r'\b(?=[A-Za-z0-9+/]*[0-9])(?=[A-Za-z0-9+/]*[a-z])(?=[A-Za-z0-9+/]*[A-Z])[A-Za-z0-9+/]{24,}={0,2}',
    '\u200b|\u200c|\u200d|\ufeff',
    r'([A-Za-z])\1{4,}',
    r'(?i:\b(?:v3rify|s3cur|acc0unt|cl1ck|fr33)\b)',
]
# The ORIGINAL obfuscation patterns, kept only so tests can show how noisy they are on raw text.
_LEGACY_OBFUSCATION_PATTERNS = [
    r'[0-9@$!]{2,}[a-z]{1,3}[0-9@$!]{2,}',
    r'\b[a-z]*[0-9]+[a-z]+[0-9]+[a-z]*\b',
    r'(?:[a-f0-9]{2}){4,}',
    r'[A-Za-z0-9+/]{20,}={0,2}',
    r'\u200b|\u200c|\u200d|\ufeff',
    r'(.)\1{4,}',
    r'\b(?:v3rify|s3cur|acc0unt|cl1ck|fr33)\b',
]
MIXED_SIGNAL_PATTERNS = [
    r'\b(trusted|verified|official|secure|legitimate)\b',
    r'\b(urgent|immediately|act now|expire|suspend)\b',
    r'\b(limited time|last chance|final notice)\b',
    r'\b(confirm|validate|update).{0,30}(account|info)\b',
    r'\b(bank|paypal|amazon|apple).{0,20}(verify|login|secure)\b',
]
SUBTLE_MANIPULATION_PATTERNS = [
    r'\b(you have been selected|specially chosen|exclusive offer)\b',
    r'\b(as a valued|dear customer|dear friend|dear member)\b',
    r'\b(just for you|you deserve|congratulations)\b',
    r'\b(only a few left|running out|almost gone)\b',
    r'\b(as per our records|our system (detected|noticed))\b',
    r'\b(on behalf of|authorized by|in partnership with)\b',
    r'\b(no strings attached|completely free|risk.?free)\b',
]
CONTEXT_ATTACK_PATTERNS = [
    r'\b(wire transfer|bank (transfer|account)|routing number|swift code)\b',
    r'\b(irs|tax refund|tax return|stimulus|government (grant|payment))\b',
    r'\b(legal action|lawsuit|court order|warrant|law enforcement)\b',
    r'\b(arrest|detained|penalty|fine|violation)\b',
    r'\b(covid|pandemic|vaccine|health (alert|warning|crisis))\b',
    r'\b(medical (record|bill|emergency)|insurance (claim|expired))\b',
    r'\b(job offer|hiring|employment|hr department|payroll)\b',
    r'\b(remote work|work from home|salary|interview)\b',
    r'\b(natural disaster|flood|earthquake|relief (fund|payment))\b',
    r'\b(charity|nonprofit|humanitarian|emergency fund)\b',
]
ATTACK_PATTERN_GROUPS = {
    'obfuscation': (OBFUSCATION_PATTERNS, 0),
    'mixed_signal': (MIXED_SIGNAL_PATTERNS, re.IGNORECASE),
    'subtle_manipulation': (SUBTLE_MANIPULATION_PATTERNS, re.IGNORECASE),
    'context_attack': (CONTEXT_ATTACK_PATTERNS, re.IGNORECASE),
}

#HAND_FEATURE_NAMES: List[str] = list(LEXICONS.keys()) + list(ATTACK_PATTERN_GROUPS.keys())
# Option A: lexicons that the labelling rules in preprocess.py also use are NOT given to the model
LABEL_OVERLAP_LEXICONS = ['credential_words', 'authority_words', 'link_words', 'phishing_phrases',
                          'fear_words', 'urgency_words', 'greed_words']
MODEL_LEXICONS = [k for k in LEXICONS if k not in LABEL_OVERLAP_LEXICONS]

# Option B: style features that do not come from the labelling keywords
USE_STYLE_FEATURES = False   # style features reveal the data source (99% in diagnostics), so they are off
STYLE_FEATURE_NAMES = ['upper_ratio', 'exclaim_count', 'digit_ratio', 'log_length',
                       'url_count', 'email_count', 'avg_word_len', 'symbol_ratio']

HAND_FEATURE_NAMES: List[str] = (MODEL_LEXICONS + list(ATTACK_PATTERN_GROUPS.keys())
                                 + (STYLE_FEATURE_NAMES if USE_STYLE_FEATURES else []))

# Hand-crafted features are computed on at most this many characters of raw text
# (keeps regex time bounded on pathological 100k-char emails).
MAX_HAND_CHARS = 20_000


def _lexicon_hash() -> str:
    payload = json.dumps(
        {
            'lex': LEXICONS,
            'atk': {k: v[0] for k, v in ATTACK_PATTERN_GROUPS.items()},
        },
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode('utf-8')).hexdigest()[:12]


LEXICON_HASH = _lexicon_hash()

# =============================================================================
# 2. TEXT CLEANING  (for TF-IDF only)
# =============================================================================

_NLP = {}


def _nlp():
    from pathlib import Path
    """Load NLTK resources from a project-local directory, downloading if missing."""
    if not _NLP:
        import nltk

        project_root = Path(__file__).resolve().parents[1]
        nltk_dir = project_root / "nltk_data"
        nltk_dir.mkdir(parents=True, exist_ok=True)

        nltk.data.path.insert(0, str(nltk_dir))

        resources = {
            "corpora/stopwords": "stopwords",
            "corpora/wordnet": "wordnet",
            "corpora/omw-1.4": "omw-1.4",
        }

        for resource_path, package in resources.items():
            try:
                nltk.data.find(resource_path)
            except LookupError:
                success = nltk.download(
                    package,
                    download_dir=str(nltk_dir),
                    quiet=True,
                )
                if not success:
                    raise RuntimeError(
                        f"Unable to download NLTK resource: {package}"
                    )

        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer

        sw = set(stopwords.words("english"))
        lem = WordNetLemmatizer()
        lem.lemmatize("tests")

        _NLP["sw"] = sw
        _NLP["lem"] = lem

    return _NLP["sw"], _NLP["lem"]


@lru_cache(maxsize=300_000)
def _lemma(word: str) -> str:
    return _nlp()[1].lemmatize(word)


def clean_text(text) -> str:
    """Identical to the cleaning used in preprocess.py (the version that built the dataset)."""
    if not isinstance(text, str):
        return ''
    sw, _ = _nlp()
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', ' urltoken ', text)
    text = re.sub(r'\S+@\S+', ' emailtoken ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return ' '.join(_lemma(w) for w in text.split() if w not in sw and len(w) > 2)


# =============================================================================
# 3. HAND-CRAFTED FEATURES  (computed on RAW text)
# =============================================================================

_INFLECTION = r'(?:s|es|ed|d|ing)?'


def _compile_lexicon(terms: Sequence[str]) -> re.Pattern:
    """One alternation per lexicon; longest terms first; word boundaries; simple inflections."""
    parts = sorted(terms, key=len, reverse=True)
    alt = '|'.join(r'\s+'.join(re.escape(tok) for tok in t.split()) for t in parts)
    return re.compile(r'\b(' + alt + r')' + _INFLECTION + r'\b', re.IGNORECASE)


_LEX_RX = {name: _compile_lexicon(terms) for name, terms in LEXICONS.items()}
_ATTACK_RX = {
    name: [re.compile(p, flags) for p in pats]
    for name, (pats, flags) in ATTACK_PATTERN_GROUPS.items()
}


def _as_text(t) -> str:
    return t[:MAX_HAND_CHARS] if isinstance(t, str) else ''


def lexicon_hits(text: str) -> Dict[str, List[str]]:
    """Distinct lexicon terms found in `text`, per lexicon (also used for explanations)."""
    text = _as_text(text)
    out = {}
    for name, rx in _LEX_RX.items():
        found = {re.sub(r'\s+', ' ', m.group(1).lower()) for m in rx.finditer(text)}
        out[name] = sorted(found)
    return out


def _score_to_class(count: int) -> int:
    if count == 0:
        return 0
    if count <= 2:
        return 1
    if count <= 4:
        return 2
    return 3


def attack_pattern_scores(text: str) -> Dict[str, int]:
    """Ordinal 0-3 score per attack-pattern group (based on how many of its patterns match)."""
    text = _as_text(text)
    return {
        name: _score_to_class(sum(1 for rx in rxs if rx.search(text)))
        for name, rxs in _ATTACK_RX.items()
    }


_URL_RX = re.compile(r'http\S+|www\.\S+', re.IGNORECASE)
_EMAIL_RX = re.compile(r'\S+@\S+')


def style_features(t: str) -> List[float]:
    """Writing-style features (not derived from the labelling keywords)."""
    n = len(t)
    if not t.strip():
        return [0.0] * len(STYLE_FEATURE_NAMES)
    letters = sum(c.isalpha() for c in t)
    upper = sum(c.isupper() for c in t)
    digits = sum(c.isdigit() for c in t)
    symbols = sum(not (c.isalnum() or c.isspace()) for c in t)
    words = t.split()
    avg_wl = sum(len(w) for w in words) / len(words) if words else 0.0
    return [upper / max(letters, 1), float(t.count('!')), digits / n, math.log1p(n),
            float(len(_URL_RX.findall(t))), float(len(_EMAIL_RX.findall(t))),
            avg_wl, symbols / n]


def hand_features(raw_texts: Sequence) -> np.ndarray:
    """(n, 13) UNSCALED hand-crafted features, column order = HAND_FEATURE_NAMES."""
    rows = []
    for t in raw_texts:
        t = _as_text(t)
        hits = lexicon_hits(t)
        counts = [len(hits[k]) for k in MODEL_LEXICONS]
        atk = list(attack_pattern_scores(t).values())
        rows.append(counts + atk + (style_features(t) if USE_STYLE_FEATURES else []))
    return np.asarray(rows, dtype=float).reshape(len(rows), len(HAND_FEATURE_NAMES))


def explain(raw_text: str) -> Dict[str, object]:
    """Human-readable indicators for the app: matched terms + attack-pattern levels."""
    hits = lexicon_hits(raw_text)
    return {
        'matched_terms': {k: v for k, v in hits.items() if v},
        'attack_pattern_levels': attack_pattern_scores(raw_text),
    }


# =============================================================================
# 4. FEATURE BUILDER  (fit once on training data, reuse everywhere)
# =============================================================================

def _as_list(raw_texts) -> list:
    if isinstance(raw_texts, str):
        return [raw_texts]
    return list(raw_texts)


class FeatureBuilder:
    """
    raw text  ->  [ TF-IDF(cleaned text) | scaled hand-crafted features ]

    Fit on TRAINING data only.  The same fitted object (pickled with joblib) must be
    used for evaluation, for the adaptive experiment, and inside the Streamlit app.
    """

    def __init__(self, max_features: int = 10_000, ngram_range=(1, 2), min_df: int = 2,
                 max_df: float = 0.95, sublinear_tf: bool = True,
                 scale_hand_features: bool = True):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        self.sublinear_tf = sublinear_tf
        self.scale_hand_features = scale_hand_features

    # ---- fitting -----------------------------------------------------------
    def fit_transform(self, raw_texts):
        raw = _as_list(raw_texts)
        cleaned = [clean_text(t) for t in raw]
        H = hand_features(raw)
        self.tfidf_ = TfidfVectorizer(
            max_features=self.max_features, ngram_range=self.ngram_range,
            min_df=self.min_df, max_df=self.max_df, sublinear_tf=self.sublinear_tf,
        )
        X_tfidf = self.tfidf_.fit_transform(cleaned)
        self.scaler_ = MaxAbsScaler().fit(H)
        self.lexicon_hash_ = LEXICON_HASH
        self.n_tfidf_ = X_tfidf.shape[1]
        return self._combine(X_tfidf, H)

    def fit(self, raw_texts):
        self.fit_transform(raw_texts)
        return self

    # ---- inference ---------------------------------------------------------
    def transform(self, raw_texts):
        self._check_fitted()
        raw = _as_list(raw_texts)
        cleaned = [clean_text(t) for t in raw]
        return self._combine(self.tfidf_.transform(cleaned), hand_features(raw))

    def _combine(self, X_tfidf, H):
        if self.scale_hand_features:
            H = self.scaler_.transform(H)
        return hstack([X_tfidf, csr_matrix(H)]).tocsr()

    def _check_fitted(self):
        if not hasattr(self, 'tfidf_'):
            raise RuntimeError('FeatureBuilder is not fitted yet.')
        if getattr(self, 'lexicon_hash_', None) != LEXICON_HASH:
            warnings.warn(
                'Keyword lexicons changed since this FeatureBuilder was fitted '
                f'({self.lexicon_hash_} -> {LEXICON_HASH}). Refit before trusting results.',
                stacklevel=3,
            )

    # ---- introspection (needed for feature-importance analysis) --------------
    @property
    def feature_names_(self) -> List[str]:
        self._check_fitted()
        return list(self.tfidf_.get_feature_names_out()) + [f'hand::{n}' for n in HAND_FEATURE_NAMES]

    def hand_feature_slice(self) -> slice:
        """Column slice of the hand-crafted block inside the output matrix."""
        self._check_fitted()
        return slice(self.n_tfidf_, self.n_tfidf_ + len(HAND_FEATURE_NAMES))