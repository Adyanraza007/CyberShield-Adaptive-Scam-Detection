from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sentence_transformers import SentenceTransformer

from src.features import FeatureBuilder, _as_list


class HybridFeatureBuilder:
    """
    Combines existing TF-IDF + handcrafted features
    with MiniLM sentence embeddings.

    Output:
        [TF-IDF | handcrafted | MiniLM embeddings]
    """

    def __init__(
        self,
        max_features=10000,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        device="cuda",
        batch_size=64,
    ):
        self.base_builder = FeatureBuilder(
            max_features=max_features
        )
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.embedding_model = None

    def _load_transformer(self):
        if self.embedding_model is None:
            self.embedding_model = SentenceTransformer(
                self.model_name,
                device=self.device,
            )

    def _encode(self, raw_texts):
        self._load_transformer()

        texts = [
            text if isinstance(text, str) else ""
            for text in raw_texts
        ]

        embeddings = self.embedding_model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return embeddings.astype(np.float32)

    def fit_transform(self, raw_texts):
        raw = _as_list(raw_texts)

        X_base = self.base_builder.fit_transform(raw)
        X_transformer = self._encode(raw)

        return hstack(
            [X_base, csr_matrix(X_transformer)],
            format="csr",
        )

    def fit(self, raw_texts):
        self.fit_transform(raw_texts)
        return self

    def transform(self, raw_texts):
        raw = _as_list(raw_texts)

        X_base = self.base_builder.transform(raw)
        X_transformer = self._encode(raw)

        return hstack(
            [X_base, csr_matrix(X_transformer)],
            format="csr",
        )
