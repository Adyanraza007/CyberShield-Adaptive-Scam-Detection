
from pathlib import Path

import joblib
import torch
import config


class HybridPredictor:
    """Inference wrapper for the trained hybrid model."""

    def __init__(self):
        project_root = Path(__file__).resolve().parents[1]
        model_dir = project_root / "outputs" / "hybrid_20k"

        self.model = joblib.load(model_dir / "hybrid_model.pkl")
        self.builder = joblib.load(
            model_dir / "hybrid_feature_builder.pkl"
        )

        self.builder.device = (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.builder.embedding_model = None

        self.categories = config.CATEGORIES

        print(f"Hybrid model loaded on {self.builder.device}")

    def predict(self, message: str) -> dict:
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Please provide a non-empty message.")

        features = self.builder.transform([message])
        predicted_class = int(self.model.predict(features)[0])

        probabilities_array = self.model.predict_proba(features)[0]

        probabilities = {
            self.categories[int(class_id)]: float(probability)
            for class_id, probability in zip(
                self.model.classes_, probabilities_array
            )
        }

        category = self.categories[predicted_class]

        return {
            "category": category,
            "class_id": predicted_class,
            "confidence": probabilities[category],
            "probabilities": probabilities,
        }
