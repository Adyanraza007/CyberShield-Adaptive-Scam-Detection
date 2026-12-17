
def fuse_predictions(ml_prediction: dict, rule_result) -> dict:
    """
    Combine hybrid ML and rule-engine outputs in shadow mode.

    The ML prediction remains unchanged.
    Rule results are retained for evaluation and future fusion.
    """

    ml_category = ml_prediction["category"]
    ml_class_id = int(ml_prediction["class_id"])
    ml_confidence = float(ml_prediction["confidence"])

    rule_categories = rule_result.detected_categories

    # Identify disagreements without overriding the ML prediction.
    disagreements = [
        category
        for category in rule_categories
        if category != ml_category
    ]

    triggered_rules = [
        {
            "rule_name": rule.rule_name,
            "category": rule.category,
            "severity": rule.severity,
            "score": rule.score,
            "evidence": rule.evidence,
            "explanation": rule.explanation,
        }
        for rule in rule_result.triggered_rules
    ]

    return {
        "final_category": ml_category,
        "final_class_id": ml_class_id,
        "final_confidence": ml_confidence,

        "ml_prediction": ml_prediction,

        "rule_analysis": {
            "detected_categories": rule_categories,
            "category_scores": rule_result.category_scores,
            "threat_score": rule_result.threat_score,
            "risk_level": rule_result.risk_level,
            "triggered_rules": triggered_rules,
            "summary": rule_result.summary,
        },

        "disagreements": disagreements,

        "fusion_mode": "shadow",

        "prediction_changed": False,
    }

def predict_with_rules(message: str, hybrid_predictor) -> dict:
    """Run hybrid ML prediction and rule analysis together."""

    from src.rule_engine import run_rule_engine

    # Stage 1: Actual hybrid ML prediction
    ml_prediction = hybrid_predictor.predict(message)

    # Stage 2: Independent rule analysis
    rule_result = run_rule_engine(message)

    # Stage 3: Combine results in shadow mode
    final_result = fuse_predictions(
        ml_prediction,
        rule_result
    )

    return final_result
