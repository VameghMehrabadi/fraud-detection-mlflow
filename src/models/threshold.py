import numpy as np
from sklearn.metrics import precision_score, recall_score


def select_threshold(labels, probabilities, target_recall: float) -> dict:
    """Highest precision among thresholds that reach the target recall.

    If no threshold reaches the target, the one with the highest recall is kept.
    """
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    rows = []
    for threshold in np.unique(probabilities):
        decisions = probabilities >= threshold
        rows.append(
            {
                "threshold": float(threshold),
                "precision": float(precision_score(labels, decisions, zero_division=0)),
                "recall": float(recall_score(labels, decisions, zero_division=0)),
            }
        )
    eligible = [row for row in rows if row["recall"] >= target_recall]
    pool = eligible or rows
    if eligible:
        chosen = max(pool, key=lambda row: (row["precision"], row["recall"], -row["threshold"]))
    else:
        chosen = max(pool, key=lambda row: (row["recall"], row["precision"], -row["threshold"]))
    chosen["target_recall"] = float(target_recall)
    chosen["target_met"] = bool(eligible)
    return chosen
