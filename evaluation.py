from typing import List, Set, Tuple, Dict
import pandas as pd
import os


def calculate_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    if len(y_true) != len(y_pred):
        raise ValueError("Length mismatch")

    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0

    return {'precision': precision, 'recall': recall, 'f1': f1, 'accuracy': accuracy,
            'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn, 'total': len(y_true)}


def evaluate_candidates(ground_truth: Set[Tuple[str, str]], candidates: Set[Tuple[str, str]]) -> Dict[str, float]:
    truth_set = {tuple(sorted(pair)) for pair in ground_truth}
    cand_set = {tuple(sorted(pair)) for pair in candidates}

    tp = len(truth_set & cand_set)
    fp = len(cand_set - truth_set)
    fn = len(truth_set - cand_set)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {'precision': precision, 'recall': recall, 'f1': f1,
            'tp': tp, 'fp': fp, 'fn': fn,
            'total_truth': len(truth_set), 'total_detected': len(cand_set)}


def save_metrics(metrics: Dict, output_path: str = "outputs/metrics.csv"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pd.DataFrame([metrics]).to_csv(output_path, index=False)
    print(f"Metrics saved to {output_path}")


if __name__ == "__main__":
    y_true = [1, 0, 1, 0, 1, 1, 0, 0]
    y_pred = [1, 0, 1, 1, 0, 1, 0, 1]
    m = calculate_metrics(y_true, y_pred)
    print("Precision:", m['precision'], "Recall:", m['recall'], "F1:", m['f1'])