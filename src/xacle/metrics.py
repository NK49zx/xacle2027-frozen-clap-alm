"""Official XACLE metrics. SRCC decides the ranking; LCC, KTAU, MSE break ties."""
import numpy as np
from scipy import stats


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        # spearmanr assigns average ranks to ties, as the challenge page specifies
        "SRCC": float(stats.spearmanr(y_true, y_pred).statistic),
        "LCC": float(stats.pearsonr(y_true, y_pred).statistic),
        # tau-b: the formula on the challenge page corrects for ties in both variables
        "KTAU": float(stats.kendalltau(y_true, y_pred, variant="b").statistic),
        "MSE": float(np.mean((y_true - y_pred) ** 2)),
    }


def format_metrics(m):
    return " ".join(f"{k}={v:.4f}" for k, v in m.items())
