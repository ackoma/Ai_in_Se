from pathlib import Path
import json
import sys
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.models_lib import (
    NumpyLogisticRegression,
    NumpyMLPClassifier,
    NumpyPrototypeClassifier,
)
# 1. Paths
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_PATH = BASE_DIR / "data" / "processed" / "processed_inventory.csv"
MODELS_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "report"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load processed dataset
df = pd.read_csv(PROCESSED_PATH)
target_col = "stockout_risk"

# Prevent leakage
leak_cols = [c for c in ["Days_Of_Cover"] if c in df.columns]
X_df = df.drop(columns=[target_col] + leak_cols).copy()
y = df[target_col].to_numpy(dtype=np.float64)

# Convert any boolean columns to float64
for col in X_df.columns:
    if X_df[col].dtype == bool:
        X_df[col] = X_df[col].astype(np.float64)
    else:
        X_df[col] = pd.to_numeric(X_df[col], errors="coerce").fillna(0.0)

feature_cols = list(X_df.columns)
X = X_df.to_numpy(dtype=np.float64)
joblib.dump(feature_cols, MODELS_DIR / "feature_columns.joblib")


def standardize_fit_transform(X_train, X_val):
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    return (X_train - mean) / std, (X_val - mean) / std, mean, std


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


#  Logistic Regression 
class NumpyLogisticRegression:
    def __init__(self, lr=0.05, reg_lambda=0.01, epochs=400):
        self.lr = lr
        self.reg_lambda = reg_lambda
        self.epochs = epochs
        self.w = None
        self.b = 0.0
        self.mean = None
        self.std = None

    def fit(self, X, y):
        X_s, _, self.mean, self.std = standardize_fit_transform(X, X)
        n_samples, n_features = X_s.shape
        self.w = np.zeros(n_features, dtype=np.float64)
        self.b = 0.0

        for _ in range(self.epochs):
            linear = X_s @ self.w + self.b
            probs = sigmoid(linear)
            error = probs - y
            dw = (X_s.T @ error) / n_samples + self.reg_lambda * self.w
            db = np.mean(error)
            self.w -= self.lr * dw
            self.b -= self.lr * db
        return self

    def predict_proba(self, X):
        X_norm = (X - self.mean) / self.std
        p1 = sigmoid(X_norm @ self.w + self.b)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


# Single-Hidden-Layer Neural Network
class NumpyMLPClassifier:
    def __init__(self, hidden_dim=32, lr=0.03, epochs=180, batch_size=256, seed=42):
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.mean = None
        self.std = None

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        X_s, _, self.mean, self.std = standardize_fit_transform(X, X)
        n_samples, n_features = X_s.shape
        y_col = y.reshape(-1, 1)

        self.W1 = rng.normal(0, 0.1, size=(n_features, self.hidden_dim))
        self.b1 = np.zeros((1, self.hidden_dim))
        self.W2 = rng.normal(0, 0.1, size=(self.hidden_dim, 1))
        self.b2 = np.zeros((1, 1))

        for _ in range(self.epochs):
            idx = rng.permutation(n_samples)
            for start in range(0, n_samples, self.batch_size):
                batch_idx = idx[start : start + self.batch_size]
                xb = X_s[batch_idx]
                yb = y_col[batch_idx]

                # Forward pass
                z1 = xb @ self.W1 + self.b1
                a1 = np.maximum(0.0, z1)
                z2 = a1 @ self.W2 + self.b2
                yhat = sigmoid(z2)

                # Backpropagation
                dz2 = (yhat - yb) / len(batch_idx)
                dW2 = a1.T @ dz2
                db2 = np.sum(dz2, axis=0, keepdims=True)

                da1 = dz2 @ self.W2.T
                dz1 = da1 * (z1 > 0).astype(np.float64)
                dW1 = xb.T @ dz1
                db1 = np.sum(dz1, axis=0, keepdims=True)

                self.W1 -= self.lr * dW1
                self.b1 -= self.lr * db1
                self.W2 -= self.lr * dW2
                self.b2 -= self.lr * db2
        return self

    def predict_proba(self, X):
        X_norm = (X - self.mean) / self.std
        a1 = np.maximum(0.0, X_norm @ self.W1 + self.b1)
        p1 = sigmoid(a1 @ self.W2 + self.b2).ravel()
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


# Centroid / Prototype Margin Classifier
class NumpyPrototypeClassifier:
    def __init__(self, temperature=1.0):
        self.temperature = temperature
        self.mean = None
        self.std = None
        self.c0 = None
        self.c1 = None

    def fit(self, X, y):
        X_s, _, self.mean, self.std = standardize_fit_transform(X, X)
        self.c0 = X_s[y == 0].mean(axis=0)
        self.c1 = X_s[y == 1].mean(axis=0)
        return self

    def predict_proba(self, X):
        X_norm = (X - self.mean) / self.std
        # Negative squared Euclidean distance to each class prototype
        d0 = -np.sum((X_norm - self.c0) ** 2, axis=1) / self.temperature
        d1 = -np.sum((X_norm - self.c1) ** 2, axis=1) / self.temperature
        m = np.maximum(d0, d1)
        e0 = np.exp(d0 - m)
        e1 = np.exp(d1 - m)
        p1 = e1 / (e0 + e1)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


def compute_metrics(y_true, y_pred, y_prob):
    y_true = y_true.astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    acc = (tp + tn) / max(len(y_true), 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2 * prec * rec) / max(prec + rec, 1e-12)

    # Rank-based
    order = np.argsort(y_prob)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_prob) + 1)
    pos = y_true == 1
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(~pos))
    if n_pos > 0 and n_neg > 0:
        auc = (np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    else:
        auc = 0.5

    return {
        "Accuracy": round(float(acc), 4),
        "Precision": round(float(prec), 4),
        "Recall": round(float(rec), 4),
        "F1": round(float(f1), 4),
        "ROC_AUC": round(float(auc), 4),
        "CM": np.array([[tn, fp], [fn, tp]]),
    }


def save_cm_plot(cm, title, out_path):
    plt.figure(figsize=(4.5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.title(title)
    plt.colorbar()
    plt.xticks([0, 1], ["Pred 0 (Safe)", "Pred 1 (Risk)"])
    plt.yticks([0, 1], ["True 0 (Safe)", "True 1 (Risk)"])
    for r in range(2):
        for c in range(2):
            plt.text(c, r, str(cm[r, c]), ha="center", va="center", color="black", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# 3. Train/test split (80/20) 
rng = np.random.default_rng(42)
indices = rng.permutation(len(X))
split = int(0.8 * len(X))
train_idx, test_idx = indices[:split], indices[split:]
X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]


def cv_f1_score(build_fn, X_tr, y_tr, k=5):
    folds = np.array_split(np.arange(len(X_tr)), k)
    scores = []
    for i in range(k):
        val_i = folds[i]
        tr_i = np.concatenate([folds[j] for j in range(k) if j != i])
        m = build_fn()
        m.fit(X_tr[tr_i], y_tr[tr_i])
        preds = m.predict(X_tr[val_i])
        scores.append(compute_metrics(y_tr[val_i], preds, m.predict_proba(X_tr[val_i])[:, 1])["F1"])
    return float(np.mean(scores))


# Tune & evaluate each model
search_configs = [
    (
        "Logistic_Regression",
        [
            {"lr": 0.05, "reg_lambda": 0.001, "epochs": 350},
            {"lr": 0.10, "reg_lambda": 0.010, "epochs": 350},
        ],
        lambda cfg: NumpyLogisticRegression(**cfg),
    ),
    (
        "MLP_Neural_Net",
        [
            {"hidden_dim": 24, "lr": 0.02, "epochs": 120, "batch_size": 256, "seed": 42},
            {"hidden_dim": 48, "lr": 0.03, "epochs": 150, "batch_size": 256, "seed": 42},
        ],
        lambda cfg: NumpyMLPClassifier(**cfg),
    ),
    (
        "Prototype_Distance",
        [
            {"temperature": 5.0},
            {"temperature": 15.0},
        ],
        lambda cfg: NumpyPrototypeClassifier(**cfg),
    ),
]

rows = []
best_f1 = -1.0
best_model = None
best_name = None

for model_name, param_list, builder in search_configs:
    best_cv = -1.0
    best_cfg = None
    for cfg in param_list:
        score = cv_f1_score(lambda c=cfg: builder(c), X_train, y_train, k=5)
        if score > best_cv:
            best_cv = score
            best_cfg = cfg

    final_model = builder(best_cfg).fit(X_train, y_train)
    test_probs = final_model.predict_proba(X_test)[:, 1]
    test_preds = final_model.predict(X_test)
    m = compute_metrics(y_test, test_preds, test_probs)

    save_cm_plot(m["CM"], f"Confusion Matrix - {model_name}", REPORT_DIR / f"cm_{model_name}.png")

    rows.append(
        {
            "Model": model_name,
            "Best_Params": json.dumps(best_cfg),
            "CV_F1_Mean": round(best_cv, 4),
            "Test_Accuracy": m["Accuracy"],
            "Test_Precision": m["Precision"],
            "Test_Recall": m["Recall"],
            "Test_F1": m["F1"],
            "Test_ROC_AUC": m["ROC_AUC"],
        }
    )

    if m["F1"] > best_f1:
        best_f1 = m["F1"]
        best_model = final_model
        best_name = model_name

results_df = pd.DataFrame(rows)
results_df.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
joblib.dump(
    {"model_name": best_name, "model": best_model, "feature_cols": feature_cols},
    MODELS_DIR / "best_stockout_model.joblib",
)

print("\n=== MODEL COMPARISON SUMMARY (NUMPY) ===")
print(results_df[["Model", "CV_F1_Mean", "Test_Accuracy", "Test_Precision", "Test_Recall", "Test_F1", "Test_ROC_AUC"]])
print(f"\nBest model: {best_name} (Test F1 = {best_f1:.4f}) -> saved to models/best_stockout_model.joblib")