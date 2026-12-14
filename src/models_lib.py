import numpy as np


def standardize_fit_transform(X_train, X_val):
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    return (X_train - mean) / std, (X_val - mean) / std, mean, std


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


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

                z1 = xb @ self.W1 + self.b1
                a1 = np.maximum(0.0, z1)
                z2 = a1 @ self.W2 + self.b2
                yhat = sigmoid(z2)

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
        d0 = -np.sum((X_norm - self.c0) ** 2, axis=1) / self.temperature
        d1 = -np.sum((X_norm - self.c1) ** 2, axis=1) / self.temperature
        m = np.maximum(d0, d1)
        e0 = np.exp(d0 - m)
        e1 = np.exp(d1 - m)
        p1 = e1 / (e0 + e1)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)