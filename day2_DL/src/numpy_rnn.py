"""
Day 2 - Deep Learning Level
A from-scratch (NumPy-only) Recurrent Neural Network implementation for
sequence classification.

Why implement from scratch? This sandbox environment has no network access
and neither TensorFlow nor PyTorch are installed / installable offline.
Rather than fake it with a shallow sklearn model, this module implements a
real Elman RNN with full forward pass + Backpropagation-Through-Time (BPTT)
and the Adam optimizer, purely in NumPy, so the "RNN for sequential
customer interactions" deliverable is a genuine deep-learning model, not a
substitute.

Architecture:
    x_t (F,) -> h_t = tanh(Wxh @ x_t + Whh @ h_(t-1) + bh)   for t=1..T
    y_hat    = sigmoid(Why @ h_T + by)                        (binary output)

Trained with mini-batch gradient descent (Adam) on binary cross-entropy.
"""
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class NumpyRNNClassifier:
    def __init__(self, n_features, hidden_size=24, seed=42):
        self.n_features = n_features
        self.hidden_size = hidden_size
        rng = np.random.default_rng(seed)

        # Xavier-style initialization
        self.Wxh = rng.normal(0, np.sqrt(1.0 / n_features), (hidden_size, n_features))
        self.Whh = rng.normal(0, np.sqrt(1.0 / hidden_size), (hidden_size, hidden_size))
        self.bh = np.zeros(hidden_size)
        self.Why = rng.normal(0, np.sqrt(1.0 / hidden_size), (1, hidden_size))
        self.by = np.zeros(1)

        # Adam optimizer state
        self._adam_state = {}
        self._t = 0

    def _params(self):
        return {"Wxh": self.Wxh, "Whh": self.Whh, "bh": self.bh,
                "Why": self.Why, "by": self.by}

    def forward(self, X_batch):
        """X_batch: (B, T, F). Returns y_hat (B,), and cache for backward."""
        B, T, F = X_batch.shape
        H = self.hidden_size
        h = np.zeros((B, H))
        h_states = [h]
        for t in range(T):
            x_t = X_batch[:, t, :]
            h = np.tanh(x_t @ self.Wxh.T + h @ self.Whh.T + self.bh)
            h_states.append(h)
        logits = h @ self.Why.T + self.by
        y_hat = sigmoid(logits).ravel()
        cache = {"h_states": h_states, "X_batch": X_batch, "y_hat": y_hat}
        return y_hat, cache

    def backward(self, cache, y_true):
        X_batch = cache["X_batch"]
        h_states = cache["h_states"]
        y_hat = cache["y_hat"]
        B, T, F = X_batch.shape
        H = self.hidden_size

        dWxh = np.zeros_like(self.Wxh)
        dWhh = np.zeros_like(self.Whh)
        dbh = np.zeros_like(self.bh)

        # dL/dlogits for BCE + sigmoid = (y_hat - y_true)
        dlogits = (y_hat - y_true).reshape(-1, 1) / B  # (B,1)
        h_T = h_states[-1]
        dWhy = dlogits.T @ h_T
        dby = dlogits.sum(axis=0)

        dh_next = dlogits @ self.Why  # (B, H), gradient flowing into h_T

        for t in reversed(range(T)):
            h_t = h_states[t + 1]
            h_prev = h_states[t]
            x_t = X_batch[:, t, :]

            dtanh = (1 - h_t ** 2) * dh_next  # (B,H)
            dWxh += dtanh.T @ x_t
            dWhh += dtanh.T @ h_prev
            dbh += dtanh.sum(axis=0)

            dh_next = dtanh @ self.Whh  # propagate to previous timestep

        grads = {"Wxh": dWxh, "Whh": dWhh, "bh": dbh, "Why": dWhy, "by": dby}
        return grads

    def _adam_step(self, grads, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8):
        self._t += 1
        params = self._params()
        for k in params:
            if k not in self._adam_state:
                self._adam_state[k] = {"m": np.zeros_like(params[k]),
                                        "v": np.zeros_like(params[k])}
            m = self._adam_state[k]["m"]
            v = self._adam_state[k]["v"]
            g = grads[k]

            # gradient clipping to avoid exploding gradients
            g = np.clip(g, -5, 5)

            m = beta1 * m + (1 - beta1) * g
            v = beta2 * v + (1 - beta2) * (g ** 2)
            self._adam_state[k]["m"] = m
            self._adam_state[k]["v"] = v

            m_hat = m / (1 - beta1 ** self._t)
            v_hat = v / (1 - beta2 ** self._t)
            update = lr * m_hat / (np.sqrt(v_hat) + eps)

            params[k] -= update

    def fit(self, X, y, epochs=40, batch_size=64, lr=0.01, verbose=True,
            X_val=None, y_val=None):
        n = len(X)
        history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
        rng = np.random.default_rng(0)

        for epoch in range(1, epochs + 1):
            idx = rng.permutation(n)
            X_shuf, y_shuf = X[idx], y[idx]
            epoch_losses = []

            for start in range(0, n, batch_size):
                Xb = X_shuf[start:start + batch_size]
                yb = y_shuf[start:start + batch_size]
                y_hat, cache = self.forward(Xb)
                eps = 1e-9
                loss = -np.mean(yb * np.log(y_hat + eps) + (1 - yb) * np.log(1 - y_hat + eps))
                epoch_losses.append(loss)

                grads = self.backward(cache, yb)
                self._adam_step(grads, lr=lr)

            train_loss = float(np.mean(epoch_losses))
            train_pred, _ = self.forward(X)
            train_acc = float(((train_pred > 0.5).astype(int) == y).mean())
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)

            if X_val is not None:
                val_pred, _ = self.forward(X_val)
                eps = 1e-9
                val_loss = float(-np.mean(y_val * np.log(val_pred + eps) +
                                           (1 - y_val) * np.log(1 - val_pred + eps)))
                val_acc = float(((val_pred > 0.5).astype(int) == y_val).mean())
                history["val_loss"].append(val_loss)
                history["val_acc"].append(val_acc)

            if verbose and (epoch % 5 == 0 or epoch == 1):
                msg = f"Epoch {epoch:3d}/{epochs} - loss: {train_loss:.4f} - acc: {train_acc:.4f}"
                if X_val is not None:
                    msg += f" - val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f}"
                print(msg)

        return history

    def predict_proba(self, X):
        y_hat, _ = self.forward(X)
        return y_hat

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) > threshold).astype(int)
