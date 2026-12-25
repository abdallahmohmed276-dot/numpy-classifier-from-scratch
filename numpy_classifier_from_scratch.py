"""
Hand-written classifier in numpy: softmax regression trained with gradient descent.

No scikit-learn model is used anywhere in this file. scikit-learn appears in exactly two
places, and only to load a standard dataset and to split it into train/test, so the numbers
can be compared with a library implementation later.

The classifier itself - scaling, softmax, loss, gradients, gradient descent, prediction and
evaluation - is written from scratch below.

Run:  python numpy_classifier_from_scratch.py
"""

from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# save the figures next to this file, wherever it is run from, so they never end up in a
# random folder when the script is started from another working directory
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)


# --------------------------------------------------------------------------------------
# 1. The model, written by hand
# --------------------------------------------------------------------------------------
class SoftmaxClassifier:
    """Multiclass logistic regression built from numpy only.

    The model learns one weight vector per class. For an input x it computes a score
    z_k = w_k . x + b_k for every class k, turns the scores into probabilities with softmax,
    and is trained to make the probability of the correct class as close to 1 as possible.
    """

    def __init__(self, learning_rate=0.1, epochs=800, batch_size=32, l2=1e-3, verbose=True):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2 = l2
        self.verbose = verbose

        self.weights = None       # shape (n_features, n_classes)
        self.bias = None          # shape (n_classes,)
        self.loss_history = []

    # ---------------------------------------------------------------- internals
    @staticmethod
    def _softmax(scores):
        """Numerically stable softmax: subtract the row max before exponentiating."""
        shifted = scores - scores.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        return exp / exp.sum(axis=1, keepdims=True)

    def _one_hot(self, y):
        out = np.zeros((y.size, self.n_classes))
        out[np.arange(y.size), y] = 1.0
        return out

    def _loss_and_gradients(self, X, y_onehot):
        n = X.shape[0]
        probs = self._softmax(X @ self.weights + self.bias)

        # cross-entropy, clipped so log(0) can never happen
        clipped = np.clip(probs[np.arange(n), y_onehot.argmax(axis=1)], 1e-12, 1.0)
        data_loss = -np.mean(np.log(clipped))

        # L2 penalty keeps the weights small and stops them exploding
        reg_loss = 0.5 * self.l2 * np.sum(self.weights ** 2)
        loss = data_loss + reg_loss

        error = probs - y_onehot                      # (n, classes)
        grad_w = (X.T @ error) / n + self.l2 * self.weights
        grad_b = error.mean(axis=0)
        return loss, grad_w, grad_b

    # ---------------------------------------------------------------- training
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.n_classes = int(y.max()) + 1

        # small random weights: zeros are fine here, but random breaks symmetry safely
        self.weights = np.random.randn(n_features, self.n_classes) * 0.01
        self.bias = np.zeros(self.n_classes)

        y_onehot = self._one_hot(y)

        for epoch in range(1, self.epochs + 1):
            # shuffle so each mini-batch is a different mix of samples
            order = np.random.permutation(n_samples)
            X_shuffled, y_shuffled = X[order], y_onehot[order]

            for start in range(0, n_samples, self.batch_size):
                X_batch = X_shuffled[start:start + self.batch_size]
                y_batch = y_shuffled[start:start + self.batch_size]
                _, grad_w, grad_b = self._loss_and_gradients(X_batch, y_batch)
                self.weights -= self.learning_rate * grad_w
                self.bias -= self.learning_rate * grad_b

            epoch_loss, _, _ = self._loss_and_gradients(X, y_onehot)
            self.loss_history.append(epoch_loss)

            if self.verbose and (epoch % 50 == 0 or epoch == 1):
                print(f"epoch {epoch:4d}   loss {epoch_loss:.4f}")

        return self

    # ---------------------------------------------------------------- prediction
    def predict_proba(self, X):
        return self._softmax(X @ self.weights + self.bias)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)


# --------------------------------------------------------------------------------------
# 2. Scaling, also by hand
# --------------------------------------------------------------------------------------
def standardize(X_train, X_test):
    """Scale every feature to mean 0 and standard deviation 1.

    The mean and standard deviation come from the training set only. Using the test set
    here would leak information about the answers into training.
    """
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    return (X_train - mean) / std, (X_test - mean) / std


# --------------------------------------------------------------------------------------
# 3. Evaluation helpers, also by hand
# --------------------------------------------------------------------------------------
def accuracy(y_true, y_pred):
    return float((y_true == y_pred).mean())


def confusion(y_true, y_pred, n_classes):
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    for truth, pred in zip(y_true, y_pred):
        matrix[truth, pred] += 1
    return matrix


def per_class_report(y_true, y_pred, n_classes):
    matrix = confusion(y_true, y_pred, n_classes)
    rows = []
    for k in range(n_classes):
        tp = matrix[k, k]
        fp = matrix[:, k].sum() - tp
        fn = matrix[k, :].sum() - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append((k, precision, recall, f1, matrix[k, :].sum()))
    return rows


# --------------------------------------------------------------------------------------
# 4. Run it
# --------------------------------------------------------------------------------------
def main():
    data = load_digits()
    X, y = data.data, data.target
    class_names = [str(d) for d in range(10)]

    print(f"dataset: {X.shape[0]} samples, {X.shape[1]} features, {len(class_names)} classes")
    print("classes:", ", ".join(class_names))
    print()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_test = standardize(X_train, X_test)

    model = SoftmaxClassifier(learning_rate=0.3, epochs=300, batch_size=64, l2=1e-4)
    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    print()
    print(f"train accuracy: {accuracy(y_train, train_pred):.4f}")
    print(f"test  accuracy: {accuracy(y_test, test_pred):.4f}")
    print()

    print("per-class report on the test set")
    print(f"{'class':14s}{'precision':>10s}{'recall':>8s}{'f1':>8s}{'support':>9s}")
    for k, precision, recall, f1, support in per_class_report(y_test, test_pred, len(class_names)):
        print(f"{class_names[k]:14s}{precision:>10.3f}{recall:>8.3f}{f1:>8.3f}{support:>9d}")
    print()

    matrix = confusion(y_test, test_pred, len(class_names))
    print("confusion matrix (rows = truth, columns = prediction)")
    print(matrix)

    # ---- plots, only if matplotlib is installed ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(model.loss_history, color="#2f4b8b", lw=1.4)
        ax.set_xlabel("epoch")
        ax.set_ylabel("cross-entropy loss")
        ax.set_title("Training loss")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "01_training_loss.png", dpi=120, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        im = ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=30, ha="right")
        ax.set_yticklabels(class_names)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                        color="white" if matrix[i, j] > matrix.max() / 2 else "black")
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title("Confusion matrix (test set)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "02_confusion_matrix.png", dpi=120, bbox_inches="tight")
        plt.close(fig)

        print()
        print(f"figures saved in {FIG_DIR.resolve()}")
    except ImportError:
        print()
        print("matplotlib is not installed, so the figures were skipped.")


if __name__ == "__main__":
    main()
