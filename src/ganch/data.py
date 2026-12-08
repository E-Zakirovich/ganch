"""
data.py
~~~~~~~

With a help of this file, I turn the user's data into clean NumPy arrays
the model can train on. pandas is optional: a DataFrame works, but plain
NumPy arrays work without pandas installed.

Steps:
1. to_arrays        DataFrame (+ target column) or X, y  ->  2D float arrays
2. Preprocessor     scales features, encodes labels, and can undo it for predict
3. train_val_split  shuffled train / validation split
4. batches          shuffled mini-batches for one epoch

Supported tasks: "regression", "binary", "multiclass", "multilabel".
"""

import numpy as np

TASKS = ["regression", "binary", "multiclass", "multilabel"]


def to_arrays(data, target=None, y=None):
    """
    Accepts either a DataFrame with a target column name, or X and y arrays.
    Returns X as a 2D float array and y as a NumPy array (not encoded yet).
    """
    if hasattr(data, "columns"): # a pandas DataFrame (checked without importing pandas)
        if target is None:
            raise ValueError("Pass target='column_name' to say which column to predict")
        targets = [target] if isinstance(target, str) else list(target) # several columns = multi-output / multi-label
        missing = [t for t in targets if t not in data.columns]
        if missing:
            raise ValueError(f"Target column(s) not found: {missing}")
        features = data.drop(columns=targets)
        non_numeric = [c for c in features.columns if getattr(features[c].dtype, "kind", "O") not in "biuf"] # bool, int, uint, float
        if non_numeric:
            raise ValueError(f"Feature columns must be numeric, these are not: {non_numeric}")
        X = features.to_numpy(dtype=float)
        y = data[targets[0]].to_numpy() if len(targets) == 1 else data[targets].to_numpy()
    else:
        if y is None:
            raise ValueError("Pass y together with X when X is not a DataFrame")
        X = np.asarray(data, dtype=float)
        y = np.asarray(y)

    if X.ndim == 1: # a single sample -> (1, n_features)
        X = X.reshape(1, -1)
    if len(X) != len(y):
        raise ValueError(f"X has {len(X)} rows but y has {len(y)}")
    if np.isnan(X).any():
        raise ValueError("X contains missing values (NaN). Fill or drop them first")
    return X, y


class Preprocessor:
    """
    Learns the scaling and the label encoding from the training data (fit),
    applies them (transform_X, transform_y) and undoes them for predictions
    (inverse_y). Its state is saved with the model, so predict() on new data
    uses exactly the same scaling.
    """

    def __init__(self, task : str):
        if task not in TASKS:
            raise ValueError(f"Unknown task '{task}'. Choose from: {', '.join(TASKS)}")
        self.task : str = task
        self.x_mean = None
        self.x_std = None
        self.y_mean = None # regression only
        self.y_std = None  # regression only
        self.classes = None # binary / multiclass only

    def fit(self, X : np.ndarray, y : np.ndarray) -> "Preprocessor":
        self.x_mean = X.mean(axis=0, keepdims=True)
        self.x_std = X.std(axis=0, keepdims=True)
        self.x_std[self.x_std == 0] = 1.0 # constant column: avoid division by zero

        if self.task == "regression":
            y = self._as_2d(y).astype(float)
            if np.isnan(y).any():
                raise ValueError("y contains missing values (NaN)")
            self.y_mean = y.mean(axis=0, keepdims=True)
            self.y_std = y.std(axis=0, keepdims=True)
            self.y_std[self.y_std == 0] = 1.0
        elif self.task in ("binary", "multiclass"):
            self.classes = np.unique(np.asarray(y).ravel()) # sorted class labels, e.g. ["cat", "dog"]
            if self.task == "binary" and len(self.classes) != 2:
                raise ValueError(f"Binary task needs exactly 2 classes, found {len(self.classes)}: {self.classes}")
            if self.task == "multiclass" and len(self.classes) < 2:
                raise ValueError("Multiclass task needs at least 2 classes")
        elif self.task == "multilabel":
            y = self._as_2d(y)
            if not np.isin(y, [0, 1]).all():
                raise ValueError("Multilabel y must contain only 0 and 1")
        return self

    def transform_X(self, X : np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != self.x_mean.shape[1]:
            raise ValueError(f"Expected {self.x_mean.shape[1]} features, got {X.shape[1]}")
        return (X - self.x_mean) / self.x_std

    def transform_y(self, y : np.ndarray) -> np.ndarray:
        if self.task == "regression":
            return (self._as_2d(y).astype(float) - self.y_mean) / self.y_std
        if self.task == "binary": # first class -> 0, second class -> 1, shape (n, 1)
            return (np.asarray(y).ravel() == self.classes[1]).astype(float).reshape(-1, 1)
        if self.task == "multiclass": # one-hot, shape (n, n_classes)
            y = np.asarray(y).ravel()
            unknown = set(np.unique(y)) - set(self.classes)
            if unknown:
                raise ValueError(f"Labels not seen in training: {sorted(map(str, unknown))}")
            indices = np.searchsorted(self.classes, y)
            return np.eye(len(self.classes))[indices]
        return self._as_2d(y).astype(float) # multilabel: already 0/1

    def inverse_y(self, y_pred : np.ndarray) -> np.ndarray:
        """Turns raw model outputs back into real values or class labels."""
        if self.task == "regression":
            out = y_pred * self.y_std + self.y_mean
            return out.ravel() if out.shape[1] == 1 else out
        if self.task == "binary":
            return self.classes[(y_pred.ravel() >= 0.5).astype(int)]
        if self.task == "multiclass":
            return self.classes[np.argmax(y_pred, axis=1)]
        return (y_pred >= 0.5).astype(int) # multilabel

    def n_outputs(self) -> int:
        """How many units the output layer needs."""
        if self.task == "regression":
            return self.y_mean.shape[1]
        if self.task == "binary":
            return 1
        if self.task == "multiclass":
            return len(self.classes)
        return None # multilabel: taken from y.shape[1] by the caller

    def state(self) -> dict:
        """Everything needed to rebuild this preprocessor (saved with the model)."""
        return {"task": self.task, "x_mean": self.x_mean, "x_std": self.x_std,
                "y_mean": self.y_mean, "y_std": self.y_std, "classes": self.classes}

    @classmethod
    def from_state(cls, state : dict) -> "Preprocessor":
        p = cls(str(state["task"]))
        for key in ("x_mean", "x_std", "y_mean", "y_std", "classes"):
            setattr(p, key, state[key])
        return p

    @staticmethod
    def _as_2d(y) -> np.ndarray:
        y = np.asarray(y)
        return y.reshape(-1, 1) if y.ndim == 1 else y


def train_val_split(X : np.ndarray, y : np.ndarray, val_split : float = 0.2, seed=None):
    """Shuffles and splits into (X_train, y_train, X_val, y_val)."""
    if not 0 <= val_split < 1:
        raise ValueError("val_split must be between 0 and 1")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X))
    n_val = int(round(len(X) * val_split))
    val, train = order[:n_val], order[n_val:]
    return X[train], y[train], X[val], y[val]


def batches(X : np.ndarray, y : np.ndarray, batch_size : int = 32, shuffle : bool = True, seed=None):
    """Yields (X_batch, y_batch) pairs for one epoch. The last batch can be smaller."""
    order = np.random.default_rng(seed).permutation(len(X)) if shuffle else np.arange(len(X))
    for start in range(0, len(X), batch_size):
        idx = order[start:start + batch_size]
        yield X[idx], y[idx]