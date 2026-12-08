"""
mlp.py
~~~~~~

The user-facing class. Everything else in ganch is used from here:

    from ganch import MLP

    model = MLP(task="multiclass", hidden=[64, 32])
    history = model.fit(df, target="label", epochs=50)
    labels = model.predict(new_df)
    model = MLP.load("runs/exp1/weights/best.npz")

Tasks: "regression", "binary", "multiclass", "multilabel".
"""

import json

import numpy as np

from .data import Preprocessor, to_arrays, train_val_split
from .losses import BCE, CCE, MSE
from .metrics import accuracy, mae
from .model import Layer, Model
from .optimizers import SGD, Adam, Momentum, Nesterov, RMSprop
from .train import new_run_dir, train

OPTIMIZERS = {"sgd": SGD, "momentum": Momentum, "nesterov": Nesterov, "rmsprop": RMSprop, "adam": Adam}
OUTPUT = { # task -> (output activation, loss)
    "regression": ("linear", MSE),
    "binary": ("sigmoid", BCE),
    "multiclass": ("softmax", CCE),
    "multilabel": ("sigmoid", BCE),
}


class MLP:

    def __init__(self, task : str, hidden : list = (64, 32), activation : str = "relu",
                 optimizer : str = "adam", lr=None, seed=None):
        if task not in OUTPUT:
            raise ValueError(f"Unknown task '{task}'. Choose from: {', '.join(OUTPUT)}")
        if optimizer not in OPTIMIZERS:
            raise ValueError(f"Unknown optimizer '{optimizer}'. Choose from: {', '.join(OPTIMIZERS)}")
        if activation == "softmax":
            raise ValueError("Softmax can't be a hidden activation, it is only used on the output layer")
        self.task : str = task
        self.hidden : list = [int(h) for h in hidden] # sizes of the hidden layers
        self.activation : str = activation # activation of the hidden layers
        self.optimizer_name : str = optimizer
        self.lr = lr # None = the optimizer's own default
        self.seed = seed
        self.model = None # built in fit(), once the data shape is known
        self.preprocessor = None
        self.feature_names = None # DataFrame column names used in fit(), reused in predict()
        self.run_dir = None # folder of the last fit(), e.g. /Users/you/project/runs/exp3

    # ---------- building ----------

    def _build(self, n_inputs : int, n_outputs : int) -> None:
        if self.seed is not None:
            np.random.seed(self.seed) # same seed -> same starting weights
        sizes = [n_inputs] + self.hidden
        layers = [Layer(sizes[i], sizes[i + 1], self.activation) for i in range(len(self.hidden))]
        layers.append(Layer(sizes[-1], n_outputs, OUTPUT[self.task][0]))
        self.model = Model(layers)

    def _metric(self):
        """Metric shown during training: accuracy for classification, MAE for regression."""
        p = self.preprocessor
        if self.task == "regression":
            return "mae", lambda out, Y: mae(p.inverse_y(Y), p.inverse_y(out))
        if self.task == "multilabel":
            return "acc", lambda out, Y: accuracy(Y, (out >= 0.5).astype(float))
        return "acc", lambda out, Y: accuracy(p.inverse_y(Y), p.inverse_y(out))

    # ---------- training ----------

    def fit(self, data, target=None, y=None, epochs : int = 50, batch_size : int = 32,
            val_split : float = 0.2, save_dir="runs", verbose : bool = True) -> dict:
        """
        data        a DataFrame (with target="column") or an X array (with y=...)
        val_split   share of the data kept aside to pick the best epoch (0 = none)
        save_dir    where runs/expN is created; None = save nothing
        Returns the history dict (loss, val_loss and the metric per epoch).
        After fit(), model.run_dir is the folder the weights were saved to.
        """
        X, y = to_arrays(data, target=target, y=y)
        if hasattr(data, "columns"): # remember which columns are features
            targets = [target] if isinstance(target, str) else list(target)
            self.feature_names = [c for c in data.columns if c not in targets]
        X_train, y_train, X_val, y_val = train_val_split(X, y, val_split, seed=self.seed)

        # scaling is learned from the training part only; class names from all labels,
        # so a rare class that only landed in the validation part is still known
        label_source = y_train if self.task == "regression" else y
        self.preprocessor = Preprocessor(self.task).fit(X_train, label_source)
        Y_train = self.preprocessor.transform_y(y_train)
        Y_val = self.preprocessor.transform_y(y_val) if len(y_val) else None
        n_outputs = self.preprocessor.n_outputs() or Y_train.shape[1]
        self._build(X.shape[1], n_outputs)

        optimizer_class = OPTIMIZERS[self.optimizer_name]
        optimizer = optimizer_class() if self.lr is None else optimizer_class(lr=self.lr)
        metric_name, metric = self._metric()

        run_dir = new_run_dir(save_dir) if save_dir is not None else None
        self.run_dir = run_dir
        args = {"task": self.task, "hidden": self.hidden, "activation": self.activation,
                "optimizer": self.optimizer_name, "lr": self.lr, "seed": self.seed,
                "epochs": epochs, "batch_size": batch_size, "val_split": val_split,
                "n_samples": int(len(X)), "n_features": int(X.shape[1])}
        return train(self.model, OUTPUT[self.task][1](), optimizer,
                     self.preprocessor.transform_X(X_train), Y_train,
                     self.preprocessor.transform_X(X_val) if Y_val is not None else None, Y_val,
                     epochs=epochs, batch_size=batch_size, metric=metric, metric_name=metric_name,
                     save_fn=self.save, run_dir=run_dir, args=args, seed=self.seed, verbose=verbose)

    # ---------- using ----------

    def _check_fitted(self) -> None:
        if self.model is None:
            raise RuntimeError("Model is not trained yet. Call fit() or MLP.load() first")

    def _features(self, data) -> np.ndarray:
        if hasattr(data, "columns"): # DataFrame: take exactly the columns used in fit()
            if self.feature_names is not None:
                missing = [c for c in self.feature_names if c not in data.columns]
                if missing:
                    raise ValueError(f"These feature columns are missing: {missing}")
                data = data[self.feature_names]
            non_numeric = [c for c in data.columns if getattr(data[c].dtype, "kind", "O") not in "biuf"]
            if non_numeric:
                raise ValueError(f"Feature columns must be numeric, these are not: {non_numeric}")
            data = data.to_numpy(dtype=float)
        return self.preprocessor.transform_X(data)

    def predict_raw(self, data) -> np.ndarray:
        """Raw network outputs: probabilities for classification, scaled values for regression."""
        self._check_fitted()
        return self.model.forward(self._features(data))

    def predict(self, data) -> np.ndarray:
        """Real predictions: class labels for classification, real values for regression."""
        self._check_fitted()
        return self.preprocessor.inverse_y(self.predict_raw(data))

    def predict_proba(self, data) -> np.ndarray:
        """Class probabilities (classification only)."""
        if self.task == "regression":
            raise ValueError("predict_proba is only for classification tasks")
        return self.predict_raw(data)

    def evaluate(self, data, target=None, y=None) -> dict:
        """Loss and metric on new labelled data, e.g. a test set."""
        self._check_fitted()
        _, y = to_arrays(data, target=target, y=y)
        out = self.model.forward(self._features(data))
        Y = self.preprocessor.transform_y(y)
        name, metric = self._metric()
        return {"loss": OUTPUT[self.task][1]().forward(Y, out), name: metric(out, Y)}

    # ---------- saving ----------

    def save(self, path : str) -> None:
        """Saves weights, settings and preprocessing into one .npz file."""
        self._check_fitted()
        p = self.preprocessor
        arrays = {f"param_{i}": param for i, param in enumerate(self.model.params())}
        for key in ("x_mean", "x_std", "y_mean", "y_std"):
            if getattr(p, key) is not None:
                arrays[key] = getattr(p, key)
        config = {"task": self.task, "hidden": self.hidden, "activation": self.activation,
                  "optimizer": self.optimizer_name, "lr": self.lr, "seed": self.seed,
                  "n_inputs": self.model.layers[0].number_of_inputs,
                  "n_outputs": self.model.layers[-1].number_of_outputs,
                  "classes": None if p.classes is None else p.classes.tolist(),
                  "feature_names": self.feature_names}
        arrays["config"] = np.array(json.dumps(config)) # text, so loading never needs pickle
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path : str) -> "MLP":
        """Loads a model saved by save() or by fit() (runs/expN/weights/best.npz)."""
        with np.load(path, allow_pickle=False) as f:
            config = json.loads(str(f["config"]))
            mlp = cls(config["task"], config["hidden"], config["activation"],
                      config["optimizer"], config["lr"], config["seed"])
            mlp._build(config["n_inputs"], config["n_outputs"])
            mlp.feature_names = config.get("feature_names")
            for i, param in enumerate(mlp.model.params()):
                param[...] = f[f"param_{i}"] # copy into the layer's own arrays
            state = {"task": config["task"], "classes": None}
            for key in ("x_mean", "x_std", "y_mean", "y_std"):
                state[key] = f[key] if key in f.files else None
            if config["classes"] is not None:
                state["classes"] = np.array(config["classes"])
        mlp.preprocessor = Preprocessor.from_state(state)
        return mlp

    def __repr__(self) -> str:
        return (f"MLP(task='{self.task}', hidden={self.hidden}, activation='{self.activation}', "
                f"optimizer='{self.optimizer_name}', trained={self.model is not None})")