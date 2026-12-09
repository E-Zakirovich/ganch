# ganch
 
[![PyPI](https://img.shields.io/pypi/v/ganch)](https://pypi.org/project/ganch/)
[![Python](https://img.shields.io/pypi/pyversions/ganch)](https://pypi.org/project/ganch/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/E-Zakirovich/ganch/blob/main/LICENSE)
 
A multilayer perceptron (MLP) library built from scratch with NumPy.
 
No PyTorch, no TensorFlow: forward propagation, backpropagation, losses and
optimizers are all written by hand, in small readable files. Use it to train
models on tabular data, or read the code to see how a neural network really works.
 
> *Ganch* is the carved plaster ornament of Uzbek architecture: layered patterns built by hand.
 
## Features
 
- **Supervised learning:** regression, binary, multi-class and multi-label classification
- **One-line training:** `MLP(...).fit(df, target="label")` with pandas DataFrames or NumPy arrays
- **Automatic preprocessing:** feature scaling, label encoding, train/validation split, mini-batches
- **5 optimizers:** SGD, Momentum, Nesterov, RMSprop, Adam
- **3 losses:** MSE, binary cross-entropy, categorical cross-entropy
- **Training runs:** epoch progress in the terminal, `best` and `last` weights saved to `runs/`
- **Only dependency:** NumPy (pandas is optional)
 
## Installation
 
```bash
pip install ganch
```
 
To use DataFrames, install pandas too (`pip install "ganch[pandas]"`). NumPy arrays work without it.
 
## Quick start
 
### Classification
 
```python
import pandas as pd
from ganch import MLP
 
df = pd.read_csv("iris.csv")
 
model = MLP(task="multiclass", hidden=[64, 32], optimizer="adam", seed=0)
history = model.fit(df, target="species", epochs=50, batch_size=32)
 
model.predict(df.head(3))          # array(['setosa', 'setosa', 'setosa'])
model.predict_proba(df.head(3))    # class probabilities, one column per class
```
 
While training, every epoch prints one line:
 
```
Epoch  1/50  loss 1.5087  val_loss 1.4023  val_acc 0.1333  * best
Epoch  2/50  loss 1.1502  val_loss 1.1634  val_acc 0.2667  * best
Epoch  3/50  loss 0.8968  val_loss 0.9921  val_acc 0.4667  * best
...
Epoch 50/50  loss 0.1414  val_loss 0.5348  val_acc 0.8333
Saved to runs/exp1
```
 
### Regression
 
```python
model = MLP(task="regression", hidden=[32, 16])
model.fit(houses, target="price", epochs=100)
 
model.predict(new_houses)          # real prices, already unscaled
model.evaluate(test_houses, target="price")   # {'loss': ..., 'mae': ...}
```
 
### NumPy arrays
 
```python
model = MLP(task="binary", hidden=[8])
model.fit(X, y=y, epochs=30)       # X: (n_samples, n_features), y: labels
```
 
### Loading a saved model
 
```python
import os
 
model.fit(df, target="species")
print(model.run_dir)               # full path of this run, e.g. /Users/you/project/runs/exp1
 
best = MLP.load(os.path.join(model.run_dir, "weights", "best.npz"))
best.predict(new_data)
```
 
## Tasks
 
| Task | Labels | Output layer | Loss | Metric shown |
|---|---|---|---|---|
| `"regression"` | real numbers | linear | MSE | MAE |
| `"binary"` | 2 classes (any values, e.g. `"yes"`/`"no"`) | sigmoid, 1 unit | binary cross-entropy | accuracy |
| `"multiclass"` | 2+ classes, one per sample | softmax, 1 unit per class | categorical cross-entropy | accuracy |
| `"multilabel"` | 0/1 matrix, several labels per sample | sigmoid, 1 unit per label | binary cross-entropy | accuracy |
 
The output layer and the loss are chosen for you from the task, so they always match.
 
## API
 
### `MLP(task, hidden=(64, 32), activation="relu", optimizer="adam", lr=None, seed=None)`
 
| Argument | Meaning |
|---|---|
| `task` | `"regression"`, `"binary"`, `"multiclass"` or `"multilabel"` |
| `hidden` | sizes of the hidden layers, e.g. `[64, 32]` |
| `activation` | hidden layer activation: `"relu"`, `"sigmoid"` or `"linear"` |
| `optimizer` | `"sgd"`, `"momentum"`, `"nesterov"`, `"rmsprop"` or `"adam"` |
| `lr` | learning rate (`None` = the optimizer's default) |
| `seed` | fixes the random weights and shuffling, for reproducible runs |
 
### `fit(data, target=None, y=None, epochs=50, batch_size=32, val_split=0.2, save_dir="runs", verbose=True)`
 
Trains the model and returns the history (`loss`, `val_loss` and the metric per epoch).
Pass a DataFrame with `target="column"`, or an array with `y=...`.
`val_split=0` trains on all data; `save_dir=None` saves nothing.
After `fit()`, `model.run_dir` holds the full path of the run folder.
 
### Other methods
 
| Method | Returns |
|---|---|
| `predict(data)` | class labels, or real values for regression |
| `predict_proba(data)` | class probabilities (classification only) |
| `evaluate(data, target=..., y=...)` | `{"loss": ..., "acc" or "mae": ...}` |
| `save(path)` / `MLP.load(path)` | saves / loads weights, settings and preprocessing in one `.npz` file |
 
## Training runs
 
Every `fit()` creates a new folder in `./runs` (next run: `exp2`, `exp3`, ...):
 
```
runs/
└── exp1/
    ├── args.json        all settings used
    ├── results.csv      loss and metric for every epoch
    └── weights/
        ├── best.npz     the epoch with the lowest validation loss
        └── last.npz     the final epoch
```
 
- `best.npz` is overwritten whenever a better epoch comes, so it always holds the single best one.
- Each `.npz` file contains the weights, the settings and the preprocessing (scaling, class names), so a loaded model predicts real labels and values right away.
- After training, `model.run_dir` is the full path of the run folder.
- If the current folder can't be written to (for example a script started from `/`), ganch saves to `~/ganch_runs` instead and tells you.
- `fit(..., save_dir="my_runs")` changes the folder; `save_dir=None` saves nothing.
 
## How it works
 
One training step, for every mini-batch:
 
1. **Forward:** each layer computes `A = activation(X · W + b)`, and the last layer gives the prediction.
2. **Loss:** compares the prediction with the true labels and returns one number.
3. **Backward:** the loss gives the first gradient; each layer, in reverse order, computes `dW`, `db` and the gradient for the layer before it.
4. **Update:** the optimizer changes every weight using its gradient.
 
Every gradient in ganch is verified against a numerical gradient check.
 
## Project structure
 
```
src/ganch/
├── mlp.py              MLP: the user-facing class
├── train.py            training loop, terminal output, saving runs
├── data.py             arrays, scaling, label encoding, split, batches
├── model/
│   ├── activations.py  relu, sigmoid, softmax, linear and their gradients
│   ├── initializers.py He and Xavier initialization
│   ├── layers.py       Layer: forward and backward
│   └── model.py        Model: a stack of layers
├── losses/             MSE, BCE, CCE
├── optimizers/         SGD, Momentum, Nesterov, RMSprop, Adam
└── metrics/            accuracy, precision, recall, f1, MAE, MSE, RMSE, R²
```
 
![ganch architecture](https://raw.githubusercontent.com/E-Zakirovich/ganch/main/docs/arch.png)
 
## Roadmap
 
- [x] Dense layers, activations, initializers
- [x] Losses and optimizers
- [x] Preprocessing, training loop, saving and loading
- [x] Released on PyPI (0.1.0)
- [ ] Tests and examples
- [ ] Regularization (L2, dropout), learning rate schedules, early stopping
- [ ] Unsupervised learning (autoencoders)
 
## License
 
[MIT](https://github.com/E-Zakirovich/ganch/blob/main/LICENSE) © 2026 Azamat E. Zakirovich
 