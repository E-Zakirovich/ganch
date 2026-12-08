"""
train.py
~~~~~~~~

The training loop. For every epoch it goes through shuffled mini-batches:
forward -> loss -> backward -> optimizer step. After each epoch it prints
the losses and the metric, and saves last.npz and best.npz into the run
folder (best = lowest validation loss, or training loss without validation).

train() does not know about DataFrames or tasks: it gets ready arrays.
mlp.py prepares everything and calls it.
"""

import csv
import json
import os

import numpy as np

from .data import batches


def new_run_dir(save_dir : str = "runs") -> str:
    """
    Creates runs/exp1, runs/exp2, ... and returns the new folder.
    If save_dir can't be created (for example the script is started from a
    read-only folder like /), it falls back to ~/ganch_runs and says so.
    """
    try:
        os.makedirs(save_dir, exist_ok=True)
    except OSError:
        fallback = os.path.join(os.path.expanduser("~"), "ganch_runs")
        print(f"Can't create '{os.path.abspath(save_dir)}' (no write permission). Saving to '{fallback}' instead.")
        save_dir = fallback
        os.makedirs(save_dir, exist_ok=True)
    n = 1
    while os.path.exists(os.path.join(save_dir, f"exp{n}")):
        n += 1
    run_dir = os.path.abspath(os.path.join(save_dir, f"exp{n}"))
    os.makedirs(os.path.join(run_dir, "weights"))
    return run_dir


def train(model, loss, optimizer, X_train, Y_train, X_val=None, Y_val=None,
          epochs : int = 50, batch_size : int = 32, metric=None, metric_name : str = "",
          save_fn=None, run_dir=None, args=None, seed=None, verbose : bool = True) -> dict:
    """
    model, loss, optimizer   ganch objects
    X_*, Y_*                 already scaled / encoded arrays
    metric                   function(raw_outputs, Y) -> float, e.g. accuracy on decoded labels
    save_fn                  function(path) that saves the model (given by mlp.py)
    run_dir                  folder for weights/, results.csv, args.json (None = save nothing)
    Returns the history: {"loss": [...], "val_loss": [...], "val_<metric>": [...]}
    """
    has_val = X_val is not None and len(X_val) > 0
    history = {"epoch": [], "loss": []}
    if has_val:
        history["val_loss"] = []
    if metric is not None:
        history[("val_" if has_val else "") + metric_name] = []

    if run_dir is not None and args is not None:
        with open(os.path.join(run_dir, "args.json"), "w") as f:
            json.dump(args, f, indent=2)

    best = np.inf
    width = len(str(epochs))
    for epoch in range(1, epochs + 1):
        # one pass over the training data
        total, count = 0.0, 0
        for X_batch, Y_batch in batches(X_train, Y_train, batch_size, shuffle=True,
                                        seed=None if seed is None else seed + epoch):
            y_pred = model.forward(X_batch)
            total += loss.forward(Y_batch, y_pred) * len(X_batch)
            count += len(X_batch)
            model.backward(loss.backward())
            optimizer.step(model.params(), model.grads())
        train_loss = total / count

        # evaluation after the epoch
        history["epoch"].append(epoch)
        history["loss"].append(train_loss)
        line = f"Epoch {epoch:>{width}}/{epochs}  loss {train_loss:.4f}"
        if has_val:
            val_out = model.forward(X_val)
            val_loss = loss.forward(Y_val, val_out)
            history["val_loss"].append(val_loss)
            line += f"  val_loss {val_loss:.4f}"
            score_on, score_y, watch = val_out, Y_val, val_loss
        else:
            score_on, score_y, watch = model.forward(X_train), Y_train, train_loss
        if metric is not None:
            key = ("val_" if has_val else "") + metric_name
            value = metric(score_on, score_y)
            history[key].append(value)
            line += f"  {key} {value:.4f}"

        if not np.isfinite(train_loss):
            if verbose:
                print(line + "  (loss is not finite, stopping: try a smaller learning rate)")
            break

        # saving
        if run_dir is not None and save_fn is not None:
            save_fn(os.path.join(run_dir, "weights", "last.npz"))
            if watch < best:
                best = watch
                save_fn(os.path.join(run_dir, "weights", "best.npz"))
                line += "  * best"
        elif watch < best:
            best = watch
            line += "  * best"
        if verbose:
            print(line)

    if run_dir is not None:
        with open(os.path.join(run_dir, "results.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            keys = list(history)
            writer.writerow(keys)
            for row in zip(*(history[k] for k in keys)):
                writer.writerow(row)
        if verbose:
            print(f"Saved to {run_dir}")
    return history