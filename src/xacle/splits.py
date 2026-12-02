"""Evaluation protocols that respect the task rules.

Rule 1: only the training split may be used for training.
Rule 2: only the validation and test splits may be used for evaluation.

official: train on train, early-stop on validation, report validation and test.
logo:     leave-one-generator-out. For each generation model k, train on training rows
          from all other models, early-stop on validation rows of the seen models, and
          report on validation+test rows of model k. This mimics the 2027 unseen-model setting.
"""
import pandas as pd

from .data import load_average


def official(root):
    train = load_average(root, "train")
    val = load_average(root, "validation")
    test = load_average(root, "test")
    yield "official", train, val, {"validation": val, "test": test}


def logo(root):
    train = load_average(root, "train")
    val = load_average(root, "validation")
    test = load_average(root, "test")
    held_pool = pd.concat([val, test], ignore_index=True)
    for k in sorted(train["model_id"].unique()):
        tr = train[train["model_id"] != k]
        early = val[val["model_id"] != k]
        held = held_pool[held_pool["model_id"] == k]
        if len(held) == 0:
            print(f"[logo] model {k}: no validation/test rows, skipped", flush=True)
            continue
        yield f"logo_{k}", tr, early, {f"heldout_{k}": held}


PROTOCOLS = {"official": official, "logo": logo}
