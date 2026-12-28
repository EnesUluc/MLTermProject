"""Separate dry run, protocol snapshot, single evaluation and offline reporting."""
import os
for var in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[var] = "1"
os.environ["MPLBACKEND"] = "Agg"

import argparse
import hashlib
import json
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from features_and_pipelines import NicheMLP as MLPClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix, classification_report
from data_utils import (get_project_root, load_clean_avonet, MORPH_COLS, GROUP_COL,
                        TARGET_COL, ID_COL)
from features_and_pipelines import build_pipeline
from split_and_baseline import create_family_holdout_split, build_linear_pipeline

ROOT = get_project_root()
OUT = ROOT / "results" / "final"
LOCK = ROOT / "results" / "protocol.json"
MODELS = ["MLP", "Majority", "LogReg11"]
METRICS = ["macro_f1", "weighted_f1", "accuracy"]
REPS = 5000


def estimators():
    mlp = MLPClassifier(hidden_layer_sizes=(128, 64), alpha=0.01,
                        early_stopping=True, max_iter=500, random_state=42)
    return [build_pipeline(mlp, add_ratios=True), DummyClassifier(strategy="most_frequent"),
            build_linear_pipeline()]


def predict_once(train, sample):
    frame = sample[[ID_COL, GROUP_COL, TARGET_COL]].copy()
    for name, model in zip(MODELS, estimators()):
        model.fit(train[MORPH_COLS], train[TARGET_COL])
        frame[name] = model.predict(sample[MORPH_COLS])
    return frame


def scores(cm, keep):
    # Supports arbitrary leading dimensions, including bootstrap and model axes.
    tp = cm.diagonal(axis1=-2, axis2=-1)
    support = cm.sum(axis=-1)
    denom = support + cm.sum(axis=-2)
    f1 = 2 * tp / np.maximum(denom, 1)
    n = support.sum(axis=-1)
    return np.stack([f1[..., keep].mean(axis=-1), (support*f1).sum(axis=-1)/n,
                     tp.sum(axis=-1)/n], axis=-1)


def summarize(frame, labels, dest, reps=REPS):
    import matplotlib.pyplot as plt
    import seaborn as sns
    # Always count all predictions, including Scavenger false positives.
    keep = np.isin(labels, frame[TARGET_COL].unique())
    blocks = np.array([[confusion_matrix(g[TARGET_COL], g[m], labels=labels)
                        for m in MODELS] for _, g in frame.groupby(GROUP_COL)])
    total = blocks.sum(axis=0)
    points = scores(total, keep)
    rng = np.random.default_rng(42)
    k = len(blocks)
    # Same family multiplicities across all three models, no refitting.
    weights = rng.multinomial(k, np.full(k, 1/k), size=reps)
    draws = scores((weights @ blocks.reshape(k, -1)).reshape(reps, *total.shape), keep)
    rows = []
    for i, name in enumerate(MODELS):
        for j, metric in enumerate(METRICS):
            lo, hi = np.quantile(draws[:, i, j], [.025, .975])
            rows.append([name, metric, points[i,j], lo, hi])
            if i:
                lo, hi = np.quantile(draws[:,0,j]-draws[:,i,j], [.025,.975])
                rows.append(["MLP minus "+name, metric, points[0,j]-points[i,j], lo, hi])
    pd.DataFrame(rows, columns=["comparison","metric","estimate","low95","high95"]).to_csv(
        dest/"metrics.csv", index=False)
    for name, cm in zip(MODELS, total):
        pd.DataFrame(cm, index=labels, columns=labels).to_csv(dest/(name+"_counts.csv"))
    report = classification_report(frame[TARGET_COL], frame.MLP, labels=labels,
                                   output_dict=True, zero_division=0)
    per_class = pd.DataFrame([report[c] for c in labels], index=labels)
    per_class.loc[~keep, ["recall","f1-score"]] = np.nan
    per_class.to_csv(dest/"class_scores.csv")
    errors = frame[frame.MLP != frame[TARGET_COL]]
    errors.to_csv(dest/"errors.csv", index=False)
    frame.assign(correct=frame.MLP == frame[TARGET_COL]).groupby(GROUP_COL).correct.agg(
        ["size","mean"]).rename(columns={"mean":"accuracy"}).to_csv(dest/"family.csv")
    fig, ax = plt.subplots(figsize=(10,7), layout="constrained")
    mat = total[0][keep]
    sns.heatmap(mat/mat.sum(axis=1,keepdims=True), xticklabels=labels,
                yticklabels=np.array(labels)[keep], annot=True, fmt=".2f",
                cmap="Blues", vmin=0, vmax=1, ax=ax)
    ax.set(xlabel="Predicted niche", ylabel="Observed niche", title="MLP · fraction within each observed class")
    plt.xticks(rotation=45, ha="right")
    fig.savefig(dest/"confusion.png", dpi=240)
    plt.close(fig)
    return points


def protocol(train):
    files = [*sorted((ROOT/"src").glob("*.py")), ROOT/"requirements.txt",
             ROOT/"data"/"AVONET1_BirdLife.csv"]
    return dict(features=MORPH_COLS, pipeline="11 traits + 3 beak ratios, log1p, StandardScaler",
                mlp=estimators()[0][-1].get_params(), decision="predict (argmax), no calibration",
                baselines=["most frequent", "M2 default logistic, 11 log-scaled standardized traits"],
                labels=sorted(train[TARGET_COL].unique()), metrics=METRICS,
                primary="Macro F1 over nine supported classes, excluding Scavenger",
                uncertainty=f"{REPS} paired family bootstrap draws, fixed nine labels, zero division = 0, seed 42",
                sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check","freeze","evaluate","report"])
    mode = parser.parse_args().mode
    if mode == "report":
        summarize(pd.read_csv(OUT/"predictions.csv"), json.loads(LOCK.read_text())["labels"], OUT)
        return
    train, holdout = create_family_holdout_split(load_clean_avonet()[0])
    if mode == "check":
        from sklearn.metrics import f1_score, accuracy_score
        a,b = next(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(
            train, train[TARGET_COL], train[GROUP_COL]))
        frame = predict_once(train.iloc[a], train.iloc[b])
        with TemporaryDirectory() as tmp:
            points = summarize(frame, sorted(train[TARGET_COL].unique()), Path(tmp))
            for i, name in enumerate(MODELS):
                y, p = frame[TARGET_COL], frame[name]
                np.testing.assert_allclose(points[i], [
                    f1_score(y,p,average="macro",labels=sorted(y.unique()),zero_division=0),
                    f1_score(y,p,average="weighted",zero_division=0),accuracy_score(y,p)])
        print("PASS: training-only rehearsal. Holdout not scored.")
        return
    spec = json.dumps(protocol(train), indent=2, sort_keys=True)
    if mode == "freeze":
        with LOCK.open("x", encoding="utf-8") as f:
            f.write(spec)
        return
    if LOCK.read_text() != spec:
        raise SystemExit("Protocol changed. Evaluation blocked.")
    OUT.mkdir(exist_ok=False)
    frame = predict_once(train, holdout)
    frame.to_csv(OUT/"predictions.csv", index=False)
    summarize(frame, json.loads(spec)["labels"], OUT)


if __name__ == "__main__":
    main()
