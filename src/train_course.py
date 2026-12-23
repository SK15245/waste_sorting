"""Train the lecture classifiers and a separate K-means experiment on RealWaste."""
import paths
import argparse
import csv
import io
import json
import tempfile
import zipfile
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageOps
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, adjusted_rand_score, confusion_matrix, f1_score
from sklearn.model_selection import ParameterGrid
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from baseline import features


ROOT = paths.ROOT
MODELS = {
    "Cây quyết định": (DecisionTreeClassifier(criterion="entropy", class_weight="balanced", random_state=42),
                        {"max_depth": [8, 16], "min_samples_leaf": [3, 9]}),
    "Gaussian Naive Bayes": (GaussianNB(), {"var_smoothing": [1e-6, 1e-3, 1e-2]}),
    "Random Forest": (RandomForestClassifier(n_estimators=160, class_weight="balanced", n_jobs=3, random_state=42),
                      {"min_samples_leaf": [1, 3], "max_features": ["sqrt"]}),
    "Logistic Regression": (make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1500)),
                            {"logisticregression__C": [0.01, 0.1, 1.0]}),
}


def load_data(manifest, archive, validation_only=False):
    with manifest.open(encoding="utf-8-sig") as stream:
        rows = [row for row in csv.DictReader(stream) if row["domain"] == "RealWaste"
                and not (validation_only and row["split"] == "test")]
    vectors = []
    with zipfile.ZipFile(archive) as images:
        for i, row in enumerate(rows, 1):
            with Image.open(io.BytesIO(images.read(row["path"]))) as img:
                vectors.append(features(ImageOps.exif_transpose(img).convert("RGB")))
            if i % 1000 == 0:
                print(f"Features: {i}/{len(rows)}", flush=True)
    x = np.stack(vectors)
    y = np.array([r["label"] for r in rows])
    splits = np.array([r["split"] for r in rows])
    return {key: (x[splits == key], y[splits == key]) for key in ("train", "validation", "test")}


def cutoff(model, x, y):
    prob = model.predict_proba(x)
    correct = model.classes_[prob.argmax(axis=1)] == y
    for threshold in np.arange(0.40, 1.001, 0.01):
        mask = prob.max(axis=1) >= threshold
        if mask.sum() >= 30 and correct[mask].mean() >= .90:
            return round(float(threshold), 2)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--realwaste", type=Path, default=paths.REALWASTE_ZIP)
    parser.add_argument("--results", type=Path, default=paths.RESULTS)
    parser.add_argument("--validation-only", action="store_true",
                        help="Repeat the training grid without opening test images or replacing the app models.")
    args = parser.parse_args()
    data = load_data(paths.MANIFEST, args.realwaste, args.validation_only)
    x, y = data["train"]
    xv, yv = data["validation"]
    xt, yt = data["test"]
    print(f"Train={len(y)}, validation={len(yv)}, test={len(yt)}, features={x.shape[1]}", flush=True)
    fitted, scores = {}, {}
    for name, (estimator, grid) in MODELS.items():
        trials = []
        best_f1 = -1
        for params in ParameterGrid(grid):
            model = clone(estimator).set_params(**params).fit(x, y)
            score = float(f1_score(yv, model.predict(xv), average="macro"))
            trials.append(dict(parameters=params, validation_macro_f1=score))
            print(f"{name} | {params} | val Macro-F1={score:.4f}", flush=True)
            if score > best_f1:
                best, best_f1, best_params = model, score, params
        fitted[name] = dict(model=best, threshold=cutoff(best, xv, yv), validation_macro_f1=best_f1)
        scores[name] = dict(validation_macro_f1=best_f1, parameters=best_params, trials=trials)
    winner = max(scores, key=lambda key: scores[key]["validation_macro_f1"])
    if args.validation_only:
        out = args.results / "course"
        out.mkdir(parents=True, exist_ok=True)
        report = dict(train=len(y), validation=len(yv), classifiers=scores, winner_by_validation=winner)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=out, delete=False) as temp:
            json.dump(report, temp, ensure_ascii=False, indent=2)
        Path(temp.name).replace(out / "validation_repeat.json")
        print(f"Selected on validation: {winner}", flush=True)
        return
    for name, payload in fitted.items():
        pred = payload["model"].predict(xt)
        scores[name].update(test_macro_f1=f1_score(yt, pred, average="macro"),
                            test_accuracy=accuracy_score(yt, pred), threshold=payload["threshold"],
                            confusion_matrix=confusion_matrix(yt, pred, labels=sorted(set(y))).tolist())
    clusters = make_pipeline(StandardScaler(), KMeans(n_clusters=len(set(y)), n_init=10, random_state=42)).fit(x)
    ari = adjusted_rand_score(yv, clusters.predict(xv))
    report = dict(counts={k: len(v[1]) for k,v in data.items()}, labels=sorted(set(y)),
                  winner_by_validation=winner, classifiers=scores, kmeans_validation_ari=ari)
    out = args.results / "course"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        staging = Path(tmp)
        joblib.dump(fitted, staging / "classifiers.joblib", compress=3)
        (staging / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        paths.MODELS.mkdir(parents=True, exist_ok=True)
        (staging / "classifiers.joblib").replace(paths.COURSE_MODELS)
        (staging / "evaluation.json").replace(out / "evaluation.json")
    print(f"Selected: {winner}. Test Macro-F1={scores[winner]['test_macro_f1']:.4f}. K-means validation ARI={ari:.4f}.", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        main()
