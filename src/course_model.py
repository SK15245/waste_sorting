"""Load the trained lecture classifiers in validation rank order."""
import paths
import json

import joblib

from baseline import features


def load_classifiers(path):
    models = joblib.load(path)
    if all("validation_macro_f1" in entry for entry in models.values()):
        scores = {name: entry["validation_macro_f1"] for name, entry in models.items()}
    else:
        # Older checkpoints stored validation results only in the adjacent report.
        report = json.loads((paths.RESULTS / "course" / "evaluation.json" if path == paths.COURSE_MODELS else path.with_name("evaluation.json")).read_text(encoding="utf-8"))
        scores = {name: entry["validation_macro_f1"] for name, entry in report["classifiers"].items()}
    return {name: models[name] for name in sorted(models, key=scores.__getitem__, reverse=True)}


def predict_probabilities(model, image):
    return model.predict_proba([features(image)])[0]
