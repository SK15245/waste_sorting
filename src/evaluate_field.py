"""Evaluate labeled campus photos organized as data/Thực tế/<RealWaste label>/<image>."""
import paths
import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report, f1_score

from baseline import table
from course_model import load_classifiers, predict_probabilities
from waste_cnn import active_full_run, load_checkpoint, predict_image
from accuracy_model import ImageClassifier, active_accuracy_checkpoint


def main():
    root=paths.ROOT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=paths.DATA / "Thực tế")
    course_path = paths.COURSE_MODELS
    default_model = course_path if course_path.is_file() else root/'models'/'realwaste_cnn.pt'
    full_path = active_full_run(root/'reports'/'results/full_data') / "deployed.pt"
    if full_path.is_file():
        default_model = full_path
    if paths.encoders_present(root):
        default_model = active_accuracy_checkpoint(paths.RESULTS) or default_model
    parser.add_argument("--model", type=Path, default=default_model,
                        help="A lecture classifiers.joblib bundle or a CNN .pt checkpoint")
    parser.add_argument("--output",type=Path,default=paths.RESULTS/"campus"/"latest")
    args=parser.parse_args()
    classical = args.model.suffix.lower() == ".joblib"
    fusion = not classical and torch.load(args.model,map_location="cpu",weights_only=True).get("model_type") == "dino_fusion"
    if fusion:
        model = ImageClassifier(root,args.model)
        labels,threshold,method=model.labels,model.threshold,model.name
    elif classical:
        models = load_classifiers(args.model)
        method, entry = next(iter(models.items()))
        model, threshold = entry["model"], entry["threshold"]
        labels = model.classes_.tolist()
    else:
        model,labels,temp,threshold=load_checkpoint(args.model)
        method = "Logistic Regression + EfficientNet-B0" if "trash" in labels else type(model).__name__
    torch.set_num_threads(3)
    rows=[]
    for p in sorted(args.folder.glob("*/*")):
        if p.suffix.lower() not in {".jpg",".jpeg",".png",".webp"}: continue
        label=p.parent.name.lower()
        if label not in labels: parser.error(f"Unknown class: {label}. Allowed: {labels}")
        with Image.open(p) as source:
            img=ImageOps.exif_transpose(source).convert("RGB")
        if fusion:
            probs = model.predict(img)[0]
        else:
            probs = predict_probabilities(model,img) if classical else predict_image(model,img,temp)[0]
        predicted = labels[int(probs.argmax())]
        rows.append(dict(path=p.relative_to(args.folder).as_posix(),actual=label,predicted=predicted,
                         confidence=float(probs.max()),uncertain=predicted=="trash" or threshold is None or bool(probs.max()<threshold)))
    if not rows: parser.error("No labeled images in the input folder")
    y=[r["actual"] for r in rows]; pred=[r["predicted"] for r in rows]
    output=dict(model=method, checkpoint=args.model.name, threshold=threshold,
                n=len(rows), counts=dict(Counter(y)), accuracy=accuracy_score(y,pred),
                macro_f1_observed=f1_score(y,pred,labels=sorted(set(y)),average="macro",zero_division=0),
                per_class=classification_report(y,pred,labels=labels,zero_division=0,output_dict=True))
    args.output.mkdir(parents=True,exist_ok=True)
    table(args.output/"predictions.csv",rows)
    (args.output/"evaluation.json").write_text(json.dumps(output,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in output.items() if k!="per_class"},indent=2))


if __name__=="__main__":
    main()
