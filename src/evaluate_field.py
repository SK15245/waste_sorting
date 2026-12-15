"""Evaluate labeled campus photos organized as field_photos/<RealWaste label>/<image>."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report, f1_score

from baseline import table
from paths import CNN_MODEL, RESULTS
from waste_cnn import load_checkpoint, predict_image


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--model",type=Path,default=CNN_MODEL)
    parser.add_argument("--output",type=Path,default=RESULTS/"campus")
    args=parser.parse_args()
    model,labels,temp,threshold=load_checkpoint(args.model)
    torch.set_num_threads(3)
    rows=[]
    for p in sorted(args.folder.glob("*/*")):
        if p.suffix.lower() not in {".jpg",".jpeg",".png",".webp"}: continue
        label=p.parent.name.lower()
        if label not in labels: parser.error(f"Unknown class: {label}. Allowed: {labels}")
        with Image.open(p) as source:
            img=ImageOps.exif_transpose(source).convert("RGB")
        probs,_,_=predict_image(model,img,temp)
        rows.append(dict(path=p.relative_to(args.folder).as_posix(),actual=label,predicted=labels[int(probs.argmax())],
                         confidence=float(probs.max()),uncertain=bool(probs.max()<threshold)))
    if not rows: parser.error("No labeled images in the input folder")
    y=[r["actual"] for r in rows]; pred=[r["predicted"] for r in rows]
    output=dict(n=len(rows), counts=dict(Counter(y)), accuracy=accuracy_score(y,pred),
                macro_f1_observed=f1_score(y,pred,labels=sorted(set(y)),average="macro",zero_division=0),
                per_class=classification_report(y,pred,labels=labels,zero_division=0,output_dict=True))
    args.output.mkdir(parents=True,exist_ok=True)
    table(args.output/"predictions.csv",rows)
    (args.output/"evaluation.json").write_text(json.dumps(output,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in output.items() if k!="per_class"},indent=2))


if __name__=="__main__":
    main()
