"""Reproduce feature ablations, domain adaptation and the audit of 9-class errors."""
import paths
import argparse
import csv
import io
import json
import math
import time
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from torchvision import models, transforms

from baseline import COMMON, features, table
from waste_cnn import INFERENCE, NORMALIZE, load_checkpoint, predict_image


def scores(y, pred):
    return dict(macro_f1=round(float(f1_score(y, pred, average="macro")), 5),
                accuracy=round(float(accuracy_score(y, pred)), 5))


def train_eval(x_train, y_train, x_val, y_val, family):
    best_score = -1
    for c in ([1, 10] if family == "SVM" else [.01, .1, 1]):
        estimator = (SVC(C=c, class_weight="balanced") if family == "SVM" else
                     LogisticRegression(C=c, class_weight="balanced", max_iter=700))
        model = make_pipeline(StandardScaler(), estimator).fit(x_train, y_train)
        value = scores(y_val, model.predict(x_val))["macro_f1"]
        if value > best_score:
            best, best_score, cost = model, value, c
    return best, cost, best_score


@torch.inference_mode()
def embeddings(net, images, transform, device, batch=48):
    chunks = []
    for start in range(0, len(images), batch):
        x = torch.stack([transform(img) for img in images[start:start+batch]]).to(device)
        chunks.append(net.avgpool(net.features(x)).flatten(1).cpu().numpy())
    return np.concatenate(chunks)


def inspect_errors(root, out, images, rows, labels, realtest):
    model, names, temp, threshold = load_checkpoint(root/'models'/'realwaste_cnn.pt')
    errors, predictions, latencies = [], [], []
    order = np.random.default_rng(42).permutation(np.flatnonzero(realtest))
    for index in order:
        image = images[index]
        start = time.perf_counter()
        prob, preview, cam = predict_image(model, image, temp)
        duration = 1000 * (time.perf_counter() - start)
        latencies.append(duration)
        pred = names[int(prob.argmax())]
        record = dict(path=rows[index]["path"], actual=labels[index], predicted=pred,
                      probability=round(float(prob.max()), 5), uncertain=bool(prob.max() < threshold))
        predictions.append(record)
        if pred != labels[index] and len(errors) < 30:
            errors.append((record, preview.copy(), cam if cam is not None else preview.copy()))
    table(out / "cnn_predictions.csv", predictions)
    table(out / "errors_30.csv", [dict(id=i+1, **r) for i,(r,_,_) in enumerate(errors)])
    for start in range(0, len(errors), 6):
        sheet = Image.new("RGB",(900, 3*202),"white")
        draw = ImageDraw.Draw(sheet)
        for j, (r, original, cam) in enumerate(errors[start:start+6]):
            x, y = j % 2 * 450, j//2 * 202
            for col, im in enumerate([original,cam]):
                thumb = ImageOps.contain(im,(208,162))
                sheet.paste(thumb,(x+col*212,y))
            draw.text((x,y+164),f"#{start+j+1:02d}   {r['actual']}  ->  {r['predicted']}", fill="black")
            draw.text((x,y+181),f"P={r['probability']:.3f}  |  Original / Grad-CAM",fill="black")
        sheet.save(out / f"errors_{start+1:02d}.jpg",quality=91)
    return dict(cpu_threads=torch.get_num_threads(), warmup=1, timed=len(latencies)-1,
                median_ms=float(np.median(latencies[1:])), p95_ms=float(np.percentile(latencies[1:],95)),
                model_bytes=(root/'models'/'realwaste_cnn.pt').stat().st_size)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=paths.ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--realwaste", type=Path, default=paths.REALWASTE_ZIP)
    parser.add_argument("--trashnet", type=Path, default=paths.TRASHNET_ZIP)
    args=parser.parse_args()
    root=args.root
    out=args.output or root/'reports'/'results'/"experiments"
    out.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(42)
    torch.set_num_threads(3)
    torch.hub.set_dir(str(root/".cache"/"torch"))
    device="cuda" if torch.cuda.is_available() else "cpu"
    with (root/'data'/'manifest.csv').open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    images, hand=[],[]
    seconds=0.
    archives={"RealWaste":args.realwaste, "TrashNet":args.trashnet}
    with zipfile.ZipFile(args.realwaste) as real, zipfile.ZipFile(args.trashnet) as trash:
        for r in rows:
            z=real if r["domain"]=="RealWaste" else trash
            with Image.open(io.BytesIO(z.read(r["path"]))) as src:
                im=ImageOps.exif_transpose(src).convert("RGB")
            start=time.perf_counter()
            hand.append(features(im))
            seconds+=time.perf_counter()-start
            images.append(im.resize((224,224),Image.Resampling.BILINEAR))
    hand=np.asarray(hand,dtype="float32")
    assert hand.shape[1]==176+324+10
    domain,split,y,group=(np.array([r[key] for r in rows]) for key in ["domain","split","label","group"])
    rt=(domain=="RealWaste") & (split=="test")
    train=(domain=="RealWaste") & (split=="train")
    val=(domain=="RealWaste") & (split=="validation")
    print("Preparing ImageNet embeddings",flush=True)
    net=models.efficientnet_b0(weights="DEFAULT").to(device).eval()
    start=time.perf_counter()
    deep=embeddings(net, images, INFERENCE,device)
    deep_s=time.perf_counter()-start
    experiments=[]
    groups={"HSV":hand[:,:176],"HOG":hand[:,176:500],"LBP":hand[:,500:],"HSV+HOG+LBP":hand,"ImageNet EfficientNet-B0":deep}
    for name, x in groups.items():
        family="LR" if x is deep else "SVM"
        model,c,vs=train_eval(x[train],y[train],x[val],y[val],family)
        experiments.append(dict(features=name, estimator=family, dimensions=x.shape[1], C=c, val_f1=vs, **scores(y[rt],model.predict(x[rt]))))
    table(out/"features.csv",experiments)
    same=np.isin(y,COMMON)
    train_common=np.flatnonzero((split=="train") & same)
    strong=transforms.Compose([transforms.RandomResizedCrop(224,scale=(.65,1)),transforms.RandomHorizontalFlip(),
                               transforms.RandAugment(num_ops=2,magnitude=8),transforms.ToTensor(),NORMALIZE])
    aug=embeddings(net,[images[i] for i in train_common],strong,device)
    rng=np.random.default_rng(42)
    adaptation=[]
    chosen=[]
    for source in archives:
        target=next(k for k in archives if k!=source)
        src=train_common[domain[train_common]==source]
        tgt=train_common[domain[train_common]==target]
        # Select ~10% per label and include all same-domain train items of any chosen group.
        group_set=set()
        for label in COMMON:
            pool=tgt[y[tgt]==label]
            limit=round(.1*len(pool))
            for g in rng.permutation(np.unique(group[pool])):
                if np.isin(group[pool],list(group_set)).sum()>=limit:
                    break
                group_set.add(g)
        extra=tgt[np.isin(group[tgt],list(group_set))]
        chosen.extend(dict(source=source, target=target, path=rows[i]["path"],group=group[i]) for i in extra)
        valid=(domain==source)&(split=="validation")&same
        for mode in ["source_only","strong_aug","target_10pct"]:
            xtr, ytr=deep[src],y[src]
            if mode=="strong_aug":
                xtr=np.concatenate([xtr,aug[domain[train_common]==source]])
                ytr=np.concatenate([ytr,ytr])
            if mode=="target_10pct":
                xtr=np.concatenate([xtr,deep[extra]])
                ytr=np.concatenate([ytr,y[extra]])
            model,c,vs=train_eval(xtr,ytr,deep[valid],y[valid],"LR")
            for test_domain in archives:
                test=(domain==test_domain)&(split=="test")&same
                adaptation.append(dict(source=source,target=test_domain,method=mode,C=c,source_original=len(src),
                    extra_target=len(extra) if mode=="target_10pct" else 0,validation_f1=vs,n_test=int(test.sum()),**scores(y[test],model.predict(deep[test]))))
    table(out/"domain.csv",adaptation)
    table(out/"target_train_subset.csv",chosen)
    idx=np.concatenate([rng.choice(np.flatnonzero((domain==d)&(y==c)&(split=="train")),65,replace=False) for d in archives for c in COMMON])
    coords=TSNE(perplexity=30,init="pca",random_state=42).fit_transform(deep[idx])
    fig,ax=plt.subplots(figsize=(7,4))
    for d in archives:
        mask=domain[idx]==d
        ax.scatter(*coords[mask].T,s=11,alpha=.65,label=d)
    ax.legend(); ax.set(title="Embedding ImageNet của 650 ảnh huấn luyện",xlabel="t-SNE 1",ylabel="t-SNE 2")
    fig.tight_layout(); fig.savefig(out/"deep_tsne.png",dpi=145); plt.close(fig)
    stats=inspect_errors(root,out,images,rows,y,rt)
    stats.update(hand_seconds=seconds,deep_seconds=deep_s,device=device,n_images=len(y))
    (out/"timing.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
    print(json.dumps(stats,indent=2),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=3):
        main()
