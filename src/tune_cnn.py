"""Controlled validation-only study of MobileNetV3 hyperparameters."""
import paths
import argparse
import csv
import io
import random
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import f1_score
from torch import nn
from torchvision import transforms

from baseline import table
from train_cnn import AUGMENT, encode
from waste_cnn import INFERENCE, NORMALIZE, build


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=paths.ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--realwaste", type=Path, default=paths.REALWASTE_ZIP)
    args=parser.parse_args()
    root=args.root
    out=args.output or root/'reports'/'results'/"experiments"
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(3)
    torch.hub.set_dir(str(root/".cache"/"torch"))
    device="cuda" if torch.cuda.is_available() else "cpu"
    with (root/'data'/'manifest.csv').open(encoding="utf-8-sig") as f:
        rows=[r for r in csv.DictReader(f) if r["domain"]=="RealWaste" and r["split"]!="test"]
    labels=sorted(set(r["label"] for r in rows))
    data={"train":[],"validation":[]}
    cache=root/".cache"/"realwaste224"
    with zipfile.ZipFile(args.realwaste) as z:
        for r in rows:
            path=cache/r["label"]/Path(r["path"]).with_suffix(".png").name
            if not path.exists():
                with Image.open(io.BytesIO(z.read(r["path"]))) as src:
                    img=ImageOps.exif_transpose(src).convert("RGB").resize((224,224),Image.Resampling.BILINEAR)
                path.parent.mkdir(exist_ok=True,parents=True)
                img.save(path,compress_level=1)
            with Image.open(path) as src:
                data[r["split"]].append((src.convert("RGB"), labels.index(r["label"])))
    torch.manual_seed(42)
    encoder=build("mobilenet_v3_small",len(labels),pretrained=True).to(device).eval()
    trunk=encoder.features[:-2]
    xt,y=encode(trunk,data["train"],INFERENCE,device,48)
    xv,yv=encode(trunk,data["validation"],INFERENCE,device,48)
    strong=transforms.Compose([transforms.RandomResizedCrop(224,scale=(.65,1)),transforms.RandomHorizontalFlip(),
                              transforms.RandAugment(num_ops=2,magnitude=8),transforms.ToTensor(),NORMALIZE])
    encoded={}
    for name,transform in [("standard",AUGMENT),("strong",strong)]:
        torch.manual_seed(42)
        encoded[name]=encode(trunk,data["train"],transform,device,48)[0]
    log=[]
    for rate,depth,aug in [(.00025,2,"standard"),(.0001,2,"standard"),(.00025,1,"standard"),(.00025,2,"strong")]:
        torch.manual_seed(42)
        net=build("mobilenet_v3_small",len(labels),pretrained=True).to(device).eval()
        net.requires_grad_(False)
        yy=torch.cat([y,y])
        xx=torch.cat([xt,encoded[aug]])
        weight=len(yy)/(len(labels)*torch.bincount(yy))
        loss_fn=nn.CrossEntropyLoss(weight=weight.to(device))
        for stage,epochs,lr in [("head",2,.001),("tune",3,rate)]:
            net.classifier.requires_grad_(True)
            if stage=="tune":
                net.features[-depth:].requires_grad_(True)
            opt=torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=lr)
            def forward(x):
                return net.classifier(net.avgpool(net.features[-2:](x)).flatten(1))
            for epoch in range(1,epochs+1):
                net.eval()
                net.classifier.train()
                if stage=="tune": net.features[-depth:].train()
                for ids in torch.randperm(len(yy)).split(48):
                    opt.zero_grad(set_to_none=True)
                    loss=loss_fn(forward(xx[ids].float().to(device)),yy[ids].to(device))
                    loss.backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    pred=torch.cat([forward(a.to(device).float()).argmax(1).cpu() for a in xv.split(48)])
                log.append(dict(tuning_lr=rate,opened_blocks=depth,augmentation=aug,
                                stage=stage,epoch=epoch,validation_macro_f1=float(f1_score(yv,pred,average="macro"))))
        table(out/"sensitivity.csv",log)
        print(rate,depth,aug,log[-1]["validation_macro_f1"],flush=True)


if __name__=="__main__":
    main()
