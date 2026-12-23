"""Grad-CAM on a second domain, brightness outliers, CPU-only matched timing."""
import paths
import argparse
import csv
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from torchvision import models

from baseline import COMMON,features,table
from waste_cnn import INFERENCE,load_checkpoint,predict_image


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=paths.ROOT)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--realwaste",type=Path,default=paths.REALWASTE_ZIP)
    parser.add_argument("--trashnet",type=Path,default=paths.TRASHNET_ZIP)
    a=parser.parse_args()
    out=a.out or a.root/'reports'/'results/experiments'
    torch.set_num_threads(3)
    torch.hub.set_dir(str(a.root/".cache/torch"))
    model,labels,temp,_=load_checkpoint(a.root/'models'/'realwaste_cnn.pt')
    net=models.efficientnet_b0(weights="DEFAULT").eval()
    with (a.root/'data'/'manifest.csv').open(encoding="utf-8-sig") as f: rows=list(csv.DictReader(f))
    def get(z,r):
        with Image.open(io.BytesIO(z.read(r["path"]))) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    with zipfile.ZipFile(a.realwaste) as rw,zipfile.ZipFile(a.trashnet) as tn:
        rng=np.random.default_rng(43)
        candidates=[r for r in rows if r["domain"]=="RealWaste" and r["split"]=="test"]
        records=[]
        for j,i in enumerate(rng.choice(len(candidates),65,replace=False)):
            img=get(rw,candidates[i]); start=time.perf_counter(); features(img)
            t1=time.perf_counter()
            with torch.inference_mode(): net.avgpool(net.features(INFERENCE(img).unsqueeze(0)))
            t2=time.perf_counter(); predict_image(model,img,temp); t3=time.perf_counter()
            if j>=5: records.append(dict(path=candidates[i]["path"],hand_ms=(t1-start)*1000,
                embedding_ms=(t2-t1)*1000,cnn_cam_ms=(t3-t2)*1000))
        table(out/"cpu_latency.csv",records)
        page=Image.new("RGB",(900,600),"white"); draw=ImageDraw.Draw(page); samples=[]
        for label in COMMON:
            eligible=[r for r in rows if r["domain"]=="TrashNet" and r["split"]=="test" and r["label"]==label]
            for r in rng.permutation(eligible):
                img=get(tn,r); p,vis,cam=predict_image(model,img,temp)
                pred=labels[int(p.argmax())]
                if pred==label or cam is None: continue
                j=len(samples); x=j%2*450; y=j//2*200
                for k,im in enumerate([vis,cam]): page.paste(ImageOps.contain(im,(212,160)),(x+215*k,y))
                draw.text((x,y+166),f"{label} -> {pred}  |  {float(p.max()):.3f}",fill="black")
                samples.append(dict(path=r["path"],actual=label,predicted=pred,probability=float(p.max())))
                break
        table(out/"cross_cam.csv",samples); page.save(out/"cross_cam.jpg",quality=93)
        unusual=[]
        page=Image.new("RGB",(880,220),"white"); draw=ImageDraw.Draw(page)
        for d,z in [("RealWaste",rw),("TrashNet",tn)]:
            sort=sorted((r for r in rows if r["domain"]==d),key=lambda r:float(r["brightness"]))
            for r in [sort[0],sort[-1]]:
                x=220*len(unusual); img=get(z,r)
                page.paste(ImageOps.contain(img,(210,175)),(x,0))
                draw.text((x,178),f"{d}  Y={r['brightness']}",fill="black")
                unusual.append({k:r[k] for k in ["domain","path","label","brightness"]})
        table(out/"exposure_extremes.csv",unusual);page.save(out/"exposure_extremes.jpg",quality=92)
    print({k:round(float(np.median([r[k] for r in records])),2) for k in ["hand_ms","embedding_ms","cnn_cam_ms"]})


if __name__=="__main__":
    main()
