"""Prepare augmented descriptors for clean-accuracy experiments on the existing split."""
import paths
import csv
import hashlib
import io
from contextlib import ExitStack
from pathlib import Path
import zipfile

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from train_full_data import add_noise
from waste_cnn import INFERENCE, active_full_run, load_checkpoint
from waste_dino import DINO_INPUT, SIZE, REVISION, crop_view, descriptor, encoder


ROOT = paths.ROOT
VIEWS = ('clean','crop','aug','dark_noise','dark_crop','blur','blur_crop')


@torch.inference_mode()
def prepare(root):
    results = root/'reports'/'results'
    parent = active_full_run(results/'full_data')
    source = root/'data'/'manifest.csv'
    with source.open(encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    signature = hashlib.sha256(source.read_bytes()+(parent/'evaluation_model.pt').read_bytes()
                               +REVISION.encode()+str(SIZE).encode()+b'views-v1').hexdigest()[:16]
    folder = root/'.cache'/'accuracy_features'
    folder.mkdir(exist_ok=True,parents=True)
    saved = folder/(signature+'.npz')
    if saved.exists():
        return saved,parent
    cnn,labels,_,_ = load_checkpoint(parent/'evaluation_model.pt')
    if labels!=sorted({r['label'] for r in rows}):
        raise ValueError('Label order mismatch')
    groups = {}
    for r in rows:
        if groups.setdefault(r['group'],r['split'])!=r['split']:
            raise ValueError('Image group crosses split boundaries')
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cnn.to(dev)
    dino = encoder(root,dev,download=True)
    vectors = {view:np.zeros((len(rows),1536),dtype=np.float16) for view in VIEWS}
    cnn_scores = {view:np.zeros((len(rows),len(labels)),dtype=np.float32) for view in VIEWS}
    images,ids = [],[]
    def flush():
        if not ids:
            return
        px = torch.stack([DINO_INPUT(im) for im in images]).to(dev)
        with torch.autocast(device_type=dev.type,enabled=dev.type=='cuda'):
            desc = descriptor(dino,px).float().cpu().numpy()
        scores = cnn(torch.stack([INFERENCE(im) for im in images]).to(dev)).cpu().numpy()
        for j,(view,i) in enumerate(ids):
            vectors[view][i]=desc[j]
            cnn_scores[view][i]=scores[j]
        images.clear()
        ids.clear()
    with ExitStack() as stack:
        archives={k:stack.enter_context(zipfile.ZipFile(v)) for k,v in
                  [('RealWaste',paths.REALWASTE_ZIP),('TrashNet',paths.TRASHNET_ZIP)]}
        for i,r in enumerate(rows):
            with Image.open(io.BytesIO(archives[r['domain']].read(r['path']))) as src:
                img=ImageOps.exif_transpose(src).convert('RGB')
            rng=np.random.default_rng(384051+i)
            aug=ImageEnhance.Brightness(crop_view(img)).enhance(rng.uniform(.55,1.25))
            aug=aug.resize((SIZE,SIZE),Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(rng.uniform(0,1.7)))
            views={'clean':img,'crop':crop_view(img),'aug':add_noise(aug,rng,rng.uniform(0,15))}
            if r['split']!='train':
                small=img.resize((224,224),Image.Resampling.BILINEAR)
                dark=add_noise(ImageEnhance.Brightness(small).enhance(.6),np.random.default_rng(981207+i),13)
                blur=small.filter(ImageFilter.GaussianBlur(1.65))
                views.update(dark_noise=dark,dark_crop=crop_view(dark),blur=blur,blur_crop=crop_view(blur))
            for view,im in views.items():
                ids.append((view,i)); images.append(im)
                if len(ids)==16:
                    flush()
            if (i+1)%500==0:
                print(f'DINOv2: {i+1}/{len(rows)} originals',flush=True)
        flush()
    tmp=saved.with_suffix('.tmp.npz')
    np.savez(tmp,**vectors,**{'cnn_'+k:v for k,v in cnn_scores.items()},labels=labels,
             y=[r['label'] for r in rows],splits=[r['split'] for r in rows],domains=[r['domain'] for r in rows])
    tmp.replace(saved)
    return saved,parent


if __name__=='__main__':
    torch.set_num_threads(3)
    print(prepare(ROOT),flush=True)
