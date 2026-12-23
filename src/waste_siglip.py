"""Complement DINOv2 with SigLIP2 image features on the same source images."""
import paths
import csv
import io
from contextlib import ExitStack
from pathlib import Path
import zipfile

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from torchvision import transforms

from train_full_data import add_noise
from waste_dino import SIZE,crop_view

REVISION='f775b65a79762255128c981547af89addcfe0f88'
SIG_INPUT=transforms.Compose([transforms.Resize((384,384)),transforms.ToTensor(),transforms.Normalize([.5]*3,[.5]*3)])


def vision_model(root,dev,download=False):
    from transformers import SiglipVisionModel
    folder=root/'.cache/siglip2-base-384'
    if download and not (folder/'model.safetensors').is_file():
        from huggingface_hub import snapshot_download
        snapshot_download('google/siglip2-base-patch16-384',revision=REVISION,
                          allow_patterns=['config.json','model.safetensors','preprocessor_config.json'],local_dir=folder)
    net,loading=SiglipVisionModel.from_pretrained(folder,local_files_only=True,output_loading_info=True)
    if loading['missing_keys'] or loading['mismatched_keys']:
        raise ValueError('SigLIP vision weights did not load completely')
    return net.eval().to(dev)


def sig_descriptor(net,px):
    out=net(pixel_values=px)
    return torch.cat((out.pooler_output,out.last_hidden_state.mean(1)),1)


@torch.inference_mode()
def prepare_sig(root,base_cache):
    saved=base_cache.with_name(base_cache.stem+'-siglip2-v1.npz')
    if saved.exists():return saved
    with (root/'data'/'manifest.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net=vision_model(root,dev,True)
    arrays={v:np.zeros((len(rows),1536),dtype=np.float16) for v in ('clean','aug','dark_noise','blur')}
    pending,keys=[],[]
    def flush():
        if not pending:return
        with torch.autocast(device_type=dev.type,enabled=dev.type=='cuda'):
            vals=sig_descriptor(net,torch.stack(pending).to(dev)).float().cpu().numpy()
        for (v,i),vec in zip(keys,vals):arrays[v][i]=vec
        pending.clear();keys.clear()
    with ExitStack() as stack:
        archives={k:stack.enter_context(zipfile.ZipFile(p)) for k,p in
                  [('RealWaste',paths.REALWASTE_ZIP),('TrashNet',paths.TRASHNET_ZIP)]}
        for i,r in enumerate(rows):
            with Image.open(io.BytesIO(archives[r['domain']].read(r['path']))) as src:
                img=ImageOps.exif_transpose(src).convert('RGB')
            rng=np.random.default_rng(384051+i)
            aug=ImageEnhance.Brightness(crop_view(img)).enhance(rng.uniform(.55,1.25))
            aug=aug.resize((SIZE,SIZE),Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(rng.uniform(0,1.7)))
            views={'clean':img,'aug':add_noise(aug,rng,rng.uniform(0,15))}
            if r['split']!='train':
                small=img.resize((224,224),Image.Resampling.BILINEAR)
                views['dark_noise']=add_noise(ImageEnhance.Brightness(small).enhance(.6),np.random.default_rng(981207+i),13)
                views['blur']=small.filter(ImageFilter.GaussianBlur(1.65))
            for v,im in views.items():
                pending.append(SIG_INPUT(im));keys.append((v,i))
                if len(keys)==16:flush()
            if (i+1)%1000==0:print(f'SigLIP2: {i+1}/{len(rows)} images',flush=True)
        flush()
    tmp=saved.with_suffix('.tmp.npz')
    np.savez(tmp,**arrays)
    tmp.replace(saved)
    return saved
