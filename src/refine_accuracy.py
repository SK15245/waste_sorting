"""Fine-tune the last DINOv2 block on spatial tokens at a second resolution."""
import paths
import copy
import csv
import io
from contextlib import ExitStack
import zipfile

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from torch import nn

from train_full_data import add_noise
from waste_cnn import INFERENCE
from waste_dino import encoder


def pool_tokens(tokens):
    cls, patches=tokens[:,:1],tokens[:,1:]
    side=int(patches.shape[1]**.5)
    grid=patches.transpose(1,2).reshape(len(cls),patches.shape[-1],side,side)
    pooled=nn.functional.avg_pool2d(grid,2).flatten(2).transpose(1,2)
    return torch.cat((cls,pooled),1)


def prefix(net,pixels):
    hidden=net.embeddings(pixels)
    for block in net.encoder.layer[:-1]:
        hidden=block(hidden)
    return pool_tokens(hidden)


class TunedBlock(nn.Module):
    def __init__(self,net,classes):
        super().__init__()
        self.block=copy.deepcopy(net.encoder.layer[-1])
        self.norm=copy.deepcopy(net.layernorm)
        self.head=nn.Linear(net.config.hidden_size*2,classes)

    def forward(self,tokens):
        values=self.norm(self.block(tokens))
        return self.head(torch.cat((values[:,0],values[:,1:].mean(1)),dim=1))


@torch.inference_mode()
def collect_tokens(root,net,dev,cache_dir):
    with (root/'data'/'manifest.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    held=[i for i,r in enumerate(rows) if r['split']!='train']
    positions={idx:j for j,idx in enumerate(held)}
    shape=(65,net.config.hidden_size)
    result={}
    for view in ('clean','aug','dark_noise','blur'):
        n=len(rows) if view in ('clean','aug') else len(held)
        result[view]=torch.from_file(str(cache_dir/(view+'.bin')),shared=True,
                                     size=n*shape[0]*shape[1],dtype=torch.float16).view(n,*shape)
    pending,keys=[],[]
    def flush():
        if not pending: return
        with torch.autocast(device_type=dev.type,enabled=dev.type=='cuda'):
            stored=prefix(net,torch.stack(pending).to(dev)).half().cpu()
        for (view,i),val in zip(keys,stored):
            result[view][i].copy_(val)
        pending.clear();keys.clear()
    with ExitStack() as stack:
        archives={d:stack.enter_context(zipfile.ZipFile(p)) for d,p in
                  [('RealWaste',paths.REALWASTE_ZIP),('TrashNet',paths.TRASHNET_ZIP)]}
        for i,r in enumerate(rows):
            with Image.open(io.BytesIO(archives[r['domain']].read(r['path']))) as src:
                clean=ImageOps.exif_transpose(src).convert('RGB').resize((224,224),Image.Resampling.BILINEAR)
            rng=np.random.default_rng(59193+i)
            aug=ImageOps.mirror(clean) if rng.random()<.5 else clean
            aug=ImageEnhance.Brightness(aug).enhance(rng.uniform(.55,1.2)).filter(ImageFilter.GaussianBlur(rng.uniform(0,1.6)))
            views={'clean':clean,'aug':add_noise(aug,rng,rng.uniform(0,14))}
            if i in positions:
                views['dark_noise']=add_noise(ImageEnhance.Brightness(clean).enhance(.6),np.random.default_rng(981207+i),13)
                views['blur']=clean.filter(ImageFilter.GaussianBlur(1.65))
            for v,img in views.items():
                pending.append(INFERENCE(img));keys.append((v,i if v in ('clean','aug') else positions[i]))
                if len(pending)==32: flush()
            if (i+1)%1000==0:print(f'Fine-tuning features: {i+1}/{len(rows)}',flush=True)
    flush()
    return result,np.array(held)


@torch.inference_mode()
def predictions(net,cache,held,mask,dev):
    net.eval()
    answer={}
    for v in ('clean','dark_noise','blur'):
        idx=np.flatnonzero(mask) if v=='clean' else np.flatnonzero(mask[held])
        answer[v]=torch.cat([net(cache[v][chunk].to(dev,dtype=torch.float32)).cpu()
                             for chunk in torch.from_numpy(idx).split(64)]).numpy()
    return answer


def fit_block(pretrained,cache,held,y,fitmask,labels,dev,budget,validate=None):
    torch.manual_seed(804)
    ids=torch.from_numpy(np.flatnonzero(fitmask))
    targets=torch.from_numpy(np.searchsorted(labels,y))
    net=TunedBlock(pretrained,len(labels)).to(dev)
    opt=torch.optim.AdamW([{'params':net.block.parameters(),'lr':2e-5},
                           {'params':net.norm.parameters(),'lr':6e-5},
                           {'params':net.head.parameters(),'lr':.0006}],weight_decay=.02)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=35,eta_min=3e-6)
    history=[];best_key=(-1.,-1.);best_epoch=0
    for epoch in range(1,budget+1):
        net.train()
        for batch in torch.randperm(2*len(ids)).split(64):
            image=ids[batch%len(ids)]
            aug=batch>=len(ids)
            tokens=cache['clean'][image]
            tokens[aug]=cache['aug'][image[aug]]
            opt.zero_grad(set_to_none=True)
            logits=net(tokens.to(dev,dtype=torch.float32))
            loss=nn.functional.cross_entropy(logits,targets[image].to(dev),label_smoothing=.035)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
        sched.step()
        if validate is None:
            if epoch==budget or epoch%5==0: print(f'Full-data DINO epoch {epoch}/{budget}',flush=True)
            continue
        mask,old_logits,domains=validate
        new=predictions(net,cache,held,mask,dev)
        local=(-1.,-1.)
        for mix in (.2,.4,.6,.8,1.):
            combined={k:mix*new[k]+(1-mix)*a for k,a in old_logits.items()}
            key=(float(np.mean(labels[combined['clean'].argmax(1)][domains=='RealWaste']==y[mask][domains=='RealWaste'])),
                 float(np.mean([np.mean(labels[a.argmax(1)]==y[mask]) for a in combined.values()])))
            local=max(local,key)
            if key>best_key:
                best_key=key; best_epoch=epoch;best_mix=mix;best_logits=combined
                best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        history.append({'epoch':epoch,'validation_top1':local[0]})
        print(f'DINO fine-tune epoch {epoch}: validation top-1 {local[0]:.4f}',flush=True)
        if local[0]>=.98 or epoch-best_epoch>=7:break
    if validate is None:
        return {k:v.detach().cpu() for k,v in net.state_dict().items()}
    return dict(key=best_key,epoch=best_epoch,mix=best_mix,logits=best_logits,state=best_state,history=history)
