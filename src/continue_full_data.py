"""Continue the ML10 logistic classifier and the last two EfficientNet blocks."""
import paths
import argparse
import csv
import io
import json
import uuid
import zipfile
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from torch import nn

from train_cnn import forward_tail
from train_full_data import VIEWS, add_noise, calibrate_logits, evaluate
from waste_cnn import INFERENCE, activate_full_run, active_full_run, load_checkpoint


ROOT = paths.ROOT
TRAIN_VIEWS = ('clean', 'lighting', 'defocus')


@torch.no_grad()
def cache_inputs(rows, archives, net, device, seed):
    trunk = net.features[:-2].eval()
    cache, keys, pending = {}, [], []
    def flush():
        if pending:
            maps = trunk(torch.stack(pending).to(device)).half().cpu()
            for (name, i), feature in zip(keys, maps):
                if name not in cache:
                    cache[name] = torch.empty((len(rows), *feature.shape), dtype=torch.float16)
                cache[name][i].copy_(feature)
            pending.clear()
            keys.clear()
    for i, row in enumerate(rows):
        with Image.open(io.BytesIO(archives[row['domain']].read(row['path']))) as src:
            img = ImageOps.exif_transpose(src).convert('RGB').resize((224,224),Image.Resampling.BILINEAR)
        rng = np.random.default_rng(seed + i)
        jitter = ImageOps.mirror(img) if rng.random() < .5 else img
        light = ImageEnhance.Brightness(jitter).enhance(rng.uniform(.44,1.18))
        sharpness = jitter.filter(ImageFilter.GaussianBlur(rng.uniform(.45,2.2)))
        images = dict(clean=img, lighting=add_noise(light,rng,rng.uniform(5,20)),
                      defocus=ImageEnhance.Contrast(sharpness).enhance(rng.uniform(.83,1.17)))
        if row['split'] in ('test','validation'):
            images['dark_noise'] = add_noise(ImageEnhance.Brightness(img).enhance(.6),
                                             np.random.default_rng(981207+i),13)
            images['blur'] = img.filter(ImageFilter.GaussianBlur(1.65))
        for view, image in images.items():
            pending.append(INFERENCE(image))
            keys.append((view,i))
            if len(keys)==48:
                flush()
        if (i+1)%1000==0:
            print(f'Encoded {i+1}/{len(rows)} images',flush=True)
    flush()
    return cache


@torch.no_grad()
def assessment(model, cache, indices, domains, y, labels, device):
    model.eval()
    scores, logits = {}, []
    for view in VIEWS:
        values = torch.cat([forward_tail(model,cache[view][chunk].to(device,dtype=torch.float32)).cpu()
                            for chunk in indices.split(64)]).numpy()
        logits.append(values)
        pred = labels[values.argmax(1)]
        for domain in ('RealWaste','TrashNet'):
            mask = domains[indices.numpy()]==domain
            scores.setdefault(domain,{})[view] = evaluate(y[indices.numpy()][mask],pred[mask])
    mean = float(np.mean([item['macro_f1'] for views in scores.values() for item in views.values()]))
    return scores, mean, np.concatenate(logits)


def optimizer_for(model, rate):
    model.requires_grad_(False)
    model.features[-2:].requires_grad_(True)
    model.classifier.requires_grad_(True)
    return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=rate, weight_decay=.01)


def train_epoch(model, optimizer, cache, targets, indices, device, seed):
    model.eval()
    model.classifier.train()
    model.features[-2:].train()
    n = len(indices)
    counts = targets[indices].bincount(minlength=len(set(targets.tolist())))
    criterion = nn.CrossEntropyLoss(weight=(counts.float().mean()/counts).sqrt().to(device),label_smoothing=.03)
    order = torch.randperm(n*len(TRAIN_VIEWS),generator=torch.Generator().manual_seed(seed))
    loss_sum = torch.zeros((),device=device)
    for batch in order.split(64):
        image_ids = indices[batch%n]
        modes = batch//n
        x = torch.empty((len(batch),*cache['clean'].shape[1:]),dtype=torch.float16)
        for k,view in enumerate(TRAIN_VIEWS):
            mask = modes==k
            x[mask] = cache[view][image_ids[mask]]
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(forward_tail(model,x.to(device,dtype=torch.float32)),targets[image_ids].to(device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        optimizer.step()
        loss_sum += loss.detach()*len(batch)
    return float(loss_sum/len(order))


def save_model(path, model, labels, temp, threshold, n):
    torch.save(dict(architecture='efficientnet_b0',labels=labels.tolist(),temperature=temp,threshold=threshold,
                    method='Logistic Regression + EfficientNet-B0',training_images=n,
                    state={k:v.detach().cpu() for k,v in model.state_dict().items()}),path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--epochs',type=int,default=8)
    parser.add_argument('--seed',type=int,default=137)
    parser.add_argument('--realwaste',type=Path,default=paths.REALWASTE_ZIP)
    parser.add_argument('--trashnet',type=Path,default=paths.TRASHNET_ZIP)
    args=parser.parse_args()
    if args.epochs<1: parser.error('--epochs must be positive')
    results=args.root/'reports'/'results'
    full=results/'full_data'
    parent=active_full_run(full)
    run=full/'runs'/(datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6])
    run.mkdir(parents=True)
    report_path=run/'metrics.json'
    with (args.root/'data'/'manifest.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    groups={}
    for row in rows:
        if groups.setdefault(row['group'],row['split'])!=row['split']:
            raise ValueError('Group occurs across splits')
    with (parent/'metrics.json').open(encoding='utf-8') as f:
        previous=json.load(f)
    y=np.array([r['label'] for r in rows])
    domains=np.array([r['domain'] for r in rows])
    splits=np.array([r['split'] for r in rows])
    train,val,test=(torch.from_numpy(np.flatnonzero(splits==s)) for s in ('train','validation','test'))
    if int(torch.load(parent/'evaluation_model.pt',weights_only=True,map_location='cpu')['training_images'])!=len(train):
        raise ValueError('Evaluation checkpoint must be trained on the training split only')
    model,names,_,_=load_checkpoint(parent/'evaluation_model.pt')
    deployed,deploy_labels,_,_=load_checkpoint(parent/'deployed.pt')
    labels=np.array(names)
    if names!=deploy_labels or set(names)!=set(y):
        raise ValueError('Checkpoint labels disagree with manifest')
    for name, tensor in model.features[:-2].state_dict().items():
        if not torch.equal(tensor,deployed.features[:-2].state_dict()[name]):
            raise ValueError('Frozen feature extractors must match to share cached inputs')
    targets=torch.tensor([names.index(label) for label in y])
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    print(f'Parent: {parent} | run: {run} | {device} | train={len(train)} val={len(val)} test={len(test)}',flush=True)
    with ExitStack() as stack:
        archives={k:stack.enter_context(zipfile.ZipFile(p)) for k,p in [('RealWaste',args.realwaste),('TrashNet',args.trashnet)]}
        cache=cache_inputs(rows,archives,model,device,args.seed)
    base_scores,best_score,_=assessment(model,cache,val,domains,y,labels,device)
    rate=.00008
    report=dict(parent=str(parent.relative_to(full)),domain_counts=previous['domain_counts'],seed=args.seed,
                learning_rate=rate,epochs=[],baseline_validation=base_scores,baseline_mean=best_score,
                rule='Mean validation macro-F1 across both domains and three views',best_epoch=0)
    best_epoch=0
    optimizer=optimizer_for(model,rate)
    print(f'Starting validation macro-F1={best_score:.4f}',flush=True)
    for epoch in range(1,args.epochs+1):
        loss=train_epoch(model,optimizer,cache,targets,train,device,args.seed+epoch)
        scores,score,logits=assessment(model,cache,val,domains,y,labels,device)
        report['epochs'].append(dict(epoch=epoch,loss=loss,validation_mean=score,by_domain=scores))
        print(f'Epoch {epoch}/{args.epochs}: loss {loss:.4f}, validation macro-F1 {score:.4f}',flush=True)
        if score>best_score:
            best_score,best_epoch=score,epoch
            temp,threshold=calibrate_logits(logits,np.tile(y[val.numpy()],len(VIEWS)),labels)
            save_model(run/'evaluation_model.pt',model,labels,temp,threshold,len(train))
            report.update(best_epoch=best_epoch,best_validation_mean=best_score,temperature=temp,threshold=threshold)
        report_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
        if epoch-best_epoch>=3:
            break
    if best_epoch==0:
        print('Parent retained by validation.',flush=True)
        return
    best,_,temp,threshold=load_checkpoint(run/'evaluation_model.pt')
    report['benchmark'],_,_=assessment(best.to(device),cache,test,domains,y,labels,device)
    del best, model, optimizer
    torch.manual_seed(args.seed)
    deployed.to(device)
    optimizer=optimizer_for(deployed,rate)
    all_ids=torch.arange(len(rows))
    report['full_fit_loss']=[]
    for epoch in range(1,best_epoch+1):
        loss=train_epoch(deployed,optimizer,cache,targets,all_ids,device,args.seed+epoch)
        report['full_fit_loss'].append(loss)
        print(f'All-data epoch {epoch}/{best_epoch} | {len(rows)} images | loss {loss:.4f}',flush=True)
    save_model(run/'deployed.pt',deployed,labels,temp,threshold,len(rows))
    report.update(final_fit_originals=len(rows),views_per_epoch=3,
                  note='Benchmark uses the separate split-trained checkpoint. Final fit includes all images.')
    report_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    if active_full_run(full)!=parent:
        raise RuntimeError('Another run changed the active model. Completed candidate saved separately.')
    activate_full_run(full,run)
    print(f'Active model: {run}',flush=True)


if __name__=='__main__':
    main()
