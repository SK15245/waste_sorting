"""Adapt the active ensemble to labeled material photos while rehearsing its original split."""
import paths
import argparse
import csv
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from torch.nn import functional as F

from accuracy_model import FeatureHead, ImageClassifier, MaterialAdapter, active_accuracy_checkpoint
from prepare_accuracy import prepare
from waste_siglip import prepare_sig


def views(image):
    w, h = image.size
    yield image
    yield ImageOps.mirror(image)
    yield ImageEnhance.Brightness(image).enhance(.65)
    yield image.filter(ImageFilter.GaussianBlur(1.1))
    for frac in [.82, .58, .39]:
        dx, dy = int(w*(1-frac)/2), int(h*(1-frac)/2)
        yield image.crop((dx,dy,w-dx,h-dy))


def extract(root, checkpoint, directory, rows):
    model = ImageClassifier(root, checkpoint)
    model.material_adapter = None
    model.container_adapter = None
    features, probabilities, ids = [], [], []
    hook = model.head.register_forward_pre_hook(
        lambda module, args: features.append(args[0][:1].detach().cpu()))
    try:
        for i, row in enumerate(rows):
            with Image.open(directory/row['file']) as source:
                img = ImageOps.exif_transpose(source).convert('RGB')
            variants = views(img) if row['split'] in ('train','regression') else [img]
            for variant in variants:
                probabilities.append(model.predict(variant)[0])
                ids.append(i)
            if (i+1) % 50 == 0:
                print(f'Extracted features from {i+1}/{len(rows)} originals.',flush=True)
    finally:
        hook.remove()
    logits = torch.from_numpy(np.log(np.maximum(probabilities,1e-30))) * model.temperature
    return torch.cat(features), logits, np.array(ids)


def fit(features, scores, target, fit_mask, val_mask, originals, val_base, val_y, rw, device, kernel):
    x, logits, y = features[fit_mask], scores[fit_mask], target[fit_mask]
    train_x, val_x = originals
    gen = torch.Generator().manual_seed(2519)
    anchor_indices = torch.randperm(len(train_x),generator=gen)[:1024]
    model = MaterialAdapter(MaterialAdapter.normalize(x[::2]), MaterialAdapter.normalize(train_x[anchor_indices]),
                            logits.shape[1],kernel).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.035, weight_decay=.02)
    with torch.no_grad():
        local_x = model.gated_features(x)
        rehearsal_x = torch.cat([model.gated_features(b) for b in train_x.split(256)])
        local_val = model.gated_features(features[val_mask])
        original_val = model.gated_features(val_x)
    weights = (len(y)/y.bincount(minlength=logits.shape[1]).clamp(min=1)).sqrt()
    val_baseline = (val_base.argmax(1)[rw] == val_y[rw]).float().mean().item()
    best_key, best_state = None, None
    for epoch in range(1, 251):
        ix = torch.randint(len(train_x),(384,),generator=gen)
        update = model.linear(local_x)
        replay = model.linear(rehearsal_x[ix])
        losses = F.cross_entropy(logits + update,y,label_smoothing=.04,reduction='none')
        loss = (losses * weights[y]).sum()/weights[y].sum() + .5 * replay.square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if epoch % 5:
            continue
        with torch.no_grad():
            v = (scores[val_mask]+model.linear(local_val))
            correct = v.argmax(1)==target[val_mask]
            validation = np.mean([correct[target[val_mask]==label].float().mean().item()
                                  for label in target[val_mask].unique()])
            rw_accuracy = ((val_base+model.linear(original_val)).argmax(1)[rw]==val_y[rw]).float().mean().item()
            train_accuracy = ((logits+model.linear(local_x)).argmax(1)==y).float().mean().item()
            key = (rw_accuracy >= val_baseline-.002, validation, train_accuracy,
                   -float(F.cross_entropy(v,target[val_mask],label_smoothing=.04)))
            if best_key is None or key>best_key:
                best_key = key
                best_state = {k:p.detach().cpu().clone() for k,p in model.state_dict().items()}
                best_epoch = epoch
    return best_key, MaterialAdapter.restore(best_state).to(device).eval(), best_epoch


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('examples',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--root',type=Path,default=paths.ROOT)
    args = ap.parse_args()
    torch.set_num_threads(3)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    deployed = active_accuracy_checkpoint(args.root/'reports'/'results')
    parent = deployed.parent
    val_ckpt = parent/'evaluation_model.pt'
    refit_ckpt = parent/'refit_before_test'/'evaluation_model.pt'
    config = torch.load(val_ckpt,map_location='cpu',weights_only=True)
    if not config.get('include_siglip') or config.get('tuned_state') is not None:
        raise ValueError('Material training requires the joint DINOv2 and SigLIP2 ensemble')
    labels = config['labels']
    cache, _ = prepare(args.root)
    with np.load(cache) as d, np.load(prepare_sig(args.root,cache)) as s:
        parts, domains = d['splits'], d['domains']
        truth = torch.tensor(np.searchsorted(labels,d['y']),device=device)
        def tensor(data):
            return torch.as_tensor(data,dtype=torch.float32,device=device)
        def make(view, sig_view):
            return tensor(np.concatenate((d[view],s[sig_view]),axis=1))
        full = make('clean','clean')
        cropped = make('crop','clean')
        cnn = tensor(d['cnn_clean'])
        def base_logits(cfg, mask, full, cropped, cnn):
            head = FeatureHead(cfg['head']).to(device).eval()
            with torch.no_grad():
                pred = (1-cfg['crop_weight'])*head(full[mask])+cfg['crop_weight']*head(cropped[mask])
                return cfg['dino_weight']*pred + (1-cfg['dino_weight'])*cnn[mask]
        train, val, test = [parts==p for p in ('train','validation','test')]
        with (args.examples/'manifest.csv').open(encoding='utf-8-sig') as stream:
            rows = list(csv.DictReader(stream))
        features,scores,ids = extract(args.root,val_ckpt,args.examples,rows)
        features,scores = features.to(device),scores.to(device)
        target = torch.tensor([labels.index(rows[i]['label']) for i in ids],device=device)
        which = np.array([rows[i]['split'] for i in ids])
        first = np.r_[True, ids[1:] != ids[:-1]]
        camera = (which=='regression') & first
        val_base = base_logits(config,val,full,cropped,cnn)
        settings = ((full[train],full[val]), val_base, truth[val],domains[val]=='RealWaste',device)
        report = {'parent_run':parent.name,'camera_used_for_training':False}
        def select(mask):
            trials = [fit(features,scores,target,mask,which=='validation',*settings,kernel)
                      for kernel in (False,True)]
            key,selected,epoch = max(trials,key=lambda r:r[0])
            print('Validation macro recall',round(key[1],4),'epoch',epoch,'kernel',selected.use_kernel,flush=True)
            return selected,epoch
        model,epoch = select(which=='train')
        def predict_camera():
            return labels[int((scores[camera]+model(features[camera])).argmax(1).item())]
        report['camera_label_before_adaptation'] = labels[int(scores[camera].argmax(1).item())]
        report['camera_after_catalog_only'] = predict_camera()
        if report['camera_after_catalog_only'] != 'textile trash':
            report['camera_used_for_training'] = True
            model,epoch = select(np.isin(which,['train','regression']))
        report.update(epoch=epoch,kernel=model.use_kernel,camera_after=predict_camera())
        rows_out = []
        with torch.no_grad():
            for j in np.flatnonzero(first):
                r = rows[ids[j]]
                after = scores[j] + model(features[j:j+1])[0]
                rows_out.append(dict(r,before=labels[int(scores[j].argmax())],after=labels[int(after.argmax())]))
            report['external_test'] = {}
            for label in ['textile trash','glass','paper']:
                subset = [r for r in rows_out if r['split']=='test' and r['label']==label]
                report['external_test'][label] = dict(total=len(subset),
                    before=sum(r['before']==label for r in subset),after=sum(r['after']==label for r in subset))
            refit = torch.load(refit_ckpt,map_location='cpu',weights_only=True)
            report['benchmark'] = {}
            for view, crop in [('clean','crop'),('dark_noise','dark_crop'),('blur','blur_crop')]:
                a,b,cc = (full,cropped,cnn) if view=='clean' else (make(view,view),make(crop,view),tensor(d['cnn_'+view]))
                original = base_logits(refit,test,a,b,cc)
                updated = original+model(a[test])
                for domain in ('RealWaste','TrashNet'):
                    mask = domains[test]==domain
                    y = truth[test][mask]
                    report['benchmark'].setdefault(domain,{})[view] = dict(total=len(y),
                        before=int((original[mask].argmax(1)==y).sum()),after=int((updated[mask].argmax(1)==y).sum()))
    args.output.mkdir(exist_ok=True,parents=True)
    with (args.output/'product_predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=rows_out[0].keys())
        writer.writeheader()
        writer.writerows(rows_out)
    state = {k:v.cpu() for k,v in model.state_dict().items()}
    (args.output/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    with tempfile.NamedTemporaryFile(dir=args.output,suffix='.tmp',delete=False) as buf:
        torch.save(dict(parent_run=parent.name,labels=labels,state=state),buf)
    Path(buf.name).replace(args.output/'adapter.pt')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
