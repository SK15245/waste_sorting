"""Train an extra material classifier on annotated TACO objects. Keep field photos held out."""
import paths
import csv
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from accuracy_model import ImageClassifier, MaterialAdapter, active_accuracy_checkpoint
from prepare_accuracy import prepare
from train_material import extract, fit
from waste_siglip import prepare_sig


def main():
    root = paths.ROOT
    folder = root / 'data' / 'container_examples'
    parent = active_accuracy_checkpoint(root/'reports'/'results').parent
    torch.set_num_threads(3)
    checkpoint = parent/'deployed.pt'
    app = ImageClassifier(root, checkpoint)
    device = app.device
    labels = app.labels
    if app.material_adapter is None:
        raise ValueError('Train the printed material model before adapting containers')
    material = app.material_adapter
    del app
    with (folder/'manifest.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if len({r['group'] for r in rows}) != len(rows):
        raise ValueError('Multiple crops from a single photo')
    features, logits, ids = extract(root,checkpoint,folder,rows)
    features, logits = features.to(device), logits.to(device)
    target = torch.tensor([labels.index(rows[i]['label']) for i in ids],device=device)
    splits = np.array([rows[i]['split'] for i in ids])
    with torch.no_grad():
        logits = logits + material(features)
    base, _ = prepare(root)
    with np.load(base) as d, np.load(prepare_sig(root,base)) as sig:
        parts, domains = d['splits'], d['domains']
        train, val, test = [parts==k for k in ('train','validation','test')]
        truth = torch.tensor(np.searchsorted(labels,d['y']),device=device)
        full = torch.tensor(np.concatenate((d['clean'],sig['clean']),axis=1),device=device,dtype=torch.float32)
        from accuracy_model import FeatureHead
        def benchmark(path, mask, view='clean', crop='crop'):
            cfg = torch.load(path,map_location='cpu',weights_only=True)
            head = FeatureHead(cfg['head']).to(device).eval()
            def tensor(key):
                return torch.tensor(np.concatenate((d[key][mask], sig[view][mask]),axis=1),device=device,dtype=torch.float32)
            x = tensor(view)
            with torch.no_grad():
                vision = (1-cfg['crop_weight'])*head(x) + cfg['crop_weight']*head(tensor(crop))
                cnn = torch.tensor(d['cnn_'+view][mask],device=device)
                return x, cfg['dino_weight']*vision+(1-cfg['dino_weight'])*cnn+material(x)
        vx,vbase = benchmark(parent/'evaluation_model.pt',val)
        rw = domains[val]=='RealWaste'
        def accuracy(scores, actual):
            return int((scores.argmax(1)==actual).sum())
        trials=[]
        original = accuracy(vbase[rw],truth[val][rw])
        valid = splits=='validation'
        baseline = accuracy(logits[valid],target[valid])
        print('Initial validation:',baseline,int(valid.sum()),'RealWaste:',original,flush=True)
        for kernel in (False, True):
            _, model, epoch = fit(features,logits,target,splits=='train',valid,
                                  (full[train],vx),vbase,truth[val],rw,device,kernel)
            with torch.no_grad():
                for weight in (.4,.7,1.0):
                    v = logits[valid]+weight*model(features[valid])
                    current = accuracy(vbase[rw]+weight*model(vx[rw]),truth[val][rw])
                    score = accuracy(v,target[valid])
                    key = (current>=original,score,current,-float(torch.nn.functional.cross_entropy(v,target[valid])))
                    trials.append((key,model,epoch,weight))
        key,best,epoch,weight = max(trials,key=lambda t:t[0])
        print('Selected on validation:',key,'weight',weight,'epoch',epoch,flush=True)
        out = parent/'containers'
        out.mkdir(exist_ok=True)
        with torch.no_grad():
            best.linear.weight.mul_(weight)
            adapted = logits + best(features)
            report = dict(train=int(sum(r['split']=='train' for r in rows)),validation=int(valid.sum()),
                          validation_before=baseline,validation_after=key[1],rw_validation_before=original,
                          rw_validation_after=key[2],kernel=best.use_kernel,epoch=epoch,weight=weight,
                          promoted=bool(key[0] and key[1]>baseline),benchmark={})
            results = []
            for j in np.flatnonzero(splits=='test'):
                results.append(dict(rows[ids[j]],before=labels[int(logits[j].argmax())],after=labels[int(adapted[j].argmax())]))
            for view,crop in [('clean','crop'),('dark_noise','dark_crop'),('blur','blur_crop')]:
                x,base_test = benchmark(parent/'refit_before_test/evaluation_model.pt',test,view,crop)
                updated = base_test + best(x)
                for domain in ('RealWaste','TrashNet'):
                    m = domains[test]==domain
                    y = truth[test][m]
                    report['benchmark'].setdefault(domain,{})[view] = dict(total=len(y),before=accuracy(base_test[m],y),after=accuracy(updated[m],y))
            report['external'] = dict(total=len(results),before=sum(r['label']==r['before'] for r in results),
                                      after=sum(r['label']==r['after'] for r in results))
        with (out/'predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        (out/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report),flush=True)
        with tempfile.NamedTemporaryFile(dir=out,delete=False) as f:
            torch.save(dict(labels=labels,parent_run=parent.name,state=best.cpu().state_dict()),f)
        Path(f.name).replace(out/('adapter.pt' if report['promoted'] else 'candidate.pt'))


if __name__=='__main__':
    main()
