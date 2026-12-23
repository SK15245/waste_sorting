"""Compare a noise-augmented logistic head, then fit it on both complete archives."""
import paths
import argparse
import csv
import hashlib
import io
import json
import tempfile
import zipfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from baseline import features
from course_model import load_classifiers
from waste_cnn import INFERENCE, activate_full_run, load_checkpoint


ROOT = paths.ROOT
VIEWS = ('clean', 'dark_noise', 'blur')


def add_noise(image, rng, sigma):
    values = np.asarray(image, dtype=np.float32)
    values += rng.normal(0, sigma, values.shape).astype(np.float32)
    return Image.fromarray(np.clip(values, 0, 255).astype(np.uint8))


def augmented(image, rng):
    if rng.random() < .5:
        image = ImageOps.mirror(image)
    start = rng.integers(0, 14, size=2)
    end = rng.integers(210, 225, size=2)
    image = image.crop((*start, *end)).resize((224, 224), Image.Resampling.BILINEAR)
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(.53, 1.32))
    image = image.filter(ImageFilter.GaussianBlur(rng.uniform(.0, 1.45)))
    return add_noise(image, rng, rng.uniform(0, 15))


@torch.inference_mode()
def encode(rows, archives, net, device):
    n = len(rows)
    dimension = net.classifier[-1].in_features
    vectors = {name: np.zeros((n, dimension), dtype=np.float32)
               for name in (*VIEWS, 'aug_a', 'aug_b')}
    hand = {view: [] for view in VIEWS}
    pending, keys = [], []
    def flush():
        if pending:
            values = net.avgpool(net.features(torch.stack(pending).to(device))).flatten(1).cpu().numpy()
            for (view, i), vector in zip(keys, values):
                vectors[view][i] = vector
            pending.clear()
            keys.clear()
    for i, row in enumerate(rows):
        with Image.open(io.BytesIO(archives[row['domain']].read(row['path']))) as source:
            original = ImageOps.exif_transpose(source).convert('RGB')
        small = original.resize((224, 224), Image.Resampling.BILINEAR)
        rng = np.random.default_rng(100003+i)
        images = {'clean': small, 'aug_a': augmented(small, rng), 'aug_b': augmented(small, rng)}
        if row['split'] in ('validation','test'):
            images['dark_noise'] = add_noise(ImageEnhance.Brightness(small).enhance(.60),
                                             np.random.default_rng(981207+i), 13)
            images['blur'] = small.filter(ImageFilter.GaussianBlur(1.65))
            if row['domain']=='RealWaste' and row['split']=='test':
                for view in VIEWS:
                    hand[view].append(features(original if view=='clean' else images[view]))
        for view, image in images.items():
            pending.append(INFERENCE(image))
            keys.append((view,i))
            if len(pending) == 48:
                flush()
        if (i+1)%500==0:
            print(f"Encoded {i+1}/{n} images", flush=True)
    flush()
    return vectors, hand


def fit_head(vectors, labels, mask, strength):
    data = np.concatenate([vectors[k][mask] for k in ('clean','aug_a','aug_b')])
    y = np.tile(labels[mask], 3)
    scaler = StandardScaler()
    data = scaler.fit_transform(data)
    model = LogisticRegression(C=strength, max_iter=800, class_weight='balanced').fit(data, y)
    # Fold feature standardization into the linear classifier for exact inference in the app.
    weight = model.coef_ / scaler.scale_
    bias = model.intercept_ - weight @ scaler.mean_
    return model.classes_, weight.astype(np.float32), bias.astype(np.float32)


def evaluate(y, pred):
    return dict(n=len(y), accuracy=float(accuracy_score(y,pred)),
                macro_f1=float(f1_score(y,pred,labels=np.unique(y),average='macro',zero_division=0)))


def probabilities(logits, temp):
    normalized = logits / temp
    normalized -= normalized.max(axis=1, keepdims=True)
    exp = np.exp(normalized)
    return exp / exp.sum(axis=1, keepdims=True)


def domain_scores(vectors, y, domains, mask, head):
    classes, weight, bias = head
    scores = {}
    for domain in ('RealWaste','TrashNet'):
        indices = mask & (domains==domain)
        scores[domain] = {view: evaluate(y[indices], classes[(vectors[view][indices] @ weight.T + bias).argmax(axis=1)])
                          for view in VIEWS}
    return scores


def decision_policy(vectors, y, mask, head):
    classes, weight, bias = head
    logits = np.concatenate([vectors[v][mask] @ weight.T + bias for v in VIEWS])
    target = np.tile(y[mask],len(VIEWS))
    return calibrate_logits(logits, target, classes)


def calibrate_logits(logits, target, classes):
    truth = np.searchsorted(classes,target)
    temp = min(np.linspace(.6,2.5,39), key=lambda t: -np.log(
        probabilities(logits,t)[np.arange(len(truth)),truth].clip(1e-12)).mean())
    prob = probabilities(logits,temp)
    pred = classes[prob.argmax(1)]
    for t in range(50,101):
        accepted = (prob.max(1)>=t/100) & (pred!='trash')
        if accepted.sum()>=50 and (pred[accepted]==target[accepted]).mean()>=.93:
            return float(temp), t/100
    return float(temp), 1.01


def checkpoint(net, head, temp, threshold, seen):
    classes, weight, bias = head
    state = {k:v.detach().cpu() for k,v in net.state_dict().items()}
    state['classifier.1.weight'] = torch.from_numpy(weight)
    state['classifier.1.bias'] = torch.from_numpy(bias)
    return dict(architecture='efficientnet_b0',labels=classes.tolist(),state=state,
                temperature=temp,threshold=threshold,training_images=int(seen),
                method='Logistic Regression + EfficientNet-B0')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--realwaste', type=Path, default=paths.REALWASTE_ZIP)
    parser.add_argument('--trashnet', type=Path, default=paths.TRASHNET_ZIP)
    args = parser.parse_args()
    results = args.root/'reports'/'results'
    base = args.root/'models'/'realwaste_cnn.pt'
    net, base_labels, _, _ = load_checkpoint(base)
    if net.classifier[-1].in_features != 1280 or len(net.features)!=9:
        raise ValueError('Expected the EfficientNet-B0 RealWaste feature extractor.')
    torch.set_num_threads(3)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.eval().to(device)
    with (args.root/'data'/'manifest.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    group_splits = {}
    for row in rows:
        if group_splits.setdefault(row['group'],row['split']) != row['split']:
            raise ValueError('A near-duplicate group occurs across splits')
    y = np.array([r['label'] for r in rows])
    domains = np.array([r['domain'] for r in rows])
    splits = np.array([r['split'] for r in rows])
    with ExitStack() as stack:
        archives = {name:stack.enter_context(zipfile.ZipFile(path)) for name,path in
                    [('RealWaste',args.realwaste),('TrashNet',args.trashnet)]}
        for domain, archive in archives.items():
            actual = {p for p in archive.namelist() if p.lower().endswith(('.png','.jpeg','.jpg'))
                      and '__MACOSX' not in p and not Path(p).name.startswith('._')}
            expected = [r['path'] for r in rows if r['domain']==domain]
            if set(expected)!=actual or len(expected)!=len(actual):
                raise ValueError(f'{domain}: archive and manifest do not match')
        print(f"Encoding on {device}: {dict(Counter(domains.tolist()))}", flush=True)
        vectors, hand = encode(rows, archives, net, device)
    best_score, trials = -1, []
    for strength in (.003,.02,.1):
        head = fit_head(vectors, y, splits=='train', strength)
        scores = domain_scores(vectors,y,domains,splits=='validation',head)
        selection = np.mean([row['macro_f1'] for domain in scores.values() for row in domain.values()])
        trials.append(dict(C=strength, mean_validation_macro_f1=float(selection), by_domain=scores))
        print(f'C={strength:g} | mean validation macro-F1={selection:.4f}',flush=True)
        if selection>best_score:
            best_score, chosen, best_head = selection, strength, head
    temp, threshold = decision_policy(vectors,y,splits=='validation',best_head)
    heldout = domain_scores(vectors,y,domains,splits=='test',best_head)
    rf = load_classifiers(args.root/'models'/'course_classifiers.joblib')['Random Forest']['model']
    rw = (splits=='test') & (domains=='RealWaste')
    forest = {v:evaluate(y[rw],rf.predict(hand[v])) for v in VIEWS}
    layer = net.classifier[-1]
    base_head = (np.array(base_labels), layer.weight.detach().cpu().numpy(), layer.bias.detach().cpu().numpy())
    cnn = {v:evaluate(y[rw],base_head[0][(vectors[v][rw] @ base_head[1].T + base_head[2]).argmax(1)]) for v in VIEWS}
    print('RealWaste held-out scores:', {v:round(d['macro_f1'],4) for v,d in heldout['RealWaste'].items()}, flush=True)
    mask = np.ones(len(rows),dtype=bool)
    final_head = fit_head(vectors,y,mask,chosen)
    report = dict(domain_counts=dict(Counter(domains.tolist())), split_counts=dict(Counter(splits.tolist())),
                  source_encoder_sha256=hashlib.sha256(base.read_bytes()).hexdigest(), classes=final_head[0].tolist(),
                  trials=trials, selected_C=chosen, temperature=temp, threshold=threshold,
                  benchmark=heldout, baseline_random_forest_realwaste=forest, baseline_cnn_realwaste=cnn,
                  final_fit_originals=len(rows), final_fit_views=len(rows)*3,
                  note='Benchmark precedes the all-images refit. No independent field test of the final checkpoint.')
    out = results/'full_data'
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        staging=Path(tmp)
        torch.save(checkpoint(net,best_head,temp,threshold,(splits=='train').sum()),staging/'evaluation_model.pt')
        torch.save(checkpoint(net,final_head,temp,threshold,len(rows)),staging/'deployed.pt')
        (staging/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        for name in ('evaluation_model.pt','metrics.json','deployed.pt'):
            (staging/name).replace(out/name)
    activate_full_run(out, out)
    print(f"Saved full fit on all {len(y)} images in {out}",flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=3):
        main()
