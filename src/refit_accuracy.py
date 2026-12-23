"""Refit the validation-selected configuration on train + validation before a final test."""
import paths
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from accuracy_model import active_accuracy_checkpoint
from prepare_accuracy import ROOT, prepare
from refine_accuracy import TunedBlock, collect_tokens, fit_block, predictions
from train_accuracy import GOAL, PAIRS, blend, head_for, logits_for, make_fit, scores
from waste_dino import encoder
from waste_siglip import prepare_sig


def main():
    active = active_accuracy_checkpoint(ROOT/'reports'/'results')
    if active is None:
        raise RuntimeError('Train and select a model with train_accuracy.py first')
    run = active.parent
    output = run / 'refit_before_test'
    if (output / 'metrics.json').is_file():
        print(f'Completed evaluation already exists in {output}')
        return
    selected = json.loads((run / 'metrics.json').read_text(encoding='utf-8'))['selected']
    checkpoint = torch.load(run / 'evaluation_model.pt', map_location='cpu', weights_only=True)
    cache, parent = prepare(ROOT)
    if (parent / 'evaluation_model.pt') != paths.checkpoint_file(ROOT, checkpoint['cnn_path']):
        raise ValueError('Feature cache uses a different baseline checkpoint')
    with np.load(cache, allow_pickle=False) as source:
        data = {k: source[k] for k in source.files}
    if checkpoint.get('include_siglip'):
        originals = {crop: base for base, crop in PAIRS.items()}
        with np.load(prepare_sig(ROOT, cache), allow_pickle=False) as sig:
            for view in ('clean', 'crop', 'aug', 'dark_noise', 'dark_crop', 'blur', 'blur_crop'):
                data[view] = np.concatenate((data[view], sig[originals.get(view, view)]), axis=1)

    labels, parts = data['labels'], data['splits']
    fit = np.isin(parts, ['train', 'validation'])
    test = parts == 'test'
    if not np.all(fit ^ test):
        raise ValueError('Unrecognized split')
    torch.set_num_threads(3)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    x, targets, info = make_fit(data, fit, labels)
    head, _ = head_for(selected['kind'], selected['param'], x, targets, info, dev)
    del x, targets
    checkpoint.update(head=head, training_images=int(fit.sum()))
    cnn = {v: data['cnn_' + v][test] for v in PAIRS}
    logits = blend(logits_for(head, data, test, dev), cnn, checkpoint['dino_weight'], checkpoint['crop_weight'])
    if 'tuned_state' in checkpoint:
        backbone = encoder(ROOT, dev)
        with tempfile.TemporaryDirectory(dir=ROOT / '.cache', ignore_cleanup_errors=True) as tmp:
            tokens, held = collect_tokens(ROOT, backbone, dev, Path(tmp))
            state = fit_block(backbone, tokens, held, data['y'], fit, labels, dev, selected['tuned_epochs'])
            block = TunedBlock(backbone, len(labels)).to(dev)
            block.load_state_dict(state)
            tuned = predictions(block, tokens, held, test, dev)
            del tokens
        mix = selected['tuned_mix']
        logits = {v: mix * tuned[v] + (1 - mix) * values for v, values in logits.items()}
        checkpoint['tuned_state'] = state
    domains, y = data['domains'][test], data['y'][test]
    benchmark = scores(logits, y, domains, labels)
    predicted = {v: labels[values.argmax(1)] for v, values in logits.items()}
    rw = domains == 'RealWaste'
    correct = int((y[rw] == predicted['clean'][rw]).sum())
    metrics = dict(selected=selected, fit_splits=['train', 'validation'], training_images=int(fit.sum()),
                   evaluation_split='test', benchmark=benchmark, clean_test_correct=correct,
                   clean_test_total=int(rw.sum()), goal_reached_on_test=bool(correct / rw.sum() >= GOAL))
    with (ROOT/'data'/'manifest.csv').open(encoding='utf-8-sig') as stream:
        test_paths = [r['path'] for r in csv.DictReader(stream) if r['split'] == 'test']
    output.mkdir(exist_ok=True)
    with (output / 'test_predictions.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['dataset', 'path', 'true', *PAIRS])
        writer.writerows(zip(domains, test_paths, y, *(predicted[v] for v in PAIRS), strict=True))
    torch.save(checkpoint, output / 'evaluation_model.pt')
    metrics_path = output / 'metrics.json'
    tmp_metrics = metrics_path.with_suffix('.tmp')
    tmp_metrics.write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    tmp_metrics.replace(metrics_path)
    print(f'{correct}/{rw.sum()} correct on RealWaste. Saved in {output}.', flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=3):
        main()
