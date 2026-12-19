import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from data import load, read_rows, save
from evaluate import FIXED, evaluate, select_fixed
from policies import learned, wait_all
from train import classification, fit_neural, scorer, targets
from translator import Translator

WEIGHTS = (1., 1.5, 2., 3., 5.)
THRESHOLDS = (.1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .98, .99)


def matched_threshold(weight, cutoff):
    return cutoff / (weight - (weight - 1) * cutoff)


def choose(points, floor):
    eligible = [p for p in points if p['bleu'] >= floor and p['complete'] == 1
                and p['latency_n'] == p['n']]
    return min(eligible, key=lambda p: (p['al'], -p['bleu'])) if eligible else None


def tables(points, directory, split):
    with (directory / f'{split}.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained', sharey=True)

    for family, ax in zip(('context', 'hybrid'), axes):
        for weight in WEIGHTS:
            rows = sorted([p for p in points if p['family'] == family and p['weight'] == weight],
                          key=lambda p: p['threshold'])
            if rows:
                ax.plot([p['al'] for p in rows], [p['bleu'] for p in rows],
                        marker='x', label=f'WRITE cost {weight:g}')
                anchor = next((p for p in rows if p['threshold'] == .5), None)
                if anchor:
                    ax.scatter(anchor['al'], anchor['bleu'], color=ax.lines[-1].get_color(),
                               s=65, marker='o')
                for point in rows:
                    if point['name'].endswith('-matched'):
                        ax.scatter(point['al'],point['bleu'],color=ax.lines[-1].get_color(),
                                   s=65,marker='D')
        for point in [p for p in points if p['family'] == 'fixed']:
            ax.scatter(point['al'], point['bleu'], color='black', marker='s', s=20)
            ax.annotate(point['name'], (point['al'], point['bleu']), fontsize=7)
        ax.set(xlabel='Average Lagging (source words)', ylabel='Corpus BLEU', title=family)
        ax.grid(alpha=.2)
        if ax.lines:
            ax.legend(fontsize=8)

    config=load(directory.parent/'config.json')
    batch=load(directory/'protocol.json')['batch']
    fig.suptitle(f"English → Spanish · {config['sizes']['train']:,} training sentences · "
                 f"{points[0]['n']:,} {split.replace('-', ' ')} sentences · training batch {batch}\n"
                 'Circles = cutoff 0.5 · diamonds = analytic controls')
    fig.savefig(directory / f'{split}.png', dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['validation', 'matched', 'test'])
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--families', nargs='+', choices=['context', 'hybrid'],
                   default=['context', 'hybrid'])
    p.add_argument('--weights', nargs='+', type=float, choices=WEIGHTS, default=WEIGHTS)
    p.add_argument('--worker', action='store_true', help='Write independent points, defer summary')
    p.add_argument('--inference-batch', type=int, default=8)
    a = p.parse_args()
    root = a.out
    dest = root / 'cost'
    dest.mkdir(exist_ok=True)
    train = read_rows(root / 'train_states.jsonl')
    valid = read_rows(root / 'validation_states.jsonl')
    if len(read_rows(root / 'train.jsonl')) < 1000:
        p.error('Penalty experiments require at least 1000 training sentences')
    hashes = {s: hashlib.sha256((root / f'{s}_states.jsonl').read_bytes()).hexdigest()
              for s in ('train', 'validation')}
    protocol = dict(hashes=hashes, dataset=load(root / 'config.json'), seed=42,
                    epochs=3, batch=a.batch, lr=2e-5,
                    length=128, weights=WEIGHTS, thresholds=THRESHOLDS)
  
    protocol = json.loads(json.dumps(protocol))
    if (dest / 'protocol.json').exists() and load(dest / 'protocol.json') != protocol:
        raise ValueError('Protocol changed. Choose another run directory.')
    if not (dest / 'protocol.json').exists():
        save(dest / 'protocol.json', protocol)
    split = 'test' if a.stage == 'test' else 'validation'
    rows = read_rows(root / f'{split}.jsonl')
    states = valid if split == 'validation' else read_rows(root / 'test_states.jsonl')
    points = []

    def measure(mt, name, policy, family, weight=0., threshold=.5, score=None):
        directory = dest / split
        directory.mkdir(exist_ok=True)
        cache = directory / f'{name}.json'
        if cache.exists():
            result = load(cache)
        else:
            metrics, _ = evaluate(mt, rows, name, policy, directory)
            cls = classification(targets(states), score(states) >= threshold) if score else {}
            result = dict(name=name, family=family, weight=weight, threshold=threshold,
                          **metrics, write_precision=cls.get('write_precision'),
                          write_recall=cls.get('write_recall'), macro_f1=cls.get('macro_f1'),
                          runtime_device=torch.cuda.get_device_name() if a.device.startswith('cuda') else 'CPU')
            save(cache, result)
        result.setdefault('runtime_device', 'RTX 3070 laptop (imported)')
        points.append(result)
        return result

    if a.stage == 'matched':
        path = dest / 'matched-controls.json'
        if not path.exists():
            import time
            controls = {}
            selections = load(dest / 'selection.json')['selections']
            for family in ('context', 'hybrid'):
                choice = selections[family + '-joint']
                if choice and choice['weight'] > 1:
                    cutoff = matched_threshold(choice['weight'], choice['threshold'])
                    canonical=next((t for t in THRESHOLDS if abs(t-cutoff)<1e-12),None)
                    if canonical is not None: cutoff=canonical
                    name=f'{family}-w1-t{cutoff:g}' + ('' if canonical is not None else '-matched')
                    controls[family] = dict(name=name,
                        family=family, weight=1., threshold=cutoff, weighted_choice=choice['name'])
            save(path,dict(timestamp=time.time(),rule='p = q / (w - (w-1)*q)',
                 source='Frozen validation choices only; no test outcomes used',controls=controls))
        mt = Translator(a.device)
        for family, point in load(path)['controls'].items():
            score = scorer(dest / f'{family}-w1',family,a.device,a.inference_batch)
            measure(mt,point['name'],learned(score,point['threshold'],family=='hybrid'),
                    family,1.,point['threshold'],score)
        if points:
            tables(points,dest,'matched-validation')
        return
    
    if split == 'validation':
        mt = Translator(a.device)
        mt.predict('Warm up.', ())
        measure(mt, 'wait-all', wait_all, 'fixed')
        fixed = {name: measure(mt, name, policy, 'fixed') for name, policy in FIXED.items()}
        baseline = fixed[select_fixed(fixed)]
        del mt
        torch.cuda.empty_cache()
        for family in a.families:
            for weight in a.weights:
                directory = dest / f'{family}-w{weight:g}'
                directory.mkdir(exist_ok=True)
                if not (directory / f'{family}.json').exists():
                    random.seed(42)
                    np.random.seed(42)
                    args = argparse.Namespace(out=directory, device=a.device, batch=a.batch,
                        epochs=3, lr=2e-5, length=128, fp32=False, write_weight=weight,
                        final_epoch=True)
                    save(directory / f'{family}.json', fit_neural(args, family, train, valid))
                    gc.collect()
                    torch.cuda.empty_cache()
                score = scorer(directory, family, a.device, a.inference_batch)
                mt = Translator(a.device)
                for threshold in THRESHOLDS:
                    name = f'{family}-w{weight:g}-t{threshold:g}'
                    measure(mt, name, learned(score, threshold, family == 'hybrid'),
                            family, weight, threshold, score)
                del score, mt
                gc.collect()
                torch.cuda.empty_cache()
        if a.worker:
            return
        tables(points,dest,split)
        selected = dict(baseline=baseline['name'], selections={})
        floor = baseline['bleu'] - 1
        for family in ('context', 'hybrid'):
            for group, subset in (
                ('original', [x for x in points if x['family'] == family and x['weight'] == 1 and x['threshold'] == .5]),
                ('threshold', [x for x in points if x['family'] == family and x['weight'] == 1]),
                ('weighted', [x for x in points if x['family'] == family and x['threshold'] == .5]),
                ('joint', [x for x in points if x['family'] == family])):
                choice = subset[0] if group == 'original' else choose(subset, floor)
                selected['selections'][f'{family}-{group}'] = choice
        save(dest / 'selection.json', selected)
    else:
        selection = load(dest / 'selection.json')
        mt = Translator(a.device)
        for index, (name, policy) in enumerate(dict(FIXED, **{'wait-all': wait_all}).items()):
            if a.worker and len(a.families) == 1:
                shard = 0 if a.families[0] == 'context' else 1
                if index % 2 != shard:
                    continue
            measure(mt, name, policy, 'fixed')
        unique = {v['name']: v for v in selection['selections'].values() if v}
        controls = dest / 'matched-controls.json'

        if controls.exists():
            unique.update({p['name']:p for p in load(controls)['controls'].values()})

        for name, point in unique.items():
            if a.worker and point['family'] not in a.families:
                continue
            family, weight, threshold = [point[k] for k in ('family', 'weight', 'threshold')]
            score = scorer(dest / f'{family}-w{weight:g}', family, a.device, a.inference_batch)
            measure(mt, name, learned(score, threshold, family == 'hybrid'),family, weight, threshold, score)
            del score
            torch.cuda.empty_cache()

        if not a.worker:
            tables(points,dest,split)


if __name__ == '__main__':
    main()
