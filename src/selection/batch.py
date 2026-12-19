"""One outer fold, one budget and one seed combination per run."""
import csv
from pathlib import Path
from . import fit


def align(rows, records):
    keys = [[(r.subject, r.split, r.digest, str(len(r.y)//2), f'C{k}')
             for k in range(4)] for r in rows]
    expected = {key for group in keys for key in group}
    table = {}
    for record in records:
        key = (record['subject'], record['split_id'], record['checkpoint_id'],
               str(record['budget_per_class']), record['candidate'])
        if key not in expected or key in table:
            raise ValueError(f'Unexpected or duplicate historical score: {key}')
        table[key] = float(record['bacc'])
    if expected != table.keys():
        raise ValueError('Missing historical score')
    return [[table[key] for key in group] for group in keys]


def run_fold(history, targets, records, *, held_out, run_id, output, alpha=1., seed=0,
             repeats=32, drop=None, supervision='cross_day', penalty=1., threshold=0.):
    held_out = frozenset(held_out)
    if not run_id or len(targets) != len(held_out) or {t.subject for t in targets} != held_out:
        raise ValueError('Provide run ID and one calibration per held-out subject')
    history = sorted(history, key=lambda r: r.subject)
    scores = None if supervision == 'same_day' else align(history, records)
    model = fit(history, scores, held_out=held_out, alpha=alpha, seed=seed,
                repeats=repeats, drop=drop, supervision=supervision)
    logs = []
    for target in targets:
        row = model.select(target, penalty=penalty, threshold=threshold)
        row.update(run_id=run_id, feature_version='v2' if model.extended else 'v1',
                   alpha=alpha, seed=seed, repeats=repeats, drop=drop, supervision=supervision)
        for name in ['gain', 'sd']:
            for k, value in enumerate(row.pop(name)):
                row[f'{name}_C{k}'] = value
        for k in range(4):
            row[f'score_C{k}'] = row[f'gain_C{k}'] - penalty * row[f'sd_C{k}']
        logs.append(row)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(logs[0]))
        writer.writeheader()
        writer.writerows(logs)
    return logs
