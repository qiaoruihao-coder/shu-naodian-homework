"""One outer fold and one budget per fit. Candidate axis is C0,C1,C2,C3."""
from dataclasses import dataclass
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge


@dataclass(frozen=True)
class Calibration:
    subject: str
    split: str
    digest: str
    sources: tuple[str, ...]
    y: np.ndarray
    oof: np.ndarray
    separation: float | None = None
    drift: tuple | None = None

    def features(self, drop):
        y, p = np.asarray(self.y), np.asarray(self.oof)
        if y.ndim != 1 or not len(y) or not np.isin(y, [0, 1]).all() or 2*y.sum() != len(y):
            raise ValueError('Expected equal left/right budget')
        if (p.shape != (4, len(y), 2) or not np.isfinite(p).all() or
                np.any((p < 0) | (p > 1)) or not np.allclose(p.sum(2), 1)):
            raise ValueError('Invalid OOF probabilities')
        groups = {'score': (p.argmax(2) == y).mean(1),
                  'disagreement': np.abs(p[1:, :, 1]-p[0, :, 1]).mean(1)}
        if self.separation is not None or self.drift is not None:
            extra = np.asarray([self.separation, *(self.drift or ())], dtype=float)
            if extra.shape != (4,) or not np.isfinite(extra).all() or (extra < 0).any():
                raise ValueError('Incomplete calibration descriptors')
            groups.update(separation=extra[:1], drift=extra[1:])
        if drop is not None:
            groups.pop(drop)
        return np.concatenate(list(groups.values()))


@dataclass
class Selector:
    models: list
    held_out: frozenset
    split: str
    size: int
    drop: str | None
    extended: bool

    def select(self, row, *, penalty=1., threshold=0.):
        check_row(row, self.held_out, self.split, self.size)
        if row.subject not in self.held_out or min(penalty, threshold) < 0 or not np.isfinite([penalty, threshold]).all():
            raise ValueError('Invalid target or selection parameters')
        if self.extended != (row.separation is not None):
            raise ValueError("Mixed feature versions")
        x = row.features(self.drop)[None, :]
        pred = np.stack([m.predict(x)[0] for m in self.models])
        gain, sd = pred[0], pred[1:].std(axis=0)
        scores = gain - penalty * sd
        winner = int(scores.argmax()) if scores.max() > threshold else 0
        return dict(candidate=f'C{winner}', gain=gain.tolist(), sd=sd.tolist(),
                    subject=row.subject, checkpoint_id=row.digest, split_id=row.split,
                    budget_per_class=len(row.y)//2, penalty=penalty, threshold=threshold)


def fit(rows, scores, *, held_out, alpha=1., seed=0, repeats=32, drop=None,
        supervision='cross_day'):
    """One row per historical subject. Scores are aligned BAcc fractions."""
    held_out = frozenset(held_out)
    if (not held_out or len(rows) < 2 or repeats < 2 or alpha <= 0 or
            len({r.subject for r in rows}) != len(rows)):
        raise ValueError('Require unique historical subjects, outer split and valid parameters')
    for row in rows:
        check_row(row, held_out, rows[0].split, len(rows[0].y))
        if row.subject in held_out:
            raise ValueError('Held-out subject in training')
    x = np.stack([r.features(drop) for r in rows])
    y = np.asarray(scores, dtype=float)
    rng = np.random.default_rng(seed)
    if supervision == 'same_day':
        y = np.stack([(r.oof.argmax(2) == r.y).mean(1) for r in rows])
    elif supervision == 'shuffle':
        y = rng.permutation(y)
    elif supervision != 'cross_day':
        raise ValueError('Unknown supervision')
    if y.shape != (len(rows), 4) or not np.isfinite(y).all() or np.any((y < 0) | (y > 1)):
        raise ValueError('Require one row of four BAcc fractions per subject')
    gains = y - y[:, :1]
    indices = np.arange(len(rows))
    draws = np.random.default_rng(seed).choice(indices, (repeats, len(rows)))
    models = [make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(x[i], gains[i])
              for i in [indices, *draws]]
    return Selector(models, held_out, rows[0].split, len(rows[0].y), drop, rows[0].separation is not None)


def check_row(row, held_out, split, size):
    if (not row.subject or not row.digest or not row.sources or not split or split == 'unknown'
            or row.split != split or len(row.y) != size
            or set(row.sources).intersection(held_out | {row.subject})):
        raise ValueError('Missing metadata, mixed split/budget or source overlap')


def from_checkpoint(subject, X, y, folds, path, config):
    """Only pass budgeted day-one trials, in the order of the frozen fold list."""
    from src.training import train_candidate, predict_proba, extract_features
    from src.training.checkpoint import read_meta
    meta = read_meta(path)
    y, folds = np.asarray(y), np.asarray(folds)
    sources = tuple(meta['source_subjects'])
    if (subject in sources or not sources or folds.shape != (len(y),) or len(X) != len(y)
            or folds.dtype.kind not in 'iu' or np.any(folds < 0) or len(np.unique(folds)) < 2):
        raise ValueError('Invalid source or fold assignment')
    p = np.full((4, len(y), 2), np.nan)
    changes = []
    for fold in np.unique(folds):
        train, valid = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        if set(y[train]) != {0, 1}:
            raise ValueError('Missing class in training fold')
        for k in range(4):
            result = train_candidate(X=X[train], y=y[train], cal_idx=np.arange(len(train)),
                                     checkpoint_path=path, candidate=f'C{k}', train_cfg=config)
            params = np.concatenate([w.detach().cpu().numpy().ravel()
                                     for w in result['model'].parameters()])
            if k == 0:
                base = params
                if not changes:
                    z = extract_features(result['model'], X, batch_size=8).astype(float)
                    means = np.stack([z[y == j].mean(0) for j in (0, 1)])
                    within = np.mean(np.sum((z - means[y.astype(int)])**2, axis=1))
                    separation = float(np.linalg.norm(means[1]-means[0]) / np.sqrt(within + 1e-12))
                changes.append([])
            else:
                changes[-1].append(np.linalg.norm(params-base) / max(np.linalg.norm(base), 1e-12))
            p[k, valid] = predict_proba(result['model'], X[valid], batch_size=8)
    row = Calibration(subject, meta['split_id'], meta['weight_digest'], sources, y, p,
                      separation, tuple(np.mean(changes, axis=0)))
    row.features(None)
    return row
