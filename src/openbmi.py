"""OpenBMI Lee2019-MI offline session adapter."""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly


def load_session(path, *, normalize=True):
    d = loadmat(path, variable_names=['EEG_MI_train'], simplify_cells=True)['EEG_MI_train']
    x = np.asarray(d['x'])
    channels = tuple(map(str, d['chan']))
    labels = np.asarray(d['y_dec'])
    starts = np.asarray(d['t'])
    mapping = {int(k): str(v).strip().lower() for k, v in d['class']}
    if mapping != {1: 'right', 2: 'left'} or np.unique(labels, return_counts=True)[1].tolist() != [50, 50] or set(labels) != set(mapping):
        raise ValueError('Unexpected offline labels')
    if d['fs'] != 1000 or x.ndim != 2 or x.shape[1] != 62 or len(set(channels)) != 62 or len(channels) != 62:
        raise ValueError('Unexpected EEG sampling rate or channels')
    if starts.shape != (100,) or np.any(starts != starts.astype(int)) or starts[0] < 0 or starts[-1] + 4000 > len(x) or np.any(np.diff(starts) < 4000):
        raise ValueError('Unexpected cue indices')
    trials = np.stack([x[int(i):int(i)+4000].T for i in starts]).astype(np.float32)
    trials = resample_poly(trials, 16, 125, axis=-1)
    if trials.shape != (100, 62, 512) or not np.isfinite(trials).all():
        raise ValueError('Invalid EEG epochs')
    sd = trials.std(axis=-1, keepdims=True)
    if np.any(sd <= 0):
        raise ValueError('Constant EEG channel in trial')
    if normalize:
        trials = (trials - trials.mean(axis=-1, keepdims=True)) / sd
    return trials, (labels == 1).astype(np.int64), channels, starts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='数据根目录，其下含 sess01 / sess02 子文件夹')
    args = parser.parse_args()
    previous = None
    for session in (1, 2):
        file = args.root / f'sess{session:02d}' / f'sess{session:02d}_subj01_EEG_MI.mat'
        x, y, channels, starts = load_session(file)
        if previous is not None and previous != channels:
            raise ValueError('Channel order differs by day')
        previous = channels
        print(file.name, x.shape, np.bincount(y).tolist())
