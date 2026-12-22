"""Synthetic OpenBMI manifest/QC contract tests. No participant data, no performance claims."""
import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from src.data import manifest, export_npz
from src.data.manifest import (
    build_batch_manifest,
    build_subject_manifest,
    enforce_holdout_isolation,
    save_manifest,
    session_file,
)

CHANNELS = [f"E{i + 1:02d}" for i in range(62)]


def make_payload(labels=None, channels=None, starts=None, raw_len=400000):
    if labels is None:
        labels = np.tile([2, 1], 50)
    if channels is None:
        channels = CHANNELS
    if starts is None:
        starts = np.arange(100) * 4000
    x = np.broadcast_to(np.arange(raw_len, dtype="f")[:, None] % 91, (raw_len, 62))
    return {
        "x": x,
        "fs": 1000,
        "t": np.asarray(starts),
        "y_dec": np.asarray(labels),
        "chan": np.asarray(channels),
        "class": [["1", "right"], ["2", "left"]],
    }


def patch_payloads(payloads):
    def _load(path, **kwargs):
        return {"EEG_MI_train": payloads[Path(path).name]}

    return (
        patch("src.openbmi.loadmat", side_effect=_load),
        patch("src.data.manifest.loadmat", side_effect=_load),
    )


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def _payloads(self, labels_s1=None, labels_s2=None, channels_s2=None, starts=None):
        return {
            session_file(1, 1): make_payload(labels=labels_s1, starts=starts),
            session_file(1, 2): make_payload(labels=labels_s2, channels=channels_s2, starts=starts),
        }

    def test_pass_and_trial_list(self):
        payloads = self._payloads()
        p1, p2 = patch_payloads(payloads)
        with p1, p2:
            m = build_subject_manifest(self.root, 1)

        self.assertEqual(m["qc"]["status"], "pass")
        self.assertTrue(m["qc"]["channel_order_match"])
        trials = m["sessions"]["1"]["trials"] + m["sessions"]["2"]["trials"]
        self.assertEqual(len(trials), 200)
        self.assertEqual(len({t["trial_id"] for t in trials}), 200)
        s1 = m["sessions"]["1"]
        self.assertEqual(s1["counts"], {"left": 50, "right": 50})
        self.assertEqual({t["y_true"] for t in s1["trials"]}, {0, 1})
        # 标签映射：原始 2=left→0，1=right→1
        left = [t for t in s1["trials"] if t["label_name"] == "left"]
        self.assertTrue(all(t["y_true"] == 0 for t in left))

    def test_missing_session_fails(self):
        payloads = {session_file(1, 1): make_payload()}
        p1, p2 = patch_payloads(payloads)
        with p1, p2:
            m = build_subject_manifest(self.root, 1)

        self.assertEqual(m["qc"]["status"], "fail")
        self.assertIn("missing_session", m["qc"]["issues"])
        self.assertEqual(m["qc"]["missing_sessions"], [2])

    def test_class_count_mismatch_fails(self):
        payloads = self._payloads(labels_s1=np.ones(100, dtype=int))
        p1, p2 = patch_payloads(payloads)
        with p1, p2:
            m = build_subject_manifest(self.root, 1)

        self.assertEqual(m["qc"]["status"], "fail")
        self.assertIn("class_count_mismatch", m["qc"]["issues"])

    def test_trial_overlap_fails(self):
        starts = np.arange(100) * 3000  # 间隔 < 4000 原始采样点，窗口重叠
        payloads = self._payloads(starts=starts)
        p1, p2 = patch_payloads(payloads)
        with p1, p2:
            m = build_subject_manifest(self.root, 1)

        self.assertEqual(m["qc"]["status"], "fail")
        self.assertIn("trial_overlap", m["qc"]["issues"])

    def test_out_of_bounds_fails(self):
        starts = np.arange(100) * 4000
        starts[-1] = 400000 - 1000  # 末端 +4000 超出原始信号长度
        payloads = self._payloads(starts=starts)
        p1, p2 = patch_payloads(payloads)
        with p1, p2:
            m = build_subject_manifest(self.root, 1)

        self.assertEqual(m["qc"]["status"], "fail")
        self.assertIn("out_of_bounds", m["qc"]["issues"])

    def test_channel_order_mismatch_fails(self):
        payloads = self._payloads(channels_s2=list(reversed(CHANNELS)))
        p1, p2 = patch_payloads(payloads)
        with p1, p2:
            m = build_subject_manifest(self.root, 1)

        self.assertEqual(m["qc"]["status"], "fail")
        self.assertIn("channel_order_mismatch", m["qc"]["issues"])
        self.assertFalse(m["qc"]["channel_order_match"])

    def test_save_manifest_writes_csv(self):
        payloads = self._payloads()
        p1, p2 = patch_payloads(payloads)
        with p1, p2:
            batch = build_batch_manifest(self.root, [1])
        paths = save_manifest(batch, self.root / "splits" / "manifest")

        with paths["trials"].open(encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 200)
        self.assertEqual(list(rows[0].keys()), list(manifest.TRIAL_CSV_COLUMNS))
        with paths["qc_summary"].open(encoding="utf-8-sig") as fh:
            qc = list(csv.DictReader(fh))
        self.assertEqual(qc[0]["qc_status"], "pass")
        self.assertEqual(qc[0]["channel_order_match"], "True")

    def test_cli_runs_with_subjects(self):
        payloads = self._payloads()
        p1, p2 = patch_payloads(payloads)
        with p1, p2:
            rc = manifest.main([
                "--root", str(self.root), "--subjects", "1",
                "--out", str(self.root / "out"),
            ])
        self.assertEqual(rc, 0)
        self.assertTrue((self.root / "out" / "manifest.json").exists())

    # ---- 封存组强制隔离 ----

    def _write_config(self, dev=(1,), holdout=(3, 4, 5)):
        cfg = {
            "dev_subjects": list(dev),
            "holdout_subjects": list(holdout),
        }
        cfg_path = self.root / "config.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        return cfg_path

    def test_holdout_isolation_rejects_holdout_id(self):
        cfg_path = self._write_config()
        with self.assertRaises(ValueError) as ctx:
            enforce_holdout_isolation([1, 3, 5], cfg_path)
        self.assertIn("封存终测组", str(ctx.exception))

    def test_holdout_isolation_accepts_dev(self):
        cfg_path = self._write_config()
        out = enforce_holdout_isolation([1], cfg_path)
        self.assertEqual(out, [1])

    def test_holdout_isolation_rejects_unknown_id(self):
        cfg_path = self._write_config()
        with self.assertRaises(ValueError):
            enforce_holdout_isolation([99], cfg_path)

    def test_cli_rejects_holdout_subject(self):
        cfg_path = self._write_config()
        payloads = self._payloads()
        p1, p2 = patch_payloads(payloads)
        with p1, p2:
            with self.assertRaises(ValueError):
                manifest.main([
                    "--root", str(self.root), "--subjects", "3",
                    "--config", str(cfg_path),
                    "--out", str(self.root / "out"),
                ])

    # ---- QC 失败返回非零退出码 ----

    def test_cli_returns_nonzero_on_failed_subject(self):
        payloads = {session_file(1, 1): make_payload()}  # 缺第二日会话
        p1, p2 = patch_payloads(payloads)
        with p1, p2:
            rc = manifest.main([
                "--root", str(self.root), "--subjects", "1",
                "--out", str(self.root / "out"),
            ])
        self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
