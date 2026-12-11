"""Synthetic manifest-driven pose selection without model construction."""
import csv
import pickle

import pytest

from core import splits
from train import train_lora


@pytest.fixture
def sample(tmp_path, monkeypatch):
    path = tmp_path / 'ids.csv'
    with path.open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=['clip_id', 'article_id'])
        writer.writeheader()
        writer.writerows({'clip_id': cid, 'article_id': 'article_1'}
                         for cid in ('clip_1', 'clip_2', 'clip_3'))
    for cid in ('clip_1', 'clip_2', 'extra_1'):
        with (tmp_path / (cid + '.pkl')).open('wb') as fh:
            pickle.dump({'clip_id': cid}, fh)
    rows = splits.read_rows(path)
    monkeypatch.setattr(train_lora.runtime, 'pose_sample', lambda loader, pose, ref, cid: pose['clip_id'])
    refs = {r['clip_id']: '' for r in rows}
    return train_lora.PoseDataset(rows, refs, str(tmp_path), object())


def test_extra_is_not_selected_or_loaded(sample):
    calls = []
    real_load = sample.load_pose
    def record(cid):
        calls.append(cid)
        return real_load(cid)
    sample.load_pose = record
    for i in range(len(sample)):
        try:
            sample[i]
        except FileNotFoundError:
            pass
    # Three manifest rows generate three load requests; none names extra_1.
    assert calls == ['clip_1', 'clip_2', 'clip_3']
    assert 'extra_1' not in calls


def test_present_ids_are_loaded(sample):
    # The first two rows are clip_1 and clip_2, and both have matching files.
    assert [sample[0], sample[1]] == ['clip_1', 'clip_2']


def test_missing_id_raises(sample):
    # The third manifest row has no corresponding file.
    with pytest.raises(FileNotFoundError):
        sample[2]
