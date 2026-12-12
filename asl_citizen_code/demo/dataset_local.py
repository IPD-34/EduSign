"""Local copy of ASLCitizen.__getitem__ from ST-GCN/asl_citizen_dataset_pose.py, unchanged in behaviour.

Poses come from data/poses/<video name>.npy, clips are the ones in data/test_sample.csv,
labels come from data/csv/test.csv and are indexed by data/gloss_list.txt.

Running this file prints one sample and checks every available pose against the original method.
"""
import csv
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

import numpy as np
import torch
import torch.utils.data as data_utl


def downsample(frames, max_frames):
    length = frames.shape[0]
    # Adjust FPS dynamically based on length of video
    increment = max_frames / length
    if increment > 1.0:
        increment = 1.0
    curr_increment = 0
    curr_frame = 0
    new_frames = []
    for f in frames:
        curr_increment += increment
        if curr_increment > curr_frame:
            curr_frame += 1
            new_frames.append(f)
    if len(new_frames) > max_frames:
        new_frames = new_frames[:max_frames]
    return np.array(new_frames)


MAX_FRAMES = 128


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def preprocess(poses_array):
    """(frames, 543, 2) landmarks -> model input (2, 128, 27), float64."""
    #load frames and downsample / pad as needed
    data0 = poses_array
    length = data0.shape[0]
    if length > MAX_FRAMES:
        data0 = downsample(data0, MAX_FRAMES)
    if length < MAX_FRAMES:
        data0 = np.pad(data0, ((0, MAX_FRAMES - length), (0, 0), (0, 0)))

    #normalize keypoints using distance between shoulders as reference
    shoulder_l = data0[:, 11, :]
    shoulder_r = data0[:, 12, :]

    center = np.zeros(2)
    for i in range(len(shoulder_l)):
        center_i = (shoulder_r[i] + shoulder_l[i]) / 2
        center = center + center_i
    center = center / shoulder_l.shape[0]

    mean_dist = np.mean(np.sqrt(((shoulder_l - shoulder_r) ** 2).sum(-1)))
    if mean_dist != 0:
        scale = 1.0 / mean_dist
        data0 = data0 - center
        data0 = data0 * scale

    #select subset of keypoints for graph
    keypoints = [0, 2, 5, 11, 12, 13, 14, 33, 37, 38, 41, 42, 45, 46, 49, 50, 53, 54,
                 58, 59, 62, 63, 66, 67, 70, 71, 74]
    data0 = data0[:, 0:75, :]
    posedata = data0[:, 0:33, :]
    rhdata = data0[:, 33:54, :]
    lhdata = data0[:, 54:, :]

    data = np.concatenate([posedata, lhdata, rhdata], axis=1)
    data = data[:, keypoints, :]
    data = np.transpose(data, (2, 0, 1))

    return torch.from_numpy(data).double()


class LocalASLCitizen(data_utl.Dataset):
    def __init__(self):
        glosses = (DATA / "gloss_list.txt").read_text(encoding="utf-8").splitlines()
        self.gloss_dict = {g: i for i, g in enumerate(glosses)}
        test = {r["Video file"]: r for r in read_csv(DATA / "csv" / "test.csv")}
        self.video_info, self.pose_paths, self.labels = [], [], []
        for sample in read_csv(DATA / "test_sample.csv"):
            row = test[sample["Video file"]]
            self.video_info.append([row["Participant ID"], row["Video file"], row["Gloss"]])
            self.pose_paths.append(DATA / "poses" / (row["Video file"][:-4] + ".npy"))
            self.labels.append(self.gloss_dict[row["Gloss"].strip()])

    def __getitem__(self, index):
        pose_path = self.pose_paths[index]

        #one-hot encode label
        l = self.labels[index]
        label = np.zeros(len(self.gloss_dict))
        label[l] = 1

        ret_img = preprocess(np.load(pose_path))

        name = self.video_info[index]
        name_dict = {'user': name[0], 'filename': name[1], 'gloss': name[2]}

        return ret_img, name_dict, torch.tensor(label, dtype=torch.float)

    def __len__(self):
        return len(self.pose_paths)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "ST-GCN"))
    from asl_citizen_dataset_pose import ASLCitizen

    ds = LocalASLCitizen()
    available = [i for i, p in enumerate(ds.pose_paths) if p.exists()]
    print("clips:", len(ds), "poses available:", len(available))
    i = available[0]
    print("raw pose shape:", np.load(ds.pose_paths[i]).shape)
    x, name, label = ds[i]
    print("sample:", name, "label index:", int(label.argmax()))
    print("shape:", tuple(x.shape), "dtype:", x.dtype)

    # The original __getitem__, run on the same attributes.
    original = ASLCitizen.__new__(ASLCitizen)
    original.__dict__.update(ds.__dict__)
    original.transforms = None
    original.max_frames = 128
    same = sum(torch.equal(ds[i][0], original[i][0]) for i in available)
    print(f"identical to original __getitem__: {same}/{len(available)}")
