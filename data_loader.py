import copy
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.io
import torch
from sklearn.preprocessing import MinMaxScaler, StandardScaler, normalize
from torch.utils.data import Dataset


PACKAGE_DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_ROOT = PACKAGE_DATA_DIR if PACKAGE_DATA_DIR.exists() else Path(__file__).resolve().parents[1] / "data"

DATASET_FILES = {
    "Web": "WebKB.mat",
    "BDGP": "BDGP.mat",
    "CIFAR100": "cifar100.mat",
    "XuZhou": "XuZhou/XuZhou.mat",
    "Augsburg": "Augsburg/TestImage.mat",
    "MUUFL": "MUUFL/muufl.mat",
}


class MultiViewDataset(Dataset):
    """Multi-view samples with labels and stable source indices."""

    def __init__(self, views, labels, source_indices=None):
        self.views = [
            np.nan_to_num(view.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            for view in views
        ]
        self.labels = np.asarray(labels).reshape(-1, 1)
        if source_indices is None:
            source_indices = np.arange(self.labels.shape[0], dtype=np.int64)
        self.source_indices = np.asarray(source_indices, dtype=np.int64).reshape(-1)
        if self.source_indices.shape[0] != self.labels.shape[0]:
            raise ValueError("source_indices and labels must have the same length")

    def __len__(self):
        return self.labels.shape[0]

    def __getitem__(self, index):
        views = [torch.from_numpy(view[index]) for view in self.views]
        label = torch.from_numpy(self.labels[index])
        sample_index = torch.from_numpy(np.array(index)).long()
        return views, label, sample_index


def label_column(labels):
    return np.asarray(labels).reshape(-1, 1)


def format_view(view_data, sample_count):
    view = np.asarray(view_data)
    if view.ndim != 2:
        view = view.reshape(view.shape[0], -1)
    if view.shape[0] != sample_count and view.shape[1] == sample_count:
        view = view.T
    if view.shape[0] != sample_count:
        raise ValueError(f"View shape {view.shape} does not match {sample_count} samples")
    return np.nan_to_num(view.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def scale_view(view, scaler):
    if scaler == "raw":
        return view
    if scaler == "minmax":
        return MinMaxScaler().fit_transform(view).astype(np.float32)
    if scaler == "standard":
        return StandardScaler().fit_transform(view).astype(np.float32)
    if scaler == "row_l2":
        return normalize(view, norm="l2").astype(np.float32)
    raise ValueError(f"Unknown scaler: {scaler}")


def order_views(views, order):
    if order in {None, "", "natural"}:
        return views
    indices = [int(item) for item in re.findall(r"\d", str(order))]
    if not indices or len(set(indices)) != len(indices):
        raise ValueError(f"Invalid view order: {order}")
    if max(indices) >= len(views):
        raise ValueError(f"View order {order} exceeds the {len(views)} available views")
    return [views[index] for index in indices]


def load_web(mat):
    labels = mat["gnd"].reshape(-1)
    views = mat["X"]
    return [views[0, 0], views[0, 1]], labels


def load_bdgp(mat):
    return [mat["X1"], mat["X2"]], mat["Y"].reshape(-1)


def load_cifar100(mat):
    raw_labels = mat["truelabel"]
    labels = raw_labels.ravel()[0].reshape(-1) if raw_labels.dtype == object else raw_labels.reshape(-1)
    views = [np.asarray(item, dtype=np.float32).T for item in mat["data"].ravel()]
    return views, labels


def load_xuzhou(mat):
    labels = normalize_labels(mat["Y"])
    views = [
        np.asarray(mat["X1"], dtype=np.float32),
        np.asarray(mat["X2"], dtype=np.float32),
        np.asarray(mat["X3"], dtype=np.float32),
    ]
    return views, labels


def normalize_labels(labels):
    labels = np.asarray(labels).reshape(-1).astype(np.int64)
    values = np.unique(labels)
    if np.array_equal(values, np.arange(1, values.shape[0] + 1)):
        labels = labels - 1
    return labels


def flatten_labeled_images(views, label_image):
    labels_2d = np.asarray(label_image)
    mask = labels_2d.reshape(-1) > 0
    labels = labels_2d.reshape(-1).astype(np.int64)[mask] - 1
    sample_count = labels_2d.size
    flattened = []
    for view in views:
        array = np.asarray(view, dtype=np.float32)
        if array.ndim == 2:
            array = array[:, :, np.newaxis]
        flat = array.reshape(sample_count, -1)
        flattened.append(
            np.nan_to_num(flat[mask], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        )
    return flattened, labels


def load_augsburg(mat):
    data_dir = DATA_ROOT / "Augsburg"
    hsi = load_mat(data_dir / "data_HS_LR.mat")["data_HS_LR"]
    sar = load_mat(data_dir / "data_SAR_HR.mat")["data_SAR_HR"]
    dsm = load_mat(data_dir / "data_DSM.mat")["data_DSM"]
    return flatten_labeled_images([hsi, sar, dsm], mat["TestImage"])


def load_muufl(mat):
    record = mat["hsi"][0, 0]
    hsi = record["Data"]
    lidar = record["Lidar"][0, 0][0, 0]["z"]
    labels = record["sceneLabels"][0, 0]["labels"]
    return flatten_labeled_images([hsi, lidar], labels)


DATASET_LOADERS = {
    "Web": load_web,
    "BDGP": load_bdgp,
    "CIFAR100": load_cifar100,
    "XuZhou": load_xuzhou,
    "Augsburg": load_augsburg,
    "MUUFL": load_muufl,
}


@lru_cache(maxsize=4)
def load_mat(path):
    return scipy.io.loadmat(path)


def balanced_split_indices(labels, split_id, split_count, split_seed):
    """Create deterministic class-balanced splits used by the paper protocol."""
    labels = np.asarray(labels).reshape(-1)
    split_id = int(split_id)
    split_count = int(split_count)
    split_seed = int(split_seed)
    if split_count <= 0:
        raise ValueError("split_count must be positive")
    if split_id < 0 or split_id >= split_count:
        raise ValueError(f"split_id must be in [0, {split_count - 1}], got {split_id}")

    # Reuse the same stratified partition so training and evaluation use disjoint indices.
    rng = np.random.default_rng(split_seed)
    selected_parts = []
    for label in np.unique(labels):
        indices = rng.permutation(np.where(labels == label)[0])
        selected_parts.append(np.array_split(indices, split_count)[split_id])

    selected = np.concatenate(selected_parts)
    order_rng = np.random.default_rng(split_seed + 1000003 + split_id)
    return order_rng.permutation(selected).astype(np.int64)


def load_split(config, split_id):
    split_config = copy.copy(config)
    split_config.split_id = int(split_id)
    return load_data(config.dataset, split_config)


def load_data(dataset, config):
    if dataset not in DATASET_FILES:
        supported = ", ".join(DATASET_FILES)
        raise ValueError(f"Unsupported dataset: {dataset}. Supported datasets: {supported}")

    path = DATA_ROOT / DATASET_FILES[dataset]
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    views, labels = DATASET_LOADERS[dataset](load_mat(path))

    split_id = int(getattr(config, "split_id", 0))
    split_count = int(config.split_count)
    source_indices = balanced_split_indices(labels, split_id, split_count, config.split_seed)
    views = [np.asarray(view)[source_indices] for view in views]
    labels = np.asarray(labels).reshape(-1)[source_indices]

    labels = label_column(labels)
    views = order_views(views, config.view_order)
    # Fit any data-dependent scaling within the selected split only.
    views = [scale_view(format_view(view, labels.shape[0]), config.scaler) for view in views]

    loaded = MultiViewDataset(views, labels, source_indices)
    dimensions = [view.shape[1] for view in views]
    class_count = int(np.unique(labels).shape[0])
    return loaded, dimensions, len(dimensions), len(loaded), class_count
