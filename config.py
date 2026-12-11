"""Final split-protocol settings used in the GEM paper.

Shared values are defined once. Dataset overrides contain only settings that
differ from those shared values. The loss weights and temperatures follow the
paper notation: lambda_rec, lambda_hgc, lambda_align, lambda_dist, tau_f, and
tau_q. The neighborhood sizes k_h and k_g denote hypergraph and HGC neighbors.
"""

import copy
from types import SimpleNamespace


SUPPORTED_DATASETS = ("Web", "BDGP", "CIFAR100", "XuZhou", "Augsburg", "MUUFL")

DATASET_ALIASES = {
    "web": "Web",
    "webkb": "Web",
    "bdgp": "BDGP",
    "cifar100": "CIFAR100",
    "cifar-100": "CIFAR100",
    "xuzhou": "XuZhou",
    "xu-zhou": "XuZhou",
    "xu_zhou": "XuZhou",
    "augsburg": "Augsburg",
    "muufl": "MUUFL",
    "muufl-gulfport": "MUUFL",
}

# Optimization and protocol defaults shared by the six reported datasets.
DEFAULT_CONFIG = {
    "seed": 10,  # Run seed for CUDA, NumPy, Python, and K-means.
    "torch_seed": 10,  # Seed for PyTorch model initialization.
    "scaler": "raw",  # Feature preprocessing mode applied to each view.
    "view_order": "natural",  # Order in which dataset views are loaded.
    "split_count": 10,  # Number of class-balanced splits used for evaluation.
    "split_seed": 250307,  # Seed used to construct deterministic data splits.
    "kmeans_n_init": 10,  # Number of K-means initializations per split.
    "learning_rate": 0.0003,  # Adam learning rate for both training stages.
    "weight_decay": 0.0,  # Adam weight-decay coefficient.
    "pretrain_epochs": 200,  # Number of autoencoder pretraining epochs.
    "training_epochs": 300,  # Number of joint optimization epochs.
    "lambda_rec": 0.001,  # Weight of the reconstruction loss.
    "lambda_hgc": 0.03,  # Weight of the hypergraph contrastive loss.
    "lambda_align": 0.1,  # Weight of the assignment alignment loss.
    "lambda_dist": 0.003,  # Weight of the assignment distribution loss.
    "tau_f": 0.5,  # Temperature for feature-level contrastive similarity.
    "tau_q": 0.5,  # Temperature for assignment-level similarity.
    "gamma": 0.005,  # Weight assigned to graph-neighbor positives in HGC.
    "k_h": 30,  # Neighbor count used to construct each view hypergraph.
    "k_g": 10,  # Neighbor count used to select HGC positive pairs.
    "hgnn_dropout": 0.003,  # Dropout probability in the shared HGNN backbone.
    "latent_dim": 512,  # Dimension of the encoded representation z.
    "hidden_dim": 512,  # Dimension of the HGNN representation h.
    "projection_dim": 512,  # Dimension of the projected feature f.
    "pretrain_batch_size": 1024,  # Mini-batch size for autoencoder pretraining.
    "graph_update_interval": 10,  # Epoch interval for rebuilding hypergraphs.
    "hgnn_layers": 1,  # Number of layers in the shared HGNN backbone.
    "cluster_hidden_dim": 0,  # Hidden width of the head; zero uses a linear head.
    "normalized": True,  # Use cosine similarity for assignment alignment.
}

DATASET_OVERRIDES = {
    "Web": {
        "torch_seed": 11,
        "split_count": 2,
        "kmeans_n_init": 50,
        "learning_rate": 0.0001,
        "lambda_dist": 1.0,
        "tau_q": 1.0,
        "k_h": 10,
        "k_g": 8,
        "hgnn_dropout": 0.001,
        "pretrain_batch_size": 256,
        "hgnn_layers": 2,
        "cluster_hidden_dim": 128,
        "normalized": False,
    },
    "BDGP": {
        "scaler": "minmax",
        "split_count": 5,
        "kmeans_n_init": 50,
        "lambda_rec": 0.008,
        "lambda_hgc": 0.003,
        "lambda_align": 0.003,
        "lambda_dist": 0.5,
        "tau_f": 1.0,
        "gamma": 0.001,
        "k_h": 2,
        "k_g": 4,
        "hgnn_dropout": 0.0003,
        "hidden_dim": 1024,
        "projection_dim": 1024,
        "pretrain_batch_size": 500,
    },
    "CIFAR100": {
        "learning_rate": 0.0005,
        "training_epochs": 1000,
        "lambda_rec": 0.005,
        "lambda_align": 0.03,
        "lambda_dist": 0.1,
        "tau_q": 1.0,
        "gamma": 0.008,
        "k_h": 3,
        "k_g": 2,
        "hgnn_dropout": 0.0,
        "pretrain_batch_size": 1000,
    },
    "XuZhou": {
        "scaler": "minmax",
        "view_order": "210",
        "split_count": 14,
        "learning_rate": 0.0001,
        "training_epochs": 800,
        "lambda_align": 0.3,
        "tau_f": 0.3,
        "tau_q": 0.3,
        "gamma": 0.003,
        "k_h": 50,
        "hgnn_dropout": 0.03,
        "hidden_dim": 1024,
        "projection_dim": 1024,
        "pretrain_batch_size": 512,
        "graph_update_interval": 300,
    },
    "Augsburg": {
        "scaler": "row_l2",
        "split_count": 16,
        "training_epochs": 500,
        "tau_q": 1.0,
        "k_g": 20,
        "latent_dim": 128,
        "hidden_dim": 256,
        "projection_dim": 256,
    },
    "MUUFL": {
        "scaler": "standard",
        "training_epochs": 250,
        "k_h": 200,
        "k_g": 100,
        "latent_dim": 128,
        "hidden_dim": 256,
        "projection_dim": 256,
        "graph_update_interval": 50,
        "cluster_hidden_dim": 128,
    },
}


def normalize_dataset_name(dataset):
    key = str(dataset).strip()
    return DATASET_ALIASES.get(key.lower(), key)


def get_supported_datasets():
    return list(SUPPORTED_DATASETS)


def build_config(dataset):
    dataset_name = normalize_dataset_name(dataset)
    if dataset_name not in SUPPORTED_DATASETS:
        supported = ", ".join(SUPPORTED_DATASETS)
        raise ValueError(f"Unknown dataset: {dataset}. Supported datasets: {supported}")

    overrides = copy.deepcopy(DATASET_OVERRIDES[dataset_name])
    unknown = sorted(set(overrides) - set(DEFAULT_CONFIG))
    if unknown:
        raise ValueError(f"Unknown parameters for {dataset_name}: {unknown}")

    config = {"dataset": dataset_name, **copy.deepcopy(DEFAULT_CONFIG)}
    config.update(overrides)
    return config


def get_config(dataset="Web", seed=10):
    config = build_config(dataset)
    config["seed"] = int(seed)
    return SimpleNamespace(**config)
