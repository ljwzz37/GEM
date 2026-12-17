import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import normalize as sklearn_normalize
from torch.utils.data import DataLoader

try:
    from .data_loader import load_split
    from .trainer import (
        build_view_hypergraphs,
        collect_views,
        extract_latent_bank,
        metrics_as_percent,
    )
except ImportError:
    from data_loader import load_split
    from trainer import build_view_hypergraphs, collect_views, extract_latent_bank, metrics_as_percent


def clustering_accuracy(labels, predictions):
    labels = labels.astype(np.int64)
    size = max(predictions.max(), labels.max()) + 1
    counts = np.zeros((size, size), dtype=np.int64)
    for index in range(predictions.size):
        counts[predictions[index], labels[index]] += 1
    rows, columns = linear_sum_assignment(counts.max() - counts)
    return sum(counts[row, column] for row, column in zip(rows, columns)) / predictions.size


def clustering_metrics(labels, predictions):
    return (
        clustering_accuracy(labels, predictions),
        normalized_mutual_info_score(labels, predictions),
        adjusted_rand_score(labels, predictions),
    )


def fuse_assignments(assignments, eps=1e-9):
    """Fuse view assignments with the fixed confidence-weighted product rule."""
    stacked = torch.stack(assignments, dim=0)
    confidence = stacked.max(dim=2).values
    weights = confidence / confidence.sum(dim=0, keepdim=True).clamp_min(eps)
    log_assignments = torch.stack(
        [assignment.clamp_min(eps).log() for assignment in assignments], dim=0
    )
    return (weights.unsqueeze(2) * log_assignments).sum(dim=0)


def probability_rows(values):
    array = np.asarray(values, dtype=np.float64)
    row_sums = array.sum(axis=1)
    if np.all(array >= -1e-8) and np.allclose(row_sums, 1.0, atol=1e-4):
        return array
    shifted = array - array.max(axis=1, keepdims=True)
    exponential = np.exp(shifted)
    return exponential / exponential.sum(axis=1, keepdims=True).clip(min=1e-12)


def extract_split_features(model, config, split_id, device):
    dataset, dimensions, view_count, sample_count, class_count = load_split(config, split_id)
    views, labels = collect_views(dataset, view_count, sample_count)
    latent_bank = extract_latent_bank(
        model,
        views,
        device,
        min(config.pretrain_batch_size, sample_count),
    )
    # Rebuild each view's hypergraph from this split with the trained encoder frozen.
    neighbors, hypergraphs = build_view_hypergraphs(latent_bank, config, device)
    model.set_hypergraphs(hypergraphs)

    loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False)
    hidden_batches = [[] for view_index in range(view_count)]
    fused_batches = []
    label_batches = []
    model.eval()
    with torch.no_grad():
        for batch_views, batch_labels, sample_indices in loader:
            batch_views = [view.to(device) for view in batch_views]
            outputs = model(batch_views)
            hidden_features = outputs[2]
            assignments = outputs[4]
            fused = fuse_assignments(assignments)
            for view_index in range(view_count):
                hidden_batches[view_index].append(hidden_features[view_index].cpu().numpy())
            fused_batches.append(fused.cpu().numpy())
            label_batches.append(batch_labels.numpy())

    hidden_features = [np.concatenate(items, axis=0) for items in hidden_batches]
    # Form U by normalizing each R, concatenating the views and normalizing again.
    concatenated = sklearn_normalize(
        np.concatenate(
            [sklearn_normalize(features, axis=1) for features in hidden_features], axis=1
        ),
        axis=1,
    )
    fused = probability_rows(np.concatenate(fused_batches, axis=0))
    labels = np.concatenate(label_batches, axis=0).reshape(sample_count)
    return {
        "split_id": int(split_id),
        "features": concatenated,
        "assignments": fused,
        "labels": labels,
        "sample_count": sample_count,
        "class_count": class_count,
    }


def build_alignment_scores(local_predictions, assignments, class_count):
    local_predictions = np.asarray(local_predictions).reshape(-1)
    scores = np.zeros((class_count, class_count), dtype=np.float64)
    for cluster_id in range(class_count):
        mask = local_predictions == cluster_id
        if mask.any():
            scores[cluster_id] = assignments[mask].sum(axis=0)
    return scores


def align_clusters(local_predictions, assignments, class_count):
    # Match local IDs to shared Q columns without using ground-truth labels.
    scores = build_alignment_scores(local_predictions, assignments, class_count)
    rows, columns = linear_sum_assignment(-scores)
    mapping = np.arange(class_count, dtype=np.int64)
    mapping[rows] = columns
    aligned = mapping[np.asarray(local_predictions).reshape(-1)]
    cluster_sizes = np.bincount(local_predictions, minlength=class_count)
    confidence = float(np.mean(scores[rows, columns] / np.maximum(cluster_sizes[rows], 1)))
    return aligned, mapping, confidence


def evaluate_splits(model, config, device):
    """Run split-local KMeans and align local IDs with the shared Q dimensions."""
    split_results = []
    predictions = []
    labels = []
    confidences = []
    scope = getattr(config, "evaluate_scope", "onlyUnseenSamples")
    if scope not in ("allSamples", "onlyUnseenSamples"):
        raise ValueError(f"Unknown evaluate_scope: {scope}")
    first_split = 1 if scope == "onlyUnseenSamples" else 0
    if first_split >= config.split_count:
        raise ValueError(f"No splits available for evaluate_scope={scope}")

    for split_id in range(first_split, config.split_count):
        payload = extract_split_features(model, config, split_id, device)
        local_predictions = KMeans(
            n_clusters=payload["class_count"],
            n_init=config.kmeans_n_init,
            random_state=config.seed,
        ).fit_predict(payload["features"])
        aligned, mapping, confidence = align_clusters(
            local_predictions,
            payload["assignments"],
            payload["class_count"],
        )
        acc, nmi, ari = clustering_metrics(payload["labels"], aligned)
        metrics = metrics_as_percent(acc, nmi, ari)
        split_results.append(
            {
                "split_id": split_id,
                "sample_count": payload["sample_count"],
                "alignment_confidence": confidence,
                "alignment_mapping": mapping.tolist(),
                **metrics,
            }
        )
        predictions.append(aligned)
        labels.append(payload["labels"])
        confidences.append(confidence)
        print(
            "Split {}: ACC={:.2f} NMI={:.2f} ARI={:.2f}".format(
                split_id, metrics["acc"], metrics["nmi"], metrics["ari"]
            )
        )

    # Score all selected samples together after aligning the split-local IDs.
    acc, nmi, ari = clustering_metrics(np.concatenate(labels), np.concatenate(predictions))
    overall = metrics_as_percent(acc, nmi, ari)
    overall["alignment_confidence"] = float(np.mean(confidences))
    return split_results, overall
