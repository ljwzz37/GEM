import random

import numpy as np
import torch


def set_random_seed(seed, torch_seed=None):
    """Set the random sources used by the published experiments."""
    fixed_torch_seed = seed if torch_seed is None else torch_seed
    torch.manual_seed(fixed_torch_seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(
        "seed_map:"
        f" run={seed}"
        f" torch={fixed_torch_seed}"
        f" cuda={seed}"
        f" numpy={seed}"
        f" python={seed}"
    )


@torch.no_grad()
def build_knn(features, neighbor_count, block_size=4096, device=None):
    """Return exact Euclidean neighbors without materializing all distances on CPU."""
    if not torch.is_tensor(features):
        features = torch.tensor(features, dtype=torch.float32)
    features = features.detach().float()
    sample_count = features.shape[0]
    if sample_count <= 1:
        return torch.empty((sample_count, 0), dtype=torch.long)

    neighbor_count = min(max(1, int(neighbor_count)), sample_count - 1)
    if device is None:
        device = features.device if features.is_cuda else torch.device("cuda")
    work = features.to(device)
    neighbors = []
    for start in range(0, sample_count, block_size):
        end = min(start + block_size, sample_count)
        distances = torch.cdist(work[start:end], work, p=2)
        rows = torch.arange(end - start, device=device)
        columns = torch.arange(start, end, device=device)
        distances[rows, columns] = float("inf")
        neighbors.append(
            torch.topk(distances, k=neighbor_count, dim=1, largest=False).indices.cpu()
        )
    return torch.cat(neighbors, dim=0)


def build_hypergraph(neighbors, device, dtype=torch.float32):
    """Build an incidence matrix with one centered hyperedge per sample."""
    neighbors = neighbors.cpu().long()
    sample_count = neighbors.shape[0]
    if sample_count == 0:
        indices = torch.empty((2, 0), dtype=torch.long, device=device)
        values = torch.empty((0,), dtype=dtype, device=device)
        return torch.sparse_coo_tensor(indices, values, (0, 0), device=device, dtype=dtype)

    centers = torch.arange(sample_count, dtype=torch.long).view(-1, 1)
    # Column i of the incidence matrix H contains node i and its k_h neighbors.
    nodes = torch.cat([centers, neighbors], dim=1)
    edge_ids = centers.expand_as(nodes).reshape(-1)
    node_ids = nodes.reshape(-1)
    values = torch.ones(node_ids.numel(), dtype=dtype, device=device)
    indices = torch.stack([node_ids.to(device), edge_ids.to(device)], dim=0)
    return torch.sparse_coo_tensor(
        indices,
        values,
        (sample_count, sample_count),
        device=device,
        dtype=dtype,
    ).coalesce()
