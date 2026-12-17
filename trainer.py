import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader, TensorDataset

try:
    from .loss import GEMLoss
    from .models import GEM
    from .utils import build_hypergraph, build_knn
except ImportError:
    from loss import GEMLoss
    from models import GEM
    from utils import build_hypergraph, build_knn


def metrics_as_percent(acc, nmi, ari):
    return {
        "acc": round(acc * 100.0, 2),
        "nmi": round(nmi * 100.0, 2),
        "ari": round(ari * 100.0, 2),
    }


def collect_views(dataset, view_count, sample_count):
    loader = DataLoader(dataset, batch_size=min(2048, sample_count), shuffle=False)
    views = [[] for view_index in range(view_count)]
    labels = []
    for batch_views, batch_labels, sample_indices in loader:
        for view_index in range(view_count):
            views[view_index].append(batch_views[view_index].float())
        labels.append(batch_labels)
    return [torch.cat(items, dim=0) for items in views], torch.cat(labels, dim=0)


def build_index_loader(sample_count, batch_size, shuffle):
    indices = torch.arange(sample_count, dtype=torch.long)
    return DataLoader(TensorDataset(indices), batch_size=batch_size, shuffle=shuffle)


def extract_latent_bank(model, views, device, batch_size):
    model.eval()
    latent_bank = [[] for view in views]
    loader = build_index_loader(views[0].shape[0], batch_size, shuffle=False)
    with torch.no_grad():
        for (indices,) in loader:
            batch_views = [view[indices].to(device) for view in views]
            reconstructions, latent_features = model.reconstruct(batch_views)
            for view_index, latent in enumerate(latent_features):
                latent_bank[view_index].append(latent.cpu())
    return [torch.cat(items, dim=0) for items in latent_bank]


def extract_feature_bank(model, views, hypergraphs, device):
    model.eval()
    model.set_hypergraphs(hypergraphs)
    device_views = [view.to(device) for view in views]
    with torch.no_grad():
        outputs = model(device_views, hypergraphs=hypergraphs)
    return {
        "z": [item.cpu() for item in outputs[1]],
        "h": [item.cpu() for item in outputs[2]],
        "q": [item.cpu() for item in outputs[4]],
        "f": [item.cpu() for item in outputs[5]],
    }


def build_view_hypergraphs(latent_bank, config, device):
    neighbors = [
        build_knn(normalize(features, dim=1), config.k_h, device=device)
        for features in latent_bank
    ]
    hypergraphs = [build_hypergraph(view_neighbors, device) for view_neighbors in neighbors]
    return neighbors, hypergraphs


def build_fused_neighbors(hypergraphs, neighbor_count):
    """Fuse equal-weight hypergraph co-occurrence scores for HGC positives."""
    sample_count = hypergraphs[0].shape[0]
    neighbor_count = min(max(1, int(neighbor_count)), sample_count - 1)
    scores = torch.zeros((sample_count, sample_count), dtype=torch.float32)
    view_weight = 1.0 / len(hypergraphs)
    for incidence in hypergraphs:
        incidence = incidence.detach().cpu().coalesce().to(dtype=torch.float32)
        cooccurrence = torch.sparse.mm(incidence, incidence.transpose(0, 1))
        if cooccurrence.is_sparse:
            cooccurrence = cooccurrence.to_dense()
        cooccurrence.fill_diagonal_(0.0)
        scores += cooccurrence * view_weight

    tie_breaker = torch.arange(sample_count, 0, -1, dtype=torch.float32).view(1, sample_count) * 1e-9
    scores += tie_breaker
    scores.fill_diagonal_(float("-inf"))
    return torch.topk(scores, k=neighbor_count, dim=1, largest=True).indices.cpu()


def build_positive_mask(neighbors, device):
    sample_count = neighbors.shape[0]
    mask = torch.zeros((sample_count, sample_count), dtype=torch.float32, device=device)
    rows = torch.arange(sample_count, device=device).view(-1, 1).expand_as(neighbors.to(device))
    columns = neighbors.to(device)
    mask[rows.reshape(-1), columns.reshape(-1)] = 1.0
    # Treat a pair as positive if either sample selects the other among its top k_g.
    mask = torch.maximum(mask, mask.t())
    mask.fill_diagonal_(0.0)
    return mask


def run_pretrain_epoch(model, views, loader, view_count, device, optimizer):
    model.train()
    mse = torch.nn.MSELoss()
    total_loss = 0.0
    for (indices,) in loader:
        batch_views = [views[index][indices].to(device) for index in range(view_count)]
        optimizer.zero_grad()
        reconstructions, latent_features = model.reconstruct(batch_views)
        loss = torch.stack(
            [mse(batch_views[index], reconstructions[index]) for index in range(view_count)]
        ).mean()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def compute_joint_loss(model, views, device, criterion, config, hypergraphs, fused_neighbors):
    mse = torch.nn.MSELoss()
    device_views = [view.to(device) for view in views]
    reconstructions, latent, hidden, logits, assignments, projections = model(
        device_views, hypergraphs=hypergraphs
    )

    reconstruction_loss = torch.stack(
        [mse(device_views[index], reconstructions[index]) for index in range(len(views))]
    ).mean()
    positive_mask = build_positive_mask(fused_neighbors, device)
    hgc_losses = []
    alignment_losses = []
    distribution_losses = []
    for first in range(len(views)):
        for second in range(first + 1, len(views)):
            hgc_losses.append(
                criterion.hypergraph_contrastive_loss(
                    projections[first], projections[second], positive_mask, config.gamma
                )
            )
            alignment_losses.append(
                criterion.assignment_alignment_loss(
                    assignments[first], assignments[second], config.tau_q, config.normalized
                )
            )
            distribution_losses.append(
                criterion.distribution_loss(assignments[first], assignments[second])
            )

    # Average the three cross-view objectives over unordered view pairs.
    hgc_loss = torch.stack(hgc_losses).mean()
    alignment_loss = torch.stack(alignment_losses).mean()
    distribution_loss = torch.stack(distribution_losses).mean()
    return (
        config.lambda_rec * reconstruction_loss
        + config.lambda_hgc * hgc_loss
        + config.lambda_align * alignment_loss
        + config.lambda_dist * distribution_loss
    )


class GEMTrainer:
    """Fixed two-stage training procedure used for every dataset."""

    def __init__(self, config, dataset, dimensions, view_count, sample_count, class_count, device):
        self.config = config
        self.dataset = dataset
        self.dimensions = dimensions
        self.view_count = view_count
        self.sample_count = sample_count
        self.class_count = class_count
        self.device = device
        self.views, self.labels = collect_views(dataset, view_count, sample_count)
        self.pretrain_loader = build_index_loader(
            sample_count,
            min(config.pretrain_batch_size, sample_count),
            shuffle=True,
        )
        self.model = GEM(view_count, dimensions, class_count, config, device).to(device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.criterion = GEMLoss(class_count, config.tau_f).to(device)
        self.hypergraphs = None
        self.fused_neighbors = None
        self.feature_bank = None
        self.last_loss = None

    def pretrain(self):
        for epoch in range(1, self.config.pretrain_epochs + 1):
            loss = run_pretrain_epoch(
                self.model,
                self.views,
                self.pretrain_loader,
                self.view_count,
                self.device,
                self.optimizer,
            )
            if epoch == 1 or epoch % 50 == 0 or epoch == self.config.pretrain_epochs:
                print(f"Pretrain Epoch {epoch} Loss:{loss:.6f}")

    def initialize_joint_training(self):
        latent_bank = extract_latent_bank(
            self.model,
            self.views,
            self.device,
            min(self.config.pretrain_batch_size, self.sample_count),
        )
        neighbors, self.hypergraphs = build_view_hypergraphs(latent_bank, self.config, self.device)
        self.feature_bank = extract_feature_bank(self.model, self.views, self.hypergraphs, self.device)
        self.fused_neighbors = build_fused_neighbors(self.hypergraphs, self.config.k_g)
        self.model.set_hypergraphs(self.hypergraphs)

    def train_joint_epoch(self, epoch):
        self.model.train()
        self.optimizer.zero_grad()
        loss = compute_joint_loss(
            self.model,
            self.views,
            self.device,
            self.criterion,
            self.config,
            self.hypergraphs,
            self.fused_neighbors,
        )
        loss.backward()
        self.optimizer.step()
        self.last_loss = float(loss.item())

        self.feature_bank = extract_feature_bank(
            self.model, self.views, self.hypergraphs, self.device
        )
        # Refresh incidence matrices and HGC positives from the latest encoder outputs Z.
        if epoch % self.config.graph_update_interval == 0 or epoch == self.config.training_epochs:
            neighbors, self.hypergraphs = build_view_hypergraphs(
                self.feature_bank["z"], self.config, self.device
            )
            self.feature_bank = extract_feature_bank(
                self.model, self.views, self.hypergraphs, self.device
            )
            self.fused_neighbors = build_fused_neighbors(self.hypergraphs, self.config.k_g)
            self.model.set_hypergraphs(self.hypergraphs)

        if epoch == 1 or epoch % 10 == 0 or epoch == self.config.training_epochs:
            print(f"Training Epoch {epoch} Loss:{self.last_loss:.6f}")
        return self.last_loss

    def train(self):
        print(
            "training:"
            f" mode=full_batch"
            f" batch_size={self.sample_count}"
            f" pretrain_batch_size={min(self.config.pretrain_batch_size, self.sample_count)}"
        )
        self.pretrain()
        self.initialize_joint_training()
        for epoch in range(1, self.config.training_epochs + 1):
            self.train_joint_epoch(epoch)
        return self.model
