import torch
import torch.nn as nn
from torch.nn.functional import normalize


AE_HIDDEN_DIMS = (500, 500, 2000)


class Encoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        layers = []
        for in_dim, out_dim in zip([input_dim] + list(AE_HIDDEN_DIMS[:-1]), AE_HIDDEN_DIMS):
            layers.extend([nn.Linear(in_dim, out_dim), nn.ReLU()])
        layers.append(nn.Linear(AE_HIDDEN_DIMS[-1], latent_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.layers(inputs)


class Decoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        hidden_dims = list(reversed(AE_HIDDEN_DIMS))
        layers = []
        for in_dim, out_dim in zip([latent_dim] + hidden_dims[:-1], hidden_dims):
            layers.extend([nn.Linear(in_dim, out_dim), nn.ReLU()])
        layers.append(nn.Linear(hidden_dims[-1], input_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.layers(inputs)


class HypergraphConvolution(nn.Module):
    def __init__(self, input_dim, output_dim, dropout=0.2, activation=True):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.activation = activation
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def propagate(features, incidence):
        incidence = incidence.coalesce()
        node_ids = incidence.indices()[0]
        edge_ids = incidence.indices()[1]
        values = incidence.values()
        node_count, edge_count = incidence.shape

        node_degree = torch.zeros(node_count, device=features.device, dtype=features.dtype)
        edge_degree = torch.zeros(edge_count, device=features.device, dtype=features.dtype)
        node_degree.scatter_add_(0, node_ids, values.to(features.dtype))
        edge_degree.scatter_add_(0, edge_ids, values.to(features.dtype))

        # Apply degree-normalized node-to-hyperedge and hyperedge-to-node propagation.
        node_scale = node_degree.clamp_min(1.0).rsqrt()
        normalized_features = features * node_scale.unsqueeze(1)
        edge_features = torch.sparse.mm(incidence.transpose(0, 1), normalized_features)
        edge_features = edge_features / edge_degree.clamp_min(1.0).unsqueeze(1)
        output = torch.sparse.mm(incidence, edge_features)
        return output * node_scale.unsqueeze(1)

    def forward(self, features, incidence):
        output = self.propagate(self.linear(features), incidence)
        if self.activation:
            output = self.relu(output)
        return self.dropout(output)


class SharedHGNN(nn.Module):
    """HGNN parameters are shared by all views."""

    def __init__(self, input_dim, output_dim, layer_count=2, dropout=0.2, activation=True):
        super().__init__()
        layers = [HypergraphConvolution(input_dim, output_dim, dropout, activation)]
        for layer_index in range(1, layer_count):
            layers.append(HypergraphConvolution(output_dim, output_dim, dropout, activation))
        self.layers = nn.ModuleList(layers)

    @staticmethod
    def build_incidence(features, neighbor_count):
        sample_count = features.shape[0]
        if sample_count == 0:
            indices = torch.empty((2, 0), dtype=torch.long, device=features.device)
            values = torch.empty((0,), dtype=features.dtype, device=features.device)
            return torch.sparse_coo_tensor(indices, values, (0, 0)).coalesce()
        if sample_count == 1:
            indices = torch.zeros((2, 1), dtype=torch.long, device=features.device)
            values = torch.ones(1, dtype=features.dtype, device=features.device)
            return torch.sparse_coo_tensor(indices, values, (1, 1)).coalesce()

        neighbor_count = min(max(1, int(neighbor_count)), sample_count - 1)
        with torch.no_grad():
            normalized = normalize(features.detach(), dim=1)
            distances = torch.cdist(normalized, normalized, p=2)
            distances.fill_diagonal_(float("inf"))
            neighbors = torch.topk(distances, k=neighbor_count, dim=1, largest=False).indices
            centers = torch.arange(sample_count, device=features.device).view(-1, 1)
            nodes = torch.cat([centers, neighbors], dim=1)
            edge_ids = centers.expand_as(nodes).reshape(-1)
            node_ids = nodes.reshape(-1)
            indices = torch.stack([node_ids, edge_ids])
            values = torch.ones(node_ids.numel(), dtype=features.dtype, device=features.device)
        return torch.sparse_coo_tensor(indices, values, (sample_count, sample_count)).coalesce()

    def forward(self, features, neighbor_count, incidence=None):
        if incidence is None:
            incidence = self.build_incidence(features, neighbor_count)
        output = features
        for layer in self.layers:
            output = layer(output, incidence)
        return output


def build_cluster_head(input_dim, hidden_dim, class_count):
    if hidden_dim <= 0:
        return nn.Linear(input_dim, class_count)
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(0.0),
        nn.Linear(hidden_dim, class_count),
    )


class GEM(nn.Module):
    """View-specific autoencoders with shared backbone and projection HGNNs."""

    def __init__(self, view_count, input_dims, class_count, config, device):
        super().__init__()
        self.view_count = view_count
        self.class_count = class_count
        self.k_h = config.k_h
        self.global_hypergraphs = None

        # Each view reconstructs its own input from Z. The HGNN and heads share weights.
        self.encoders = nn.ModuleList(
            [Encoder(input_dims[index], config.latent_dim).to(device) for index in range(view_count)]
        )
        self.decoders = nn.ModuleList(
            [Decoder(input_dims[index], config.latent_dim).to(device) for index in range(view_count)]
        )
        self.backbone = SharedHGNN(
            config.latent_dim,
            config.hidden_dim,
            layer_count=config.hgnn_layers,
            dropout=config.hgnn_dropout,
        )
        self.cluster_head = build_cluster_head(
            config.hidden_dim,
            config.cluster_hidden_dim,
            class_count,
        )
        self.projection = SharedHGNN(
            config.hidden_dim,
            config.projection_dim,
            layer_count=1,
            dropout=0.0,
            activation=False,
        )

    def set_hypergraphs(self, hypergraphs):
        self.global_hypergraphs = hypergraphs

    def reconstruct(self, views):
        latent_features = []
        reconstructions = []
        for index in range(self.view_count):
            latent = self.encoders[index](views[index])
            latent_features.append(latent)
            reconstructions.append(self.decoders[index](latent))
        return reconstructions, latent_features

    def resolve_hypergraphs(self, views, hypergraphs):
        if hypergraphs is not None:
            return hypergraphs
        if self.global_hypergraphs is None:
            return [None] * self.view_count
        if views[0].shape[0] != self.global_hypergraphs[0].shape[0]:
            return [None] * self.view_count
        return self.global_hypergraphs

    def forward(self, views, hypergraphs=None):
        reconstructions = []
        latent_features = []
        hidden_features = []
        logits = []
        assignments = []
        projected_features = []
        hypergraphs = self.resolve_hypergraphs(views, hypergraphs)

        for index in range(self.view_count):
            latent = self.encoders[index](views[index])
            # Backbone output R feeds both the assignment head Q and the HGC projector F.
            hidden = self.backbone(latent, self.k_h, hypergraphs[index])
            logit = self.cluster_head(hidden)
            assignment = torch.softmax(logit, dim=1)
            projected = normalize(self.projection(hidden, self.k_h, hypergraphs[index]), dim=1)
            reconstruction = self.decoders[index](latent)
            reconstructions.append(reconstruction)
            latent_features.append(latent)
            hidden_features.append(hidden)
            logits.append(logit)
            assignments.append(assignment)
            projected_features.append(projected)

        return (
            reconstructions,
            latent_features,
            hidden_features,
            logits,
            assignments,
            projected_features,
        )
