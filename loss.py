import torch
import torch.nn as nn


class GEMLoss(nn.Module):
    """Hypergraph-guided contrast, assignment alignment, and distribution loss."""

    def __init__(self, class_count, tau_f):
        super().__init__()
        self.class_count = class_count
        self.tau_f = tau_f
        self.cosine_similarity = nn.CosineSimilarity(dim=2)
        self.cross_entropy = nn.CrossEntropyLoss(reduction="sum")

    @staticmethod
    def target_distribution(assignments):
        # Sharpen Q into P by correcting squared assignments for cluster frequency.
        weight = assignments ** 2.0 / torch.sum(assignments, 0).clamp_min(1e-9)
        return (weight.t() / torch.sum(weight, 1).clamp_min(1e-9)).t()

    @staticmethod
    def negative_mask(size):
        mask = torch.ones((size, size), dtype=torch.bool)
        mask.fill_diagonal_(False)
        half_size = size // 2
        indices = torch.arange(half_size)
        mask[indices, half_size + indices] = False
        mask[half_size + indices, indices] = False
        return mask

    def hypergraph_contrastive_loss(self, first, second, positive_mask, gamma):
        sample_count = first.shape[0]
        pair_count = 2 * sample_count
        features = torch.cat((first, second), dim=0)
        similarity = torch.matmul(features, features.t()) / self.tau_f

        paired_positive = torch.cat(
            (torch.diag(similarity, sample_count), torch.diag(similarity, -sample_count)),
            dim=0,
        ).reshape(pair_count, 1)

        positive_mask = positive_mask.to(device=first.device, dtype=similarity.dtype).clone()
        positive_mask.fill_diagonal_(0.0)
        first_positive = (
            torch.sum(similarity[:sample_count, :sample_count] * positive_mask, dim=1)
            + torch.sum(similarity[:sample_count, sample_count:] * positive_mask, dim=1)
        )
        second_positive = (
            torch.sum(similarity[sample_count:, :sample_count] * positive_mask, dim=1)
            + torch.sum(similarity[sample_count:, sample_count:] * positive_mask, dim=1)
        )
        graph_positive = torch.cat((first_positive, second_positive), dim=0).reshape(pair_count, 1)
        # Combine the cross-view counterpart and hypergraph neighbors into one logit.
        positive_samples = paired_positive + gamma * graph_positive

        mask = self.negative_mask(pair_count).to(first.device)
        graph_mask = positive_mask.bool()
        mask[:sample_count, :sample_count] &= ~graph_mask
        mask[:sample_count, sample_count:] &= ~graph_mask
        mask[sample_count:, :sample_count] &= ~graph_mask
        mask[sample_count:, sample_count:] &= ~graph_mask
        negative_samples = similarity.masked_fill(~mask, float("-inf"))

        labels = torch.zeros(pair_count, device=first.device, dtype=torch.long)
        logits = torch.cat((positive_samples, negative_samples), dim=1)
        return self.cross_entropy(logits, labels) / pair_count

    def assignment_alignment_loss(self, first, second, tau_q, normalized):
        # Contrast corresponding cluster columns of P across views.
        first = self.target_distribution(first).t()
        second = self.target_distribution(second).t()
        pair_count = 2 * self.class_count
        assignments = torch.cat((first, second), dim=0)

        if normalized:
            similarity = self.cosine_similarity(
                assignments.unsqueeze(1), assignments.unsqueeze(0)
            ) / tau_q
        else:
            similarity = torch.matmul(assignments, assignments.t()) / tau_q

        positive = torch.cat(
            (
                torch.diag(similarity, self.class_count),
                torch.diag(similarity, -self.class_count),
            ),
            dim=0,
        ).reshape(pair_count, 1)
        negative = similarity[self.negative_mask(pair_count).to(assignments.device)].reshape(
            pair_count, -1
        )
        labels = torch.zeros(pair_count, device=assignments.device, dtype=torch.long)
        return self.cross_entropy(torch.cat((positive, negative), dim=1), labels) / pair_count

    def distribution_loss(self, first, second, eps=1e-9):
        first = self.target_distribution(first)
        second = self.target_distribution(second)
        first_usage = first.sum(0).view(-1)
        first_usage = first_usage / first_usage.sum().clamp_min(eps)
        second_usage = second.sum(0).view(-1)
        second_usage = second_usage / second_usage.sum().clamp_min(eps)
        prior = torch.full_like(first_usage, 1.0 / first_usage.numel())

        # Balance cluster use within each view and match the two marginals by symmetric KL.
        first_kl = torch.sum(first_usage * torch.log((first_usage + eps) / (prior + eps)))
        second_kl = torch.sum(second_usage * torch.log((second_usage + eps) / (prior + eps)))
        divergence = 0.5 * (
            torch.sum(first_usage * torch.log((first_usage + eps) / (second_usage + eps)))
            + torch.sum(second_usage * torch.log((second_usage + eps) / (first_usage + eps)))
        )
        return 0.5 * (first_kl + second_kl) + 0.1 * divergence
