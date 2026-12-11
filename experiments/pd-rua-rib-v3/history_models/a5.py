"""Risk–utility alignment on the existing HCRD classifier and risk bottleneck."""
import torch

from .a5_base import EPS, HCRDRIB


ABLATIONS = (
    'rua_rib', 'fixed_ib_uniform', 'ec_rib_csf', 'no_ib_rua', 'fixed_ib_rua',
    'shuffled_evidence_rua', 'shuffled_utility_rua', 'no_detach_rua', 'safe_fusion_rua',
)


def shuffled_within(values, group, generator):
    """Permute observations within each group while preserving its multiset."""
    random_order = torch.rand(group.shape, device=group.device, generator=generator).argsort()
    sources = random_order[group[random_order].argsort(stable=True)]
    destinations = group.argsort(stable=True)
    return torch.empty_like(values).index_copy(0, destinations, values[sources])


class RUARIB(HCRDRIB):
    fusion_epsilon = 1e-6

    def __init__(self, dims, classes, variant, width=128, latent=16):
        mode = {'no_ib_rua': 'no_ib', 'no_detach_rua': 'no_detach'}.get(variant, 'full')
        super().__init__(dims, classes, mode, width, latent)
        self.variant = variant

    def risk_context(self, entropy_value, disagreement):
        inputs = entropy_value, disagreement, self.identity.weight
        return inputs if self.mode == 'no_detach' else tuple(value.detach() for value in inputs)

    def fusion_weights(self, mask, reliability, uniform):
        weights = mask * (reliability + self.fusion_epsilon)
        alpha = weights / weights.sum(1, keepdim=True)
        if self.variant == 'fixed_ib_uniform':
            return uniform
        if self.variant == 'safe_fusion_rua':
            return (uniform + alpha) / 2
        return alpha

    def fuse(self, z, p, alpha, score):
        return super().fuse(z, p, alpha, score) | {'semantic': z}

    @torch.no_grad()
    def utility(self, result, mask, y):
        """Return signed NLL utility and its masked categorical target."""
        probabilities = result['single']
        semantic = result['semantic']
        count = mask.sum(1, keepdim=True)
        available = mask[..., None]
        sum_p = (probabilities * available).sum(1, keepdim=True)
        sum_z = (semantic * available).sum(1, keepdim=True)
        p_full = (sum_p / count[..., None] + self.classifier(sum_z / count[..., None]).softmax(-1)) / 2
        denominator = (count - 1).clamp_min(1)[..., None]
        p_without = ((sum_p - probabilities * available) / denominator +
                     self.classifier((sum_z - semantic * available) / denominator).softmax(-1)) / 2
        rows = torch.arange(len(y), device=y.device)
        signed = (p_full[rows, 0, y, None].clamp_min(EPS).log() -
                  p_without[rows, :, y].clamp_min(EPS).log())
        signed = signed.masked_fill(~(mask & (count > 1)), 0)
        target = signed.tanh().masked_fill(~mask, -torch.inf).softmax(1)
        return signed, target

    def ib_loss(self, result, targets, evidence, generator):
        terms, rates, valid_tasks = [], [], []
        for task, (pred, target, delta, kl, mask) in enumerate(zip(
                result['pred_risk'], targets, evidence, result['kl'], result['masks'])):
            if self.variant in {'fixed_ib_uniform', 'fixed_ib_rua'}:
                delta = torch.zeros_like(delta)
            elif self.variant == 'shuffled_evidence_rua':
                delta = shuffled_within(delta.flatten(), mask.flatten().long(), generator).reshape_as(delta)
            count = mask.sum()
            active = count > 0
            valid_tasks.append(active)
            weight = 1 + delta
            error = ((pred - target) / (2 if task == 1 else 1)).square()
            terms.append((mask * (kl / weight + weight * error)).sum() / count.clamp_min(1))
            rates.append((mask * kl).sum() / count.clamp_min(1))
        count = torch.stack(valid_tasks).sum().clamp_min(1)
        return torch.stack(terms).sum() / count, torch.stack(rates).sum() / count

    def alignment_loss(self, result, mask, y, generator):
        _, target = self.utility(result, mask, y)
        if self.variant == 'shuffled_utility_rua':
            bits = 2 ** torch.arange(mask.shape[1], device=mask.device)
            target = shuffled_within(target, (mask * bits).sum(1), generator)
        active = mask.sum(1) > 1
        loss = alignment_kl(target, result['alpha'])
        return (loss * active).sum() / active.sum().clamp_min(1)


def alignment_kl(target, predicted):
    return (target * (target.clamp_min(EPS).log() - predicted.clamp_min(EPS).log())).sum(1)
