"""Output-saliency, channel-KL, and directional scores for EXL2 candidates."""

import torch
import torch.nn.functional as F


def components(reference, quantized, alpha=1.5, temperature=10.0):
    ref, test = reference.float(), quantized.float()
    saliency = (ref.abs() + 1e-6).pow(alpha)
    saliency = saliency / saliency.mean()
    error = ((test - ref).square() * saliency).mean()
    relative = error / (ref.square().mean() + 1e-6)
    kl = F.kl_div(
        F.log_softmax(test / temperature, dim=-1),
        F.softmax(ref / temperature, dim=-1),
        reduction="batchmean",
    )
    cosine = F.cosine_similarity(test, ref, dim=-1).mean()
    return torch.stack(((-relative).exp(), (-kl).exp(), (cosine + 1) / 2))


def hybrid_score(reference, quantized, settings):
    values = components(reference, quantized, settings["opq_alpha"], settings["opq_temperature"])
    return values @ values.new_tensor(settings["opq_weights"])
