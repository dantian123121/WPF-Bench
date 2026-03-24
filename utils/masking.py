import torch


class TriangularCausalMask:
    def __init__(self, batch_size, seq_len, device="cpu"):
        mask_shape = (batch_size, 1, seq_len, seq_len)
        self._mask = torch.triu(
            torch.ones(mask_shape, dtype=torch.bool, device=device),
            diagonal=1,
        )

    @property
    def mask(self):
        return self._mask


class ProbMask:
    def __init__(self, batch_size, num_heads, seq_len, index, scores, device="cpu"):
        base_mask = torch.triu(
            torch.ones((seq_len, scores.shape[-1]), dtype=torch.bool, device=device),
            diagonal=1,
        )
        expanded_mask = base_mask.unsqueeze(0).unsqueeze(0).expand(
            batch_size, num_heads, seq_len, scores.shape[-1]
        )
        indicator = expanded_mask[
            torch.arange(batch_size, device=device)[:, None, None],
            torch.arange(num_heads, device=device)[None, :, None],
            index,
            :,
        ]
        self._mask = indicator.reshape_as(scores)

    @property
    def mask(self):
        return self._mask
