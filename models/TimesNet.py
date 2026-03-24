import torch
import torch.nn as nn
import torch.nn.functional as F
from types import SimpleNamespace
from layers.Embed import DataEmbedding_wo_pos_temp
from layers.Conv_Blocks import Inception_Block_V1


def FFT_for_Period(x, k=2):
    # x: [B, T, C]
    xf = torch.fft.rfft(x, dim=1)  # [B, T_rfft, C]
    frequency_list = torch.abs(xf).mean(0).mean(-1)  # [T_rfft]
    frequency_list[0] = 0

    k = max(1, min(int(k), int(frequency_list.shape[0])))
    _, top_list = torch.topk(frequency_list, k)  # [k]
    top_list = torch.clamp(top_list, min=1)  # avoid zero-period divide

    period = torch.div(
        torch.tensor(x.shape[1], device=top_list.device),
        top_list,
        rounding_mode='floor'
    )  # [k]
    period = torch.clamp(period, min=1).detach().cpu().tolist()
    return period, torch.abs(xf).mean(-1)[:, top_list]  # [B, k]


class TimesBlock(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.k = configs.top_k
        self.conv = nn.Sequential(
            Inception_Block_V1(configs.d_model, configs.d_ff, num_kernels=configs.num_kernels),
            nn.GELU(),
            Inception_Block_V1(configs.d_ff, configs.d_model, num_kernels=configs.num_kernels)
        )

    def forward(self, x):
        # x: [B, T, D]
        B, T, N = x.size()
        period_list, period_weight = FFT_for_Period(x, self.k)
        total_len = self.seq_len + self.pred_len

        res = []
        for period in period_list:
            if total_len % period != 0:
                length = ((total_len // period) + 1) * period
                padding = torch.zeros(B, length - total_len, N, device=x.device, dtype=x.dtype)
                out = torch.cat([x, padding], dim=1)  # [B, length, D]
            else:
                length = total_len
                out = x

            out = out.reshape(B, length // period, period, N).permute(0, 3, 1, 2).contiguous()  # [B, D, L//p, p]
            out = self.conv(out)  # [B, D, L//p, p]
            out = out.permute(0, 2, 3, 1).reshape(B, -1, N)  # [B, length, D]
            res.append(out[:, :total_len, :])  # [B, total_len, D]

        res = torch.stack(res, dim=-1)  # [B, total_len, D, k]
        period_weight = F.softmax(period_weight, dim=1).unsqueeze(1).unsqueeze(1)  # [B, 1, 1, k]
        period_weight = period_weight.repeat(1, T, N, 1)  # [B, T, D, k]
        res = torch.sum(res * period_weight, dim=-1)  # [B, T, D]
        return res + x


class TimesNet(nn.Module):
    """
    TimesNet interface adapted for this benchmark:
    __init__(configs, input_len, fea_number)
    forward(x) -> [B, pred_len]
    """

    def __init__(self, configs, input_len: int, fea_number: int):
        super().__init__()
        self.seq_len = int(input_len)
        self.pred_len = int(getattr(configs, 'prediction_len', getattr(configs, 'pred_len', 1)))

        d_model = int(getattr(configs, 'hidden_size', getattr(configs, 'd_model', 128)))
        d_ff = int(getattr(configs, 'd_ff', d_model * 2))
        e_layers = int(getattr(configs, 'num_layers', getattr(configs, 'e_layers', 2)))
        top_k = int(getattr(configs, 'top_k', 3))
                                                   
        num_kernels_raw = int(getattr(configs, 'num_kernels', 6))
        num_kernels = max(1, min(num_kernels_raw, 4))
        dropout = float(getattr(configs, 'dropout', 0.1))
        embed = getattr(configs, 'embed', 'timeF')
        freq = getattr(configs, 'freq', 'h')

        block_cfg = SimpleNamespace(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            top_k=top_k,
            d_model=d_model,
            d_ff=d_ff,
            num_kernels=num_kernels
        )

        self.model = nn.ModuleList([TimesBlock(block_cfg) for _ in range(e_layers)])
        self.enc_embedding = DataEmbedding_wo_pos_temp(fea_number, d_model, embed, freq, dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        self.predict_linear = nn.Linear(self.seq_len, self.seq_len + self.pred_len)
        self.projection = nn.Linear(d_model, 1, bias=True)

    def forward(self, x):
        # x: [B, seq_len, fea_number]
        enc_out = self.enc_embedding(x, None)  # [B, seq_len, d_model]
        enc_out = self.predict_linear(enc_out.permute(0, 2, 1)).permute(0, 2, 1)  # [B, seq_len+pred_len, d_model]

        for block in self.model:
            enc_out = self.layer_norm(block(enc_out))  # [B, seq_len+pred_len, d_model]

        dec_out = self.projection(enc_out)  # [B, seq_len+pred_len, 1]
        return dec_out[:, -self.pred_len:, 0]  # [B, pred_len]


# Backward-compatible alias for external code that imports Model
Model = TimesNet
