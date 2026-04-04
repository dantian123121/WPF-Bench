import numpy as np
import torch
from torch import nn
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import PatchEmbedding
# from uni2ts.eval_util.plot import plot_single
# from uni2ts.model.moirai import MoiraiForecast, MoiraiModule
# from uni2ts.model.moirai_moe import MoiraiMoEForecast, MoiraiMoEModule
# from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module

class Moirai(nn.Module):
    def __init__(self, configs, input_len: int, fea_number: int, **kwargs):
        """
        patch_len: int, patch len for patch_embedding
        stride: int, stride for patch_embedding
        """
        super().__init__()
        self.device = torch.device('cuda:{}'.format(configs.gpu))
        module = Moirai2Module.from_pretrained(
            "Salesforce/moirai-2.0-R-small",
            map_location="cpu"
        ).to(self.device)

        self.model = Moirai2Forecast(
            module=module,
            prediction_length=configs.pred_len,
            context_length=configs.seq_len,
            target_dim=fea_number,
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=0,
        )

        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

    def forecast(self, x_enc):
        # outputs = []
        # for i in range(x_enc.shape[-1]):
        #     output = self.model.predict(x_enc[...,i].cpu().numpy())
        #     output = np.mean(output, axis=1)
        #     outputs.append(torch.Tensor(output).to(x_enc.device))
        # dec_out = torch.stack(outputs, dim=-1)
        # x_enc = x_enc.to(self.device)

        B, T, C = x_enc.shape
        x_enc = x_enc.to(self.device)

        past_observed_target = torch.ones((B, T, C), device=self.device, dtype=torch.bool)
        past_is_pad = torch.zeros((B, T), device=self.device, dtype=torch.bool)

        with torch.no_grad():
            preds = self.model(
                past_target=x_enc,
                past_observed_target=past_observed_target,
                past_is_pad=past_is_pad,
            )
        return preds.mean(dim=1)

    def forward(self, x_enc):
        return self.forecast(x_enc)
