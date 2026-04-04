import torch
import torch.nn as nn
from layers.Pyraformer_EncDec import Encoder


class Pyraformer(nn.Module):
    """ 
    Pyraformer: Pyramidal attention to reduce complexity
    Paper link: https://openreview.net/pdf?id=0EXmFzUn5I
    """

    def __init__(self, configs, input_len: int, fea_number: int, **kwargs):
        """
        window_size: list, the downsample window size in pyramidal attention.
        inner_size: int, the size of neighbour attention
        """
        super().__init__()
        self.window_size = [2,2]
        self.seq_len = input_len
        self.enc_in = fea_number
        self.inner_size = 5
        self.pred_len = configs.pred_len
        self.d_model = configs.d_model
        self.encoder = Encoder(configs, self.window_size, self.inner_size, self.enc_in)
        self.projection = nn.Linear(
            (len(self.window_size) + 1) * self.d_model, self.pred_len * self.enc_in)


    def long_forecast(self, x_enc, x_mark_enc):
        enc_out = self.encoder(x_enc, x_mark_enc)[:, -1, :]
        dec_out = self.projection(enc_out).view(
            enc_out.size(0), self.pred_len, -1)
        return dec_out
    

    def forward(self, x_enc, x_mark_enc):
        dec_out = self.long_forecast(x_enc, x_mark_enc)
        return dec_out[:, -self.pred_len:, :]  # [B, L, D]
