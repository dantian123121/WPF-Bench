# models.py

import torch
import torch.nn as nn
from typing import Optional
from layers.Transformer_EncDec import Decoder, DecoderLayer, Encoder, EncoderLayer, ConvLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding,DataEmbedding_wo_pos,DataEmbedding_wo_temp,DataEmbedding_wo_pos_temp
class LSTM_VIT(nn.Module):
    def __init__(self, configs, input_len: int, fea_number: int):
        super(LSTM_VIT, self).__init__()
        args=configs
        self.input_len = input_len
        self.fea_number = fea_number
        self.hidden_size = getattr(args, 'hidden_size', 64)
        self.num_layers = getattr(args, 'num_layers', 2)
        self.dropout = getattr(args, 'dropout', 0.1)
        self.pred_len = getattr(args, 'prediction_len', 24)

        self.lstm = nn.LSTM(
            input_size=fea_number,
            hidden_size=self.hidden_size,
            num_layers=1,
            batch_first=True,
            dropout= 0
        )
        self.class_token = nn.Parameter(torch.zeros(1, 1, self.hidden_size))
        self.total_length = input_len + 1

                      
                                         
                                            
        self.position_embeddings = nn.Parameter(torch.zeros(self.total_length, self.hidden_size))
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, 1, attention_dropout=configs.dropout,
                                      output_attention=0), self.hidden_size, configs.n_heads),
                    self.hidden_size,
                    self.hidden_size*2,
                    dropout=configs.dropout,
                    activation='gelu'
                ) for l in range(self.num_layers)
            ],
            norm_layer=torch.nn.LayerNorm(self.hidden_size)
        )

        self.output_layer = nn.Linear(self.hidden_size, self.pred_len)

    def forward(self, x):
        # x: (B, T, D)
        lstm_out, (hidden, _) = self.lstm(x)
        expanded_class_token = self.class_token.expand(lstm_out.shape[0], -1, -1)
        concatenated_output = torch.cat([expanded_class_token, lstm_out], dim=1)
        concatenated_output=concatenated_output+self.position_embeddings.unsqueeze(0)
        last_hidden = self.encoder(concatenated_output)[0][:,0,:]
        out = self.output_layer(last_hidden)  # (B, pred_len)
        return out