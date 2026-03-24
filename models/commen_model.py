# models.py

import torch
import torch.nn as nn
from typing import Optional


class MLP(nn.Module):
    def __init__(self, args, input_len: int, fea_number: int):
        super(MLP, self).__init__()
        self.input_len = input_len
        self.fea_number = fea_number
        self.hidden_size = getattr(args, 'hidden_size', 128)
        self.num_layers = getattr(args, 'num_layers', 2)
        self.dropout = getattr(args, 'dropout', 0.1)
        self.pred_len = getattr(args, 'prediction_len', 24)

                        
        self.flatten_size = self.input_len * self.fea_number

        layers = []
        in_size = self.flatten_size

        for _ in range(self.num_layers):
            layers.append(nn.Linear(in_size, self.hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(self.dropout))
            in_size = self.hidden_size

        self.mlp = nn.Sequential(*layers)

               
        self.output_layer = nn.Linear(self.hidden_size, self.pred_len)

    def forward(self, x):
        # x: (B, T, D)
        x = x.view(x.size(0), -1)  # (B, T*D)
        x = self.mlp(x)           # (B, H)
        out = self.output_layer(x)  # (B, pred_len)
        return out


class TCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout):
        super(TCNBlock, self).__init__()
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=(kernel_size - 1) * dilation,        
            dilation=dilation
        )
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        # x: (B, T, D) -> transpose to (B, D, T)
        x_transposed = x.transpose(1, 2)
        out = self.conv1(x_transposed)
        out = out[:, :, :x.size(1)]                 
        out = self.norm(out)
        out = self.relu(out)
        out = self.dropout(out)
        return out.transpose(1, 2)  # back to (B, T, D)


class TCN(nn.Module):
    def __init__(self, args, input_len: int, fea_number: int):
        super(TCN, self).__init__()
        self.input_len = input_len
        self.fea_number = fea_number
        self.hidden_size = getattr(args, 'hidden_size', 64)
        self.num_layers = getattr(args, 'num_layers', 3)
        self.dropout = getattr(args, 'dropout', 0.1)
        self.pred_len = getattr(args, 'prediction_len', 24)

                   
        self.input_projection = nn.Linear(fea_number, self.hidden_size)

                  
        self.tcn_blocks = nn.ModuleList()
        current_channels = self.hidden_size
        for i in range(self.num_layers):
            self.tcn_blocks.append(
                TCNBlock(current_channels, self.hidden_size, kernel_size=3,
                         dilation=2**i, dropout=self.dropout)
            )

                      
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.output_layer = nn.Linear(self.hidden_size, self.pred_len)

    def forward(self, x):
        # x: (B, T, D)
        x = self.input_projection(x)  # (B, T, H)

        for block in self.tcn_blocks:
            residual = x
            x = block(x)
            x = x + residual            

                        
        x = x.transpose(1, 2)  # (B, H, T)
        pooled = self.global_avg_pool(x).squeeze(-1)  # (B, H)
        out = self.output_layer(pooled)  # (B, pred_len)
        return out


class RNN(nn.Module):
    def __init__(self, args, input_len: int, fea_number: int):
        super(RNN, self).__init__()
        self.input_len = input_len
        self.fea_number = fea_number
        self.hidden_size = getattr(args, 'hidden_size', 64)
        self.num_layers = getattr(args, 'num_layers', 2)
        self.dropout = getattr(args, 'dropout', 0.1)
        self.pred_len = getattr(args, 'prediction_len', 24)

        self.rnn = nn.RNN(
            input_size=fea_number,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout if self.num_layers > 1 else 0,
            nonlinearity='tanh'
        )

        self.output_layer = nn.Linear(self.hidden_size, self.pred_len)

    def forward(self, x):
        # x: (B, T, D)
        rnn_out, hidden = self.rnn(x)  # rnn_out: (B, T, H)
        last_hidden = hidden[-1]                              
        out = self.output_layer(last_hidden)  # (B, pred_len)
        return out


import torch
import torch.nn as nn


class LSTM(nn.Module):
    def __init__(self, args, input_len: int, fea_number: int):
        super(LSTM, self).__init__()
        self.input_len = input_len
        self.fea_number = fea_number
        self.hidden_size = getattr(args, 'hidden_size', 64)
        self.num_layers = getattr(args, 'num_layers', 2)
        self.dropout_p = getattr(args, 'dropout', 0.1)
        self.pred_len = getattr(args, 'prediction_len', 24)

                                  
                                                           
                                                           
        self.lstm = nn.LSTM(
            input_size=fea_number,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout_p if self.num_layers > 1 else 0.0
        )

        self.output_layer = nn.Linear(self.hidden_size, self.pred_len)

    def forward(self, x):
        """
        x: (B, T, D)
        """
                                                      

        # lstm_out: (B, T, hidden_size)
        # (h_n, c_n): (num_layers, B, hidden_size)
        lstm_out, (h_n, c_n) = self.lstm(x)

                                       
                                                                               
        last_hidden = h_n[-1]

        out = self.output_layer(last_hidden)  # (B, pred_len)
        return out
#
# class LSTM(nn.Module):
#     """
                            
#     """
#     def __init__(self, args, input_len: int, fea_number: int):
#         super(LSTM, self).__init__()
#         self.input_len = input_len
#         self.fea_number = fea_number
#         self.hidden_size = getattr(args, 'hidden_size', 64)
#         self.num_layers = getattr(args, 'num_layers', 2)
#         self.dropout_p = getattr(args, 'dropout', 0.1)
#         self.pred_len = getattr(args, 'prediction_len', 24)
#
                                                  
#         self.lstm_cells = nn.ModuleList()
#         self.dropouts = nn.ModuleList()
#
#         for i in range(self.num_layers):
#             input_size = fea_number if i == 0 else self.hidden_size
#             self.lstm_cells.append(nn.LSTMCell(input_size, self.hidden_size))
#
                                                
#             self.dropouts.append(nn.Dropout(self.dropout_p))
#
#         self.output_layer = nn.Linear(self.hidden_size, self.pred_len)
#
#     def forward(self, x):
#         """
#         x: (B, T, D)
#         """
#         B, T, D = x.shape
#
                                                     
#         h = [torch.zeros(B, self.hidden_size, device=x.device) for _ in range(self.num_layers)]
#         c = [torch.zeros(B, self.hidden_size, device=x.device) for _ in range(self.num_layers)]
#
                  
#         for t in range(T):
#             input_t = x[:, t, :]  # (B, D)
#
#             for layer in range(self.num_layers):
#                 h[layer], c[layer] = self.lstm_cells[layer](input_t, (h[layer], c[layer]))
                                                                                     
#
                        
#         last_hidden = h[-1]  # (B, hidden_size)
#
#         out = self.output_layer(last_hidden)  # (B, pred_len)
#         return out