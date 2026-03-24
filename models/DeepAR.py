

import torch
import torch.nn as nn
from torch.distributions.normal import Normal


class DeepAR(nn.Module):
    def __init__(self, args, input_len: int, fea_number: int):
        super(DeepAR, self).__init__()
        self.input_size = fea_number
        self.hidden_size = args.hidden_size
        self.num_layers = args.num_layers
        self.predict_steps = args.prediction_len
        self.dropout = getattr(args, 'dropout', 0.2)
        self.device = args.device
        self.sample = args.sample

                 
        self.lstm = nn.LSTM(input_size=self.input_size,
                            hidden_size=self.hidden_size,
                            num_layers=self.num_layers,
                            dropout=self.dropout if self.num_layers > 1 else 0,
                            batch_first=True)

                                              
        self.fc_mu = nn.Linear(self.hidden_size*self.num_layers, 1)
        self.fc_sigma = nn.Linear(self.hidden_size*self.num_layers, 1)
        self.softplus = nn.Softplus()

    def forward(self, inputs, projected, targets, info=None):
        batch_size = inputs.size(0)
        hist_len = inputs.size(1)
        pred_len = projected.size(1)
        #return torch.zeros(batch_size, self.sample, pred_len, device=self.device) ,torch.tensor([0.0], requires_grad=True)
                                            
                                           
        power = inputs[:, :, 0:1]
        shifted_power = torch.zeros_like(power)
        shifted_power[:, 1:, :] = power[:, :-1, :]
        x_hist = torch.cat([shifted_power, inputs[:, :, 1:]], dim=-1)  # [B, hist_len, 7]

                 
        out, (hidden, cell) = self.lstm(x_hist)
        prev_power = inputs[:, -1, 0]
        nll_list = []
        for t in range(pred_len):
                                           
            cur_x = torch.cat([
                prev_power.unsqueeze(-1),  # [B,1]
                projected[:, t, :]  # [B,6]
            ], dim=-1).unsqueeze(1)  # → [B, 1, 7]

                       
            out, (hidden, cell) = self.lstm(cur_x, (hidden, cell))

                    
            mu_t = self.fc_mu(hidden.transpose(0,1).reshape(hidden.shape[1],-1)).squeeze(-1)  # [B]
            sigma_t = self.softplus(self.fc_sigma(hidden.transpose(0,1).reshape(hidden.shape[1],-1))).squeeze(-1)  # [B]

                       
            distribution = Normal(mu_t, sigma_t)
            nll_t = -distribution.log_prob(targets[:, t])  # [B]
            nll_list.append(nll_t)
            prev_power=targets[:, t]

        nll =  torch.stack(nll_list,dim=-1)
        if info is not None:
            mask = (info == 1)
            nll = nll[mask]

        loss = nll.mean()

        return torch.zeros(batch_size, pred_len,19 , device=self.device),loss

    def test(self, inputs, projected):
        batch_size = inputs.size(0)
        hist_len = inputs.size(1)
        pred_len = projected.size(1)

                
        hidden = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=self.device)
        cell = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=self.device)

                          
        zeros_power = torch.zeros(batch_size, pred_len, 1, device=self.device)
        projected = torch.cat([zeros_power, projected], dim=-1)
        full_seq = torch.cat([inputs, projected], dim=1)

                        
        power = full_seq[:, :, 0:1]
        shifted_power = torch.zeros_like(power)
        shifted_power[:, 1:, :] = power[:, :-1, :]
        x = torch.cat([shifted_power, full_seq[:, :, 1:]], dim=-1)

                     
        out, (hidden, cell) = self.lstm(x[:, :hist_len, :], (hidden, cell))

                   
        #samples = torch.zeros(batch_size, pred_len, self.sample, device=self.device)
        last_input = x[:, hist_len, :].unsqueeze(1)            

        quantiles = torch.arange(0.05, 1.0, 0.05, device=last_input.device)  # [19]

        decoder_hidden = hidden
        decoder_cell = cell
        decoder_input = last_input.clone()

                           
        mus = []
        sigmas = []

        for t in range(pred_len):
            out, (decoder_hidden, decoder_cell) = self.lstm(decoder_input, (decoder_hidden, decoder_cell))
            mu = self.fc_mu(decoder_hidden.transpose(0, 1).reshape(decoder_hidden.shape[1], -1)).squeeze(-1)  # [B]
            sigma = self.softplus(
                self.fc_sigma(decoder_hidden.transpose(0, 1).reshape(decoder_hidden.shape[1], -1))).squeeze(-1)

            mus.append(mu)
            sigmas.append(sigma)

                                                   
            if t < pred_len - 1:
                next_input = torch.cat([mu.unsqueeze(-1).unsqueeze(-1), projected[:, t:t + 1, 1:]], dim=-1)
                decoder_input = next_input

                            
        mus = torch.stack(mus, dim=1)  # [B, pred_len]
        sigmas = torch.stack(sigmas, dim=1)  # [B, pred_len]

                                    
        mus = mus.unsqueeze(-1)  # [B, pred_len, 1]
        sigmas = sigmas.unsqueeze(-1)  # [B, pred_len, 1]

                          
        quantiles = quantiles.view(1, 1, -1)

                    
        dist = Normal(mus, sigmas)                                
        quantile_preds = dist.icdf(quantiles)  # [B, pred_len, 19]


        return quantile_preds,torch.tensor([0.0], requires_grad=True)
