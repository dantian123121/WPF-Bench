import torch
import torch.nn as nn
from layers import ns_Transformer
from diffusion_models import diffuMTS
import numpy as np
from diffusion_models.diffusion_utils import *


def log_normal(x, mu, var):
    """Logarithm of normal distribution with mean=mu and variance=var
       log(x|μ, σ^2) = loss = -0.5 * Σ log(2π) + log(σ^2) + ((x - μ)/σ)^2

    Args:
       x: (array) corresponding array containing the input
       mu: (array) corresponding array containing the mean
       var: (array) corresponding array containing the variance

    Returns:
       output: (array/float) depending on average parameters the result will be the mean
                            of all the sample losses or an array with the losses per sample
    """
    eps = 1e-8
    if eps > 0.0:
        var = var + eps
    # return -0.5 * torch.sum(
    #     np.log(2.0 * np.pi) + torch.log(var) + torch.pow(x - mu, 2) / var)
    return 0.5 * torch.mean(
        np.log(2.0 * np.pi) + torch.log(var) + torch.pow(x - mu, 2) / var,dim=[1, 2])

class TMDM(nn.Module):

    def __init__(self, configs,input_len: int, fea_number: int,):
        super(TMDM, self).__init__()
        self.args = configs
        self.model = diffuMTS.Model(configs,configs.device).float()
        self.num_timesteps=configs.num_timesteps
        self.cond_pred_model = ns_Transformer.Model(configs).float()
        self.device = configs.device
        self.label_len=configs.label_len
        self.pred_len=configs.pred_len
        self.sample=configs.sample
    def test(self, inputs, projected):
        _, y_0_hat_batch, _, z_sample = self.cond_pred_model(inputs,projected)

        repeat_n = int(
            self.sample)
        y_0_hat_tile = y_0_hat_batch.repeat(repeat_n, 1, 1, 1)
        y_0_hat_tile = y_0_hat_tile.transpose(0, 1).flatten(0, 1).to(self.device)
        y_T_mean_tile = y_0_hat_tile
        # x_tile = inputs.repeat(repeat_n, 1, 1, 1)
        # x_tile = x_tile.transpose(0, 1).flatten(0, 1).to(self.device)
        #
        # x_mark_tile = batch_x_mark.repeat(repeat_n, 1, 1, 1)
        # x_mark_tile = x_mark_tile.transpose(0, 1).flatten(0, 1).to(self.device)

        y_tile_seq = p_sample_loop(self.model, None, None, y_0_hat_tile, y_T_mean_tile,
                                           self.model.num_timesteps,
                                           self.model.alphas, self.model.one_minus_alphas_bar_sqrt)

        return y_tile_seq[-1].reshape(inputs.shape[0],self.sample,-1)[:,:,-self.pred_len:],torch.tensor([0.0], requires_grad=True)

    def forward(self, inputs, projected, targets, info=None):
        batch_y=torch.cat([inputs[:, -self.label_len:, 0], targets], dim=1).unsqueeze(-1)
        n = inputs.size(0)
        t = torch.randint(
            low=0, high=self.num_timesteps, size=(n // 2 + 1,)
        ).to(self.device)
        t = torch.cat([t, self.num_timesteps - 1 - t], dim=0)[:n]

        _, y_0_hat_batch, KL_loss, z_sample = self.cond_pred_model(inputs,projected)

        loss_vae = log_normal(batch_y, y_0_hat_batch, torch.from_numpy(np.array(1)))

        loss_vae_all = loss_vae + self.args.k_z * KL_loss
        # y_0_hat_batch = z_sample

        y_T_mean = y_0_hat_batch
        e = torch.randn_like(batch_y).to(self.device)

        y_t_batch = q_sample(batch_y, y_T_mean, self.model.alphas_bar_sqrt,
                             self.model.one_minus_alphas_bar_sqrt, t, noise=e)

        output = self.model(None, None, batch_y, y_t_batch, y_0_hat_batch, t)

        # loss = (e[:, -self.args.pred_len:, :] - output[:, -self.args.pred_len:, :]).square().mean()
        loss = (e - output).square().mean( dim=[1, 2]) + self.args.k_cond * loss_vae_all

        if info is not None:
            mask = (info == 1)
            nll = loss[mask]

        loss = nll.mean()

        return torch.zeros(targets.shape[0], self.sample ,self.pred_len, device=self.device),loss
