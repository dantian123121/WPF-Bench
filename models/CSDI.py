import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from layers.diff_models import diff_CSDI
import yaml

class CSDI(nn.Module):
    def __init__(self,  configs,input_len: int, fea_number: int,):
        super().__init__()
        self.device = configs.device
        self.target_dim = fea_number
        self.pred_len=configs.pred_len
        self.sample=configs.sample
        self.emb_time_dim = configs.timeemb
        self.emb_feature_dim = configs.featureemb
        self.is_unconditional = 0
        #self.target_strategy = config["model"]["target_strategy"]

        self.emb_total_dim = self.emb_time_dim + self.emb_feature_dim
        if self.is_unconditional == False:
            self.emb_total_dim += 1  # for conditional mask
        self.embed_layer = nn.Embedding(
            num_embeddings=self.target_dim, embedding_dim=self.emb_feature_dim
        )
        config_path = Path(__file__).resolve().parents[1] / "diffusion_models" / "configs" / "base.yaml"
        with config_path.open("r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        config_diff = config["diffusion"]
        config_diff["side_dim"] = self.emb_total_dim

        input_dim = 1 if self.is_unconditional == True else 2
        self.diffmodel = diff_CSDI(config_diff, input_dim)

        # parameters for diffusion models
        self.num_steps = config_diff["num_steps"]
        if config_diff["schedule"] == "quad":
            self.beta = np.linspace(
                config_diff["beta_start"] ** 0.5, config_diff["beta_end"] ** 0.5, self.num_steps
            ) ** 2
        elif config_diff["schedule"] == "linear":
            self.beta = np.linspace(
                config_diff["beta_start"], config_diff["beta_end"], self.num_steps
            )

        self.alpha_hat = 1 - self.beta
        self.alpha = np.cumprod(self.alpha_hat)
        self.alpha_torch = torch.tensor(self.alpha).float().to(self.device).unsqueeze(1).unsqueeze(1)

    def time_embedding(self, pos, d_model=128):
        pe = torch.zeros(pos.shape[0], pos.shape[1], d_model).to(self.device)
        position = pos.unsqueeze(2)
        div_term = 1 / torch.pow(
            10000.0, torch.arange(0, d_model, 2).to(self.device) / d_model
        )
        pe[:, :, 0::2] = torch.sin(position * div_term)
        pe[:, :, 1::2] = torch.cos(position * div_term)
        return pe

    def get_randmask(self, observed_mask):
        rand_for_mask = torch.rand_like(observed_mask) * observed_mask
        rand_for_mask = rand_for_mask.reshape(len(rand_for_mask), -1)
        for i in range(len(observed_mask)):
            sample_ratio = np.random.rand()  # missing ratio
            num_observed = observed_mask[i].sum().item()
            num_masked = round(num_observed * sample_ratio)
            rand_for_mask[i][rand_for_mask[i].topk(num_masked).indices] = -1
        cond_mask = (rand_for_mask > 0).reshape(observed_mask.shape).float()
        return cond_mask

    def get_hist_mask(self, observed_mask, for_pattern_mask=None):
        if for_pattern_mask is None:
            for_pattern_mask = observed_mask
        if self.target_strategy == "mix":
            rand_mask = self.get_randmask(observed_mask)

        cond_mask = observed_mask.clone()
        for i in range(len(cond_mask)):
            mask_choice = np.random.rand()
            if self.target_strategy == "mix" and mask_choice > 0.5:
                cond_mask[i] = rand_mask[i]
            else:  # draw another sample for histmask (i-1 corresponds to another sample)
                cond_mask[i] = cond_mask[i] * for_pattern_mask[i - 1]
        return cond_mask

    def get_test_pattern_mask(self, observed_mask, test_pattern_mask):
        return observed_mask * test_pattern_mask


    def get_side_info(self, observed_tp, cond_mask):
        B, K, L = cond_mask.shape

        time_embed = self.time_embedding(observed_tp, self.emb_time_dim)  # (B,L,emb)
        time_embed = time_embed.unsqueeze(2).expand(-1, -1, K, -1)
        feature_embed = self.embed_layer(
            torch.arange(self.target_dim).to(self.device)
        )  # (K,emb)
        feature_embed = feature_embed.unsqueeze(0).unsqueeze(0).expand(B, L, -1, -1)

        side_info = torch.cat([time_embed, feature_embed], dim=-1)  # (B,L,K,*)
        side_info = side_info.permute(0, 3, 2, 1)  # (B,*,K,L)

        if self.is_unconditional == False:
            side_mask = cond_mask.unsqueeze(1)  # (B,1,K,L)
            side_info = torch.cat([side_info, side_mask], dim=1)

        return side_info

    def calc_loss_valid(
        self, observed_data, cond_mask, observed_mask, side_info, is_train
    ):
        loss_sum = 0
        for t in range(self.num_steps):  # calculate loss for all t
            loss = self.calc_loss(
                observed_data, cond_mask, observed_mask, side_info, is_train, set_t=t
            )
            loss_sum += loss.detach()
        return loss_sum / self.num_steps

    def calc_loss(
        self, observed_data, cond_mask, observed_mask, side_info, is_train, info,set_t=-1
    ):
        B, K, L = observed_data.shape
        if is_train != 1:  # for validation
            t = (torch.ones(B) * set_t).long().to(self.device)
        else:
            t = torch.randint(0, self.num_steps, [B]).to(self.device)
        current_alpha = self.alpha_torch[t]  # (B,1,1)
        noise = torch.randn_like(observed_data)
        noisy_data = (current_alpha ** 0.5) * observed_data + (1.0 - current_alpha) ** 0.5 * noise

        total_input = self.set_input_to_diffmodel(noisy_data, observed_data, cond_mask)

        predicted = self.diffmodel(total_input, side_info, t)  # (B,K,L)

        target_mask = observed_mask - cond_mask
        residual = (noise - predicted) * target_mask
        num_eval = target_mask.sum(dim=(1, 2))
        loss = (residual ** 2).sum(dim=(1, 2)) / num_eval
        if info is not None:
            mask = (info == 1)
            nll = loss[mask]

        loss = nll.mean()
        if torch.isnan(loss):
                            
            # print("Warning: NaN loss detected!")
            loss = torch.tensor(0.0, device=loss.device, requires_grad=True)                                     
        return loss

    def set_input_to_diffmodel(self, noisy_data, observed_data, cond_mask):
        if self.is_unconditional == True:
            total_input = noisy_data.unsqueeze(1)  # (B,1,K,L)
        else:
            cond_obs = (cond_mask * observed_data).unsqueeze(1)
            noisy_target = ((1 - cond_mask) * noisy_data).unsqueeze(1)
            total_input = torch.cat([cond_obs, noisy_target], dim=1)  # (B,2,K,L)

        return total_input

    def impute(self, observed_data, cond_mask, side_info, n_sample):
        B, K, L = observed_data.shape

        #imputed_samples = torch.zeros(B, n_samples, K, L).to(self.device)
        observed_data=observed_data.repeat(n_sample, 1, 1, 1).reshape(-1,K,L)
        cond_mask=cond_mask.repeat(n_sample, 1, 1, 1).reshape(-1,K,L)
        side_info=side_info.repeat(n_sample, 1, 1, 1,1).reshape(-1,side_info.shape[1],side_info.shape[2],side_info.shape[3])

        # generate noisy observation for unconditional model
        if self.is_unconditional == True:
            noisy_obs = observed_data
            noisy_cond_history = []
            for t in range(self.num_steps):
                noise = torch.randn_like(noisy_obs)
                noisy_obs = (self.alpha_hat[t] ** 0.5) * noisy_obs + self.beta[t] ** 0.5 * noise
                noisy_cond_history.append(noisy_obs * cond_mask)

        current_sample = torch.randn_like(observed_data)

        for t in range(self.num_steps - 1, -1, -1):
            if self.is_unconditional == True:
                diff_input = cond_mask * noisy_cond_history[t] + (1.0 - cond_mask) * current_sample
                diff_input = diff_input.unsqueeze(1)  # (B,1,K,L)
            else:
                cond_obs = (cond_mask * observed_data).unsqueeze(1)
                noisy_target = ((1 - cond_mask) * current_sample).unsqueeze(1)
                diff_input = torch.cat([cond_obs, noisy_target], dim=1)  # (B,2,K,L)
            predicted = self.diffmodel(diff_input, side_info, torch.tensor([t]).to(self.device))

            coeff1 = 1 / self.alpha_hat[t] ** 0.5
            coeff2 = (1 - self.alpha_hat[t]) / (1 - self.alpha[t]) ** 0.5
            current_sample = coeff1 * (current_sample - coeff2 * predicted)

            if t > 0:
                noise = torch.randn_like(current_sample)
                sigma = (
                    (1.0 - self.alpha[t - 1]) / (1.0 - self.alpha[t]) * self.beta[t]
                ) ** 0.5
                current_sample += sigma * noise


        return current_sample.reshape(-1,B,K,L).transpose(0,1)

    def forward(self, inputs, projected, targets, info=None):
                                               
        combined = torch.cat([targets.unsqueeze(-1), projected], dim=-1)  # shape: (..., D1 + D2)

                                              
        result = torch.cat([inputs, combined], dim=1)  # shape: (B, C_in + C_combined, ...)

        cond_mask = torch.ones_like(result)
        observed_mask=torch.ones_like(result).transpose(1,2)
        cond_mask[:, -projected.shape[1]:, 0] = 0
        cond_mask=cond_mask.transpose(1,2)
        observed_tp = torch.arange(result.shape[1], device=result.device).unsqueeze(0).expand(result.shape[0], -1)
        observed_data=result.transpose(1,2)

        side_info = self.get_side_info(observed_tp, cond_mask)

        loss_func = self.calc_loss

        return torch.zeros(targets.shape[0], self.sample ,self.pred_len, device=self.device),loss_func(observed_data, cond_mask, observed_mask, side_info, 1,info)

    def test(self, inputs, projected):
        B, C_proj, L = projected.shape
        zeros = torch.zeros(B, C_proj, 1, device=projected.device, dtype=projected.dtype)
        combined = torch.cat([zeros, projected], dim=-1)
                                               
        #combined = torch.cat([torch.zeros_like(projected)[:,:,0:1], projected], dim=-1)  # shape: (..., D1 + D2)

                                              
        result = torch.cat([inputs, combined], dim=1)  # shape: (B, C_in + C_combined, ...)

        cond_mask = torch.ones_like(result)
        observed_mask=torch.ones_like(result).transpose(1,2)
        cond_mask[:, -projected.shape[1]:, 0] = 0
        cond_mask=cond_mask.transpose(1,2)
        observed_tp = torch.arange(result.shape[1], device=result.device).unsqueeze(0).expand(result.shape[0], -1)
        observed_data=result.transpose(1,2)

        with torch.no_grad():
            #target_mask = observed_mask - cond_mask

            side_info = self.get_side_info(observed_tp, cond_mask)

            samples = self.impute(observed_data, cond_mask, side_info, self.sample)

        return samples[:,:,0, -projected.shape[1]:],torch.tensor(0.0, requires_grad=True)
