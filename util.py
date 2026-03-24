
import torch
import torch.nn as nn
import time
import numpy as np
import config


class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0, ):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.delta = delta

    def __call__(self, val_loss, model):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score

        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score

            self.counter = 0




def masked_mae_loss(predictions, targets, mask):
    per_sample_mae = (predictions - targets).abs()  # shape: (batch_size, ...)

                                         
    if per_sample_mae.dim() > 1:
        per_sample_mae = per_sample_mae.mean(
            dim=list(range(1, per_sample_mae.dim())))                                   

                            
    masked_mae = per_sample_mae * mask

                                   
    loss = masked_mae.sum() / (mask.sum() + 1e-8)

    return loss

def masked_mse_loss(predictions, targets, mask):
    per_sample_loss = (predictions - targets) ** 2  # shape: (batch_size, ...)

                               
    if per_sample_loss.dim() > 1:
        per_sample_loss = per_sample_loss.mean(dim=list(range(1, per_sample_loss.dim())))

                      
    masked_loss = per_sample_loss * mask                        

                         
    loss = masked_loss.sum() / (mask.sum() + 1e-8)         

    return loss

def quantile_loss_with_mask(preds, target, mask, quantiles=None):
    if quantiles is None:
        quantiles = np.arange(0.05, 1.0, 0.05)
    target = target.unsqueeze(-1)                     # (b, t, 1)
    quantiles = torch.tensor(quantiles, device=preds.device, dtype=preds.dtype)
    quantiles = quantiles.view(1, 1, -1)              # (1, 1, n_qua)

    diff = target - preds                             # (b, t, n_qua)
    loss_per_point = torch.max(quantiles * diff, (quantiles - 1) * diff)  # (b, t, n_qua)

                                                     
    mask_expanded = mask.unsqueeze(-1).unsqueeze(-1)  # (b, 1, 1)

                          
    masked_loss = loss_per_point * mask_expanded      # (b, t, n_qua)

                     
    num_valid_samples = mask.sum()
    if num_valid_samples == 0:
        return torch.tensor(0.0, device=preds.device, requires_grad=True)

                              
                           
    total_valid_elements = num_valid_samples * target.size(1) * len(quantiles)
    loss = masked_loss.sum() / total_valid_elements

    return loss

def get_loss_function(loss):
    """Returns the loss function for training."""
    if loss == 'MAE':
        return masked_mae_loss
    elif loss == 'MSE':
        return masked_mse_loss
    elif loss == 'MQL':
        return quantile_loss_with_mask

def calc_denominator(target, eval_points):
    return torch.sum(torch.abs( eval_points))

def quantile_loss(target, forecast, q: float, eval_points) -> float:
    return 2 * torch.sum(
        torch.abs((forecast - target) * eval_points * ((target <= forecast) * 1.0 - q))
    )

def calc_quantile_CRPS(target, forecast, eval_points,sample=0):

    quantiles = np.arange(0.05, 1.0, 0.05)
    denom = calc_denominator(target, eval_points)
    CRPS = 0
    for i in range(len(quantiles)):
        # q_pred = []
        # for j in range(len(forecast)):
        #     q_pred.append(torch.quantile(forecast[j : j + 1], quantiles[i], dim=1))
        # q_pred = torch.cat(q_pred, 0)
        if sample:
            q_pred=torch.quantile(forecast, quantiles[i], dim=1)
        else:
            q_pred=forecast[:,:,i]
        q_loss = quantile_loss(target, q_pred, quantiles[i], eval_points)
        CRPS += q_loss / denom
    return CRPS.item() / len(quantiles)

# def calc_quantile_CRPS_sum(target, forecast, eval_points):
#
#     eval_points = eval_points.mean(-1)
#     target = target.sum(-1)
#
#     quantiles = np.arange(0.05, 1.0, 0.05)
#     denom = calc_denominator(target, eval_points)
#     CRPS = 0
#     for i in range(len(quantiles)):
#         q_pred = torch.quantile(forecast.sum(-1),quantiles[i],dim=1)
#         q_loss = quantile_loss(target, q_pred, quantiles[i], eval_points)
#         CRPS += q_loss / denom
#     return CRPS.item() / len(quantiles)

def IS(target,predict,ratio=90,sample=0):
    target=target.cpu().numpy()
    predict=predict.cpu().numpy()
    if sample:
        low=np.percentile(predict,(100-ratio)/2,axis=1)
        high=np.percentile(predict,ratio+(100-ratio)/2,axis=1)
    else:
        # ratio: int, e.g., 90
        margin = (100 - ratio) // 10  # 90→1, 80→2, 70→3, ...
        low_idx = margin - 1  # 90→0, 80→1, 70→2
        high_idx = -(margin)  # 90→-1, 80→-2, 70→-3
        low=predict[:,:,low_idx]
        high=predict[:,:,high_idx]
    interal_loss=high-low
    low_loss=np.maximum(low-target,0)
    high_loss=np.maximum(target-high,0)
    loss=interal_loss+(low_loss+high_loss)*2/(1-ratio/100)

    return loss.mean()

def compute_QICE(all_true_y, all_generated_y,n_bins=10, verbose=False,sample=0):

    all_true_y=all_true_y.cpu().numpy()
    all_generated_y=all_generated_y.cpu().numpy()
    quantile_list = np.arange(n_bins + 1) * (100 / n_bins)
    if sample:
        all_generated_y = all_generated_y.transpose(0, 2, 1)
        #all_true_y = all_true_y
        y_pred_quantiles = np.percentile(all_generated_y, q=quantile_list, axis=-1).transpose( 1, 2,0)
    else:
        y_pred_quantiles = np.concatenate([all_generated_y[..., :1]-1, all_generated_y,  all_generated_y[..., -1:]+1], axis=-1)
    quantile_membership_array = ((all_true_y[..., None] - y_pred_quantiles) > 0).astype(int)
    y_true_quantile_membership = quantile_membership_array.sum(axis=-1)
    y_true_quantile_bin_count = np.array([
        (y_true_quantile_membership == v).sum()
        for v in range(n_bins + 2)
    ])
    if verbose:
        y_true_below_0, y_true_above_100 = y_true_quantile_bin_count[0], y_true_quantile_bin_count[-1]
        print(f"We have {y_true_below_0} true y smaller than min of generated y, "
              f"and {y_true_above_100} greater than max of generated y.")
    y_true_quantile_bin_count[1] += y_true_quantile_bin_count[0]
    y_true_quantile_bin_count[-2] += y_true_quantile_bin_count[-1]
    y_true_quantile_bin_count_ = y_true_quantile_bin_count[1:-1]
    total_samples = all_true_y.shape[0]
    y_true_ratio_by_bin = y_true_quantile_bin_count_ / (all_true_y.shape[0]*all_true_y.shape[1])
    assert np.abs(np.sum(y_true_ratio_by_bin) - 1) < 1e-10, "Sum of quantile coverage ratios shall be 1!"
    qice_coverage_ratio = np.absolute(np.ones(n_bins) / n_bins - y_true_ratio_by_bin).mean()

    return qice_coverage_ratio

def calculate_metrics_global(preds, targets,is_poss,sample=0):
                                      
    if is_poss==0:              
        preds = preds.flatten()
        targets = targets.flatten()

        # MAE, MSE
        mae = np.mean(np.abs(preds - targets))
        mse = np.mean((preds - targets) ** 2)

        # SMAPE (%)
        epsilon = 1e-8        
        smape = 2.0 * np.mean(
            np.abs(preds - targets) / (np.abs(preds) + np.abs(targets) + epsilon)
        ) * 100.0         

        # R2
        ss_res = np.sum((targets - preds) ** 2)
        ss_tot = np.sum((targets - np.mean(targets)) ** 2)
        if ss_tot == 0:
            r2 = 1.0 if ss_res == 0 else 0.0
        else:
            r2 = 1 - (ss_res / ss_tot)

        return mae, mse, smape, r2
    else:
        if isinstance(preds, np.ndarray):
            preds = torch.from_numpy(preds)
        if isinstance(targets, np.ndarray):
            targets = torch.from_numpy(targets)
        quantiles = np.arange(0.05, 1.0, 0.05)
        if sample:
            all_q = torch.quantile(preds, torch.tensor(quantiles, dtype=preds.dtype, device=preds.device), dim=1).permute(1,2,0)
        else:
            all_q = preds
        ones_tensor = torch.ones_like(targets)
        CRPS=calc_quantile_CRPS(targets, all_q, ones_tensor,0)
        if config.QICE_bin == 10:
            odd_indices = torch.arange(1, 18, 2)  # [1,3,...,17]
            QICE = compute_QICE(targets, all_q[..., odd_indices], n_bins=config.QICE_bin, sample=0)
        else:
            QICE=compute_QICE(targets, all_q, n_bins=config.QICE_bin,sample=0)
        IS90=IS(targets,all_q,ratio=config.QICP,sample=0)
                                                           
                                               
        median_idx = 9
        y_pred_median = all_q[:, :, median_idx]  # (B, T)

                   
        mae = torch.mean(torch.abs(y_pred_median - targets)).item()
        mse = torch.mean((y_pred_median - targets) ** 2).item()

        target_coverage = config.QICP/100.0
        quantiles_tensor = torch.tensor(quantiles, device=preds.device, dtype=preds.dtype)
        lower_target = (1.0 - target_coverage) / 2.0
        upper_target = 1.0 - lower_target

        lower_idx = torch.argmin(torch.abs(quantiles_tensor - lower_target)).item()
        upper_idx = torch.argmin(torch.abs(quantiles_tensor - upper_target)).item()

        y_lower = all_q[:, :, lower_idx]
        y_upper = all_q[:, :, upper_idx]

        coverage = (targets >= y_lower) & (targets <= y_upper)
        qicp = coverage.float().mean().item()
        return CRPS,QICE,IS90,mae,mse,qicp


