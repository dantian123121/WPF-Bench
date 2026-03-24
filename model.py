import numpy as np
import torch
import torch.nn as nn
from typing import Optional
import models
import config
from layers.StandardNorm import Normalize
class ModelFramework(nn.Module):
    def __init__(self,
                 forecasting_model,                                   
                 f_strategy: str,
                 h_strategy:int,
                 base_feature_size: int,
                 num_climate_features: int,
                 pred_len: int,
                 hist_len: int,
                 max_nwp_points: int,
                 args,
    ):
        super().__init__()

        self.f_strategy = f_strategy
        self.h_strategy = h_strategy
        self.base_feature_size = base_feature_size
        self.pred_len = pred_len
        self.hist_len = hist_len
        self.num_climate_features = num_climate_features                       
        self.max_nwp_points=max_nwp_points
        self.forecasting_model=forecasting_model
        self.loss=args.loss
        #====================
                              
        # ===================
        if args.cut_hist_len>0:
            self.hist_len=args.cut_hist_len

        if f_strategy == 'feature_concat':


            self.projector = nn.Linear(self.max_nwp_points, self.hist_len)
            self.input_len = self.hist_len
            self.fea_number=self.num_climate_features+self.base_feature_size

        elif f_strategy == 'time_concat':
            self.projector = nn.Linear(self.max_nwp_points, self.pred_len)
            self.input_len = self.hist_len+self.pred_len
            self.fea_number=self.base_feature_size
        elif f_strategy == 'none':
                    
            self.input_len = self.hist_len
            self.fea_number=self.base_feature_size
        else:
            raise ValueError(f"Unsupported strategy: {f_strategy}")
        self.normalize_layer =  Normalize(1, affine=args.affine, non_norm=args.non_norm)
        self.forecasting_m = forecasting_model
        if forecasting_model == 'MEAN' or forecasting_model == 'Naive':
            return
        if forecasting_model == 'Transformer':
            args.enc_in=self.base_feature_size
            args.dec_in=self.num_climate_features
            self.projector = nn.Linear(self.max_nwp_points, self.pred_len)
            args.pred_len=self.pred_len
        elif forecasting_model == 'PatchTST_GRU':
            args.enc_in=self.base_feature_size
            args.dec_in=self.num_climate_features
            self.input_len = self.max_nwp_points
        elif forecasting_model == 'DeepAR':
            self.projector = nn.Linear(self.max_nwp_points, self.pred_len)
            self.fea_number=self.base_feature_size
        elif forecasting_model == 'TMDM':
            self.projector = nn.Linear(self.max_nwp_points, self.pred_len)
            self.fea_number=self.base_feature_size
            args.enc_in=self.base_feature_size
            args.dec_in=self.base_feature_size
        elif forecasting_model == 'CSDI':
            self.projector = nn.Linear(self.max_nwp_points, self.pred_len)
            self.fea_number=self.base_feature_size
            args.enc_in=self.base_feature_size
            args.dec_in=self.base_feature_size
        else:
            args.seq_len=self.input_len
        if args.loss=='MQL':
            args.pred_len=self.pred_len*(config.MQL_bin-1)
            args.prediction_len=self.pred_len*(config.MQL_bin-1)
        if hasattr(models, forecasting_model):
            ModelClass = getattr(models, forecasting_model)
            self.forecasting_model = ModelClass(args,self.input_len,self.fea_number)
        else:
            raise ValueError(f"Model '{forecasting_model}' not found in models package.")
        args.seq_len=args.history_len
        args.pred_len = self.pred_len
        args.prediction_len = self.pred_len

    def forward(self, inputs,targets=None,pr_lo=0,info=None,is_training=True):
        inputs[0]=inputs[0][:,-self.hist_len:,:]

        if self.forecasting_m == 'MEAN':
            hist_mean = inputs[0][:, :, 0].mean(dim=1)  # (B,)
            prediction = hist_mean.unsqueeze(1).repeat(1, self.pred_len)
            return prediction
        if self.forecasting_m == 'Naive':
            hist_mean = inputs[0][:, -1, 0]   # (B,)
            prediction = hist_mean.unsqueeze(1).repeat(1, self.pred_len)
            return prediction
        if pr_lo==1:
            projected= self.projector(inputs[1].transpose(1, 2))  # (B,  D-1,P_len)
            projected = projected.transpose(1, 2)
            if is_training:
                prediction,loss = self.forecasting_model(inputs[0], projected,targets,info)
            else:
                prediction,loss = self.forecasting_model.test(inputs[0], projected)

            return prediction,loss


        hist_input = inputs[0]  # (B, H_len, D)
        hist_input[:, :, 0:1] = self.normalize_layer(hist_input[:, :, 0:1], 'norm')
        # ================================
                                    
        # ================================
        if self.forecasting_m == 'Transformer':
            projected= self.projector(inputs[1].transpose(1, 2))  # (B,  D-1,P_len)
            projected = projected.transpose(1, 2)
            prediction = self.forecasting_model(hist_input, projected)
        elif self.forecasting_m == 'PatchTST_GRU':
            prediction = self.forecasting_model(hist_input, inputs[1])
        elif self.f_strategy == 'none':
            if self.h_strategy:
                final_input = hist_input
            else:
                final_input = hist_input[:, :, 0:1]

        elif self.f_strategy == 'feature_concat':
            future_input = inputs[1]  # (B, P_len, F)
            B, H_len, D = hist_input.shape


            projected = self.projector(future_input.transpose(1, 2))  # (B, D-1, H_len)
            projected = projected.transpose(1, 2)  # (B, H_len, D-1)
            if self.h_strategy:
                final_input = torch.cat([hist_input, projected], dim=2)  # (B, H_len, D + D-1)
            else:
                final_input = torch.cat([hist_input[:,:,0:1], projected], dim=2)

        elif self.f_strategy == 'time_concat':
            future_input = inputs[1]
            projected = self.projector(future_input.transpose(1, 2))  # (B,  D-1,P_len)
            projected = projected.transpose(1, 2)
            batch_size, P_len, _ = projected.shape
            neg_ones = torch.full((batch_size, P_len, 1), -1.0, device=projected.device, dtype=projected.dtype)
            projected= torch.cat([neg_ones,projected], dim=-1)
            final_input = torch.cat([hist_input, projected], dim=1)  # (B, H_len + P_len, D)

        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

        # ================================
                                         
        # ================================
        if not self.forecasting_m == 'Transformer' and not self.forecasting_m == 'PatchTST_GRU' :
            prediction = self.forecasting_model(final_input)
        prediction = self.normalize_layer(prediction.unsqueeze(-1), 'denorm')[:, :, 0]
        if self.loss=='MQL':
            prediction = prediction.reshape(prediction.shape[0], -1, config.MQL_bin-1)
        return prediction