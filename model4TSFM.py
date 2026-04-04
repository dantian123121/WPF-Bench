import numpy as np
import torch
import torch.nn as nn
from typing import Optional
import models
from layers.StandardNorm import Normalize
class ModelFramework(nn.Module):
    """
    单一模型类，支持三种输入处理策略：
    - 'none': 仅使用历史输入
    - 'feature_concat': 将未来信息编码后在特征维度拼接（支持 NWP/ERA5）
    - 'time_concat': 将未来输入投影后在时间维度拼接

    然后统一送入 forecasting_model 进行预测。
    """

    def __init__(self,
                 forecasting_model,      # 实际的时序模型（如 LSTM、Transformer）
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
        self.num_climate_features = num_climate_features  # 假设最后一个特征是目标，其余是气候特征
        self.max_nwp_points=max_nwp_points
        self.forecasting_model=forecasting_model
        self.features = args.features
        self.args = args
        #====================
        # 根据 strategy 初始化所需的模块
        # ===================


        if f_strategy == 'feature_concat':
            self.projector = nn.Linear(self.max_nwp_points, self.hist_len)
            self.input_len = self.hist_len
            self.fea_number=self.num_climate_features+self.base_feature_size

        elif f_strategy == 'time_concat':
            self.projector = nn.Linear(self.max_nwp_points, self.pred_len)
            self.input_len = self.hist_len+self.pred_len
            self.fea_number=self.base_feature_size
        elif f_strategy == 'none':
            # 无需额外模块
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
        elif forecasting_model == 'PatchTST_GRU':
            args.enc_in=self.base_feature_size
            args.dec_in=self.num_climate_features
            self.input_len = self.max_nwp_points
        elif forecasting_model in ['TimeVLM', 'TimeLLM','TimeCMA','TimesNet','Crossformer','Pyraformer','Chronos2','GPT4TS','Moirai','Sundial']:
            args.seq_len = self.input_len
            args.pred_len = self.pred_len
            if 'cuda' in args.device:
                args.use_gpu = True
                try:
                    args.gpu = int(args.device.split(':')[-1])
                except (ValueError, IndexError):
                    args.gpu = 0
                args.use_multi_gpu = False  #
        else:
            args.seq_len=self.input_len
        if hasattr(models, forecasting_model):
            ModelClass = getattr(models, forecasting_model)
            self.forecasting_model = ModelClass(args,self.input_len,self.fea_number)
        else:
            raise ValueError(f"Model '{forecasting_model}' not found in models package.")



    def forward(self, batch):
        """
        前向传播
        Args:
            inputs:
                 (hist_input, future_input)


        Returns:
            prediction: (B, output_size)
        """

        # =================================================================
        # --- 1. 从输入的 batch 字典中解析出所有可能用到的数据 ---
        # =================================================================
        x_enc = batch.get('x_enc')  # 历史值 (B, H_len, D)
        x_dec_future = batch.get('x_dec_future')  # 未来协变量 (B, P_len, F)
        x_mark_enc = batch.get('x_mark_enc')  # 历史时间标记 (B, H_len, D_mark)
        x_mark_dec = batch.get('x_mark_dec')  # 未来时间标记 (B, P_len, D_mark)

        inputs = (x_enc, x_dec_future)
        final_input = None
        final_mark = x_mark_enc  # 默认情况下，时间标记就是历史标记

        # =================================================================
        # --- 2. 处理简单的基线模型 (MEAN, Naive) ---
        # =================================================================
        if self.forecasting_m == 'MEAN':
            hist_mean = inputs[0][:, :, 0].mean(dim=1)  # (B,)
            prediction = hist_mean.unsqueeze(1).repeat(1, inputs[0].shape[1])
            return prediction
        if self.forecasting_m == 'Naive':
            hist_mean = inputs[0][:, -1, 0]   # (B,)
            prediction = hist_mean.unsqueeze(1).repeat(1, inputs[0].shape[1])
            return prediction


        # --- 3. 对主要输入 x_enc 进行归一化 ---
        hist_input = inputs[0]  # (B, H_len, D)
        hist_input[:, :, 0:1] = self.normalize_layer(hist_input[:, :, 0:1], 'norm')

        # =================================================================
        # --- 4. 处理特殊模型：Transformer & PatchTST_GRU (如果它们是独立实现的) ---
        # =================================================================
        # 如果这些模型的调用逻辑与标准 Time-LLM/TimesNet 等模型完全不同，应该在此处返回。
        if self.forecasting_m == 'Transformer':
            # Transformer 通常需要一个单独的 dec_inp (由历史标签和占位符构成) 和未来的 mark
            # 但根据您的代码，它直接接受 projected future input
            future_input = inputs[1]
            projected = self.projector(future_input.transpose(1, 2)).transpose(1, 2)
            prediction = self.forecasting_model(hist_input, projected)
            # 统一反归一化和格式化，然后返回
            return self._post_process_and_return(prediction)

        elif self.forecasting_m == 'PatchTST_GRU':
            # PatchTST_GRU 的特殊输入逻辑 (假设它处理协变量的方式是独有的)
            prediction = self.forecasting_model(hist_input, inputs[1])
            return self._post_process_and_return(prediction)

        # =================================================================
        # --- 5. 协变量融合策略 (统一为 final_input & final_mark) ---
        # =================================================================
        if self.f_strategy == 'none':
            final_input = hist_input if self.h_strategy else hist_input[:, :, 0:1]

        elif self.f_strategy == 'feature_concat':
            future_input = inputs[1]  # (B, P_len, F)
            projected = self.projector(future_input.transpose(1, 2))  # (B, D-1, H_len)
            projected = projected.transpose(1, 2)  # (B, H_len, D-1)
            if self.h_strategy:
                final_input = torch.cat([hist_input, projected], dim=2)  # (B, H_len, D + D-1)
            else:
                # 只使用历史目标特征和投影后的协变量
                final_input = torch.cat([hist_input[:,:,0:1], projected], dim=2)

        elif self.f_strategy == 'time_concat':
            future_input = inputs[1] #2,2,6
            projected= self.projector(future_input.transpose(1, 2))  # (B,  D-1,P_len) 2,6,6
            projected = projected.transpose(1, 2)
            batch_size, P_len, _ = projected.shape
            neg_ones = torch.full((batch_size, P_len, 1), -1.0, device=projected.device, dtype=projected.dtype)
            projected= torch.cat([neg_ones,projected], dim=-1) # neg_ones作为未来power，填充空缺
            final_input = torch.cat([hist_input, projected], dim=1)  # (B, H_len + P_len, D)
            # 拼接时间标记 (关键修改点)
            if x_mark_enc is not None and x_mark_dec is not None:
                x_mark_enc = torch.cat([x_mark_enc, x_mark_dec], dim=1)  # (B, H_len + P_len, D_mark)

        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

        # =================================================================
        # --- 6. 统一模型调用逻辑 (消除冗余) ---
        # =================================================================
        if self.forecasting_m in ['TimesNet','Pyraformer']:
            # 一些模型需要 final_input 和 x_enc_mark
            prediction = self.forecasting_model(final_input, x_mark_enc)
        else:
            prediction = self.forecasting_model(final_input)

        prediction = self.normalize_layer(prediction.unsqueeze(-1), 'denorm')[:, :, 0] # 32,6,1
        if self.forecasting_m in ['TimeVLM', 'TimeLLM','TimesNet','Crossformer','Pyraformer','Chronos2', 'Moirai','GPT4TS'] and self.features == 'MS':
            prediction = prediction[:, :, 0].contiguous() # shape: (batch, seq_len)

        return prediction