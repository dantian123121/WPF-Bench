

# Cell
from typing import Callable, Optional
import torch
from torch import nn
from torch import Tensor
import torch.nn.functional as F
import numpy as np
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.PatchTST_backbone import PatchTST_backbone,TSTiEncoder
from layers.PatchTST_layers import series_decomp


class PatchTST_GRU(nn.Module):
    def __init__(self, configs, input_len: int, fea_number: int,max_seq_len:Optional[int]=1024, d_k:Optional[int]=None, d_v:Optional[int]=None, norm:str='BatchNorm', attn_dropout:float=0.,
                 act:str="gelu", key_padding_mask:bool='auto',padding_var:Optional[int]=None, attn_mask:Optional[Tensor]=None, res_attention:bool=True, 
                 pre_norm:bool=False, store_attn:bool=False, pe:str='zeros', learn_pe:bool=True, pretrain_head:bool=False, head_type = 'flatten', verbose:bool=False, **kwargs):
        
        super().__init__()
        
        # load parameters
        c_in = configs.enc_in
        self.d_in=configs.dec_in
        d_in = configs.dec_in
        context_window = configs.history_len
        target_window = configs.prediction_len
        
        n_layers = configs.num_layers
        n_heads = configs.n_heads
        d_model = configs.hidden_size
        d_ff = configs.hidden_size*2
        dropout = configs.dropout
        fc_dropout = configs.dropout
        head_dropout = 0
        
        individual = 0
    
        patch_len = configs.patch_len
        self.patch_len=patch_len
        stride = configs.patch_len//2
        self.stride=stride
        self.padding_patch = 'end'
        self.padding_patch_layer = nn.ReplicationPad1d((0, stride))
        patch_num=(context_window-patch_len)//stride+2

        self.backbone = TSTiEncoder(c_in, patch_num=patch_num, patch_len=patch_len, max_seq_len=max_seq_len,
                                n_layers=n_layers, d_model=d_model, n_heads=n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff,
                                attn_dropout=attn_dropout, dropout=dropout, act=act, key_padding_mask=key_padding_mask, padding_var=padding_var,
                                attn_mask=attn_mask, res_attention=res_attention, pre_norm=pre_norm, store_attn=store_attn,
                                pe=pe, learn_pe=learn_pe, verbose=verbose, **kwargs)

        self.gru1 = nn.GRU(input_size=d_in, hidden_size=d_model, num_layers=1, batch_first=True)
        self.fc_layer = nn.Linear(in_features=d_model, out_features=d_in*(( target_window + input_len - 1) // input_len))
        self.gru2 = nn.GRU(input_size=d_in, hidden_size=d_model, num_layers=1, batch_first=True)
        self.fusion=AttentionLayer(
                        FullAttention(False, 1, attention_dropout=configs.dropout, output_attention=False),
                        configs.hidden_size, configs.n_heads)
        self.pre_layer = nn.Linear(in_features=d_model, out_features=1)

    
    def forward(self,x_enc, x_dec):           # x: [Batch, Input length, Channel]
        if self.padding_patch == 'end':
            z = self.padding_patch_layer(x_enc.transpose(1,2))
        z = z.unfold(dimension=-1, size=self.patch_len, step=self.stride)                   # z: [bs x nvars x patch_num x patch_len]
        z = z.permute(0,1,3,2)
        enc_out = self.backbone(z)   # z: [bs x patch_num x d_model ]

        dec_out,_ = self.gru1(x_dec)
        dec_out = self.fc_layer(dec_out).reshape(dec_out.shape[0], dec_out.shape[1],-1, self.d_in).reshape(dec_out.shape[0], -1, self.d_in)
        dec_out,_ = self.gru2(dec_out, enc_out.mean(dim=1).unsqueeze(0))
        dec_out =  self.fusion(dec_out, enc_out, enc_out, None)[0]+dec_out
        output=self.pre_layer(dec_out)

        return output[:,:,0]
