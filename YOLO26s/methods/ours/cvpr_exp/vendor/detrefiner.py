import math
from typing import Optional
import torch
from torch import nn

def get_2d_sincos_pos_embed(embed_dim: int, grid_h: int, grid_w: int):
    grid_y = torch.arange(grid_h, dtype=torch.float32)
    grid_x = torch.arange(grid_w, dtype=torch.float32)
    grid = torch.meshgrid(grid_x, grid_y, indexing="xy")  # (2, H, W)
    grid = torch.stack(grid, dim=0)  # (2, H, W)
    grid = grid.reshape([2, grid_h * grid_w])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    return pos_embed

def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    emb_x = get_1d_sincos_pos_embed(embed_dim // 2, grid[0])
    emb_y = get_1d_sincos_pos_embed(embed_dim // 2, grid[1])
    return torch.cat([emb_x, emb_y], dim=1)

def get_1d_sincos_pos_embed(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = torch.arange(embed_dim // 2, dtype=torch.float32) / (embed_dim / 2.)
    omega = 1. / (10000**omega)
    pos = pos.reshape(-1)
    out = torch.einsum('n,d->nd', pos, omega)
    emb_sin = torch.sin(out)
    emb_cos = torch.cos(out)
    emb = torch.cat([emb_sin, emb_cos], dim=1)
    return emb

class DetRefiner(nn.Module):
    def __init__(
        self, model_dim, num_layers, num_heads, dropout, 
        num_segments, temperature_init, dino_version, device
        ) -> None:
        super().__init__()

        if "v3" in dino_version:
            num_patches_e = 196
        elif "v2" in dino_version:
            num_patches_e = 256

        dino_dim = 768
        
        def proj_block(in_dim, out_dim):
            return nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.GELU(),
                nn.LayerNorm(out_dim),
                nn.Dropout(dropout)
            )

        self.linear_c = proj_block(dino_dim, model_dim)
        self.linear_d = proj_block(dino_dim, model_dim)
        self.linear_e = proj_block(dino_dim, model_dim)

        self.logit_scale_cls = nn.Parameter(torch.tensor(math.log(1/temperature_init)))
        self.logit_scale_roi = nn.Parameter(torch.tensor(math.log(1/temperature_init)))

        seg_ids = torch.tensor(
            [0, 1] + [2] * 4 + [3] * num_patches_e,
            dtype=torch.long
        )  # (202/262,)
        self.register_buffer("seg_ids", seg_ids.unsqueeze(0), persistent=False)

        self.segment_embedding = nn.Embedding(num_segments, model_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, model_dim))

        # Positional Encoding for e
        grid_size_e = int(math.sqrt(num_patches_e))
        pos_enc_e = get_2d_sincos_pos_embed(model_dim, grid_size_e, grid_size_e)
        self.register_buffer("positional_encoding_e", pos_enc_e.unsqueeze(0), persistent=False)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=model_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.post_ln = nn.LayerNorm(model_dim)
        self.logit_scale_cls.requires_grad_(False)
        self.logit_scale_roi.requires_grad_(False)


    def forward(
        self,
        feat_c: torch.Tensor,   # (B, 768->proj)
        feat_d: torch.Tensor,   # (B, 4, 768->proj)
        feat_e: torch.Tensor,   # (B, 196/256, 768->proj)
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = feat_c.size(0)

        feat_c = self.linear_c(feat_c).unsqueeze(1)    # (B,1,512)
        feat_d = self.linear_d(feat_d)                 # (B,4,512)
        feat_e = self.linear_e(feat_e)                 # (B,P,512)

        P = feat_e.size(1)
        H_feat = int(P ** 0.5)
        if H_feat * H_feat != P:
            raise ValueError(f"Patch count {P} is not square.")
        # adjust PE if needed
        if self.positional_encoding_e.size(1) != P:
            pe = get_2d_sincos_pos_embed(feat_e.size(-1), H_feat, H_feat).to(feat_e.device)
            pos_e = pe.unsqueeze(0)
        else:
            pos_e = self.positional_encoding_e.to(feat_e.device)
        pos_e = pos_e.to(feat_e.device, dtype=feat_e.dtype)
        feat_e = feat_e + pos_e

        x = torch.cat([feat_c, feat_d, feat_e], dim=1)  # (B,203/263,512)

        cls_token_expanded = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_token_expanded, x], dim=1)  # (B,204/264,512)
        x = x + self.segment_embedding(self.seg_ids.expand(B, -1).to(x.device))

        x = self.encoder(x, src_key_padding_mask=padding_mask)
        x = self.post_ln(x)

        num_tokens_d = 4
        start_e = 1 + 1 + num_tokens_d   # cls_token + feat_c + feat_d
        class_vector = x[:, 0, :]
        patch_vectors = x[:, start_e:, :]

        return class_vector, patch_vectors

def get_ap_for_cat(cat_idx, precisions):
    precision = precisions[:, :, cat_idx, 0, -1]
    precision = precision[precision > -1]
    return np.mean(precision) if precision.size else float('nan')
