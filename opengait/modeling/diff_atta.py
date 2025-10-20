import torch
import torch.nn as nn
import torch.nn.functional as F

class DifferentialAttentionHalfTime(nn.Module):
    def __init__(self, embed_dim=128, patch_size=(8,8)):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)

    def unfold_patches(self, x):
        # x: (B, T, C, H, W)
        B, T, C, H, W = x.shape
        ph, pw = self.patch_size

        pad_h = (ph - H % ph) % ph
        pad_w = (pw - W % pw) % pw
        x = F.pad(x, (0, pad_w, 0, pad_h))  # pad W, H
        H_pad, W_pad = x.shape[-2:]

        x = x.view(B, T, C, H_pad // ph, ph, W_pad // pw, pw)
        x = x.permute(0, 1, 3, 5, 2, 4, 6)  # (B, T, Nh, Nw, C, ph, pw)
        x = x.reshape(B, T, -1, C, ph * pw)  # (B, T, n, C, hw)
        x = x.permute(0, 1, 2, 4, 3)  # (B, T, n, hw, C)
        return x, H_pad, W_pad

    def fold_patches(self, x_patches, H, W):
        # x_patches: (B, n, T2, hw, C)
        B, n, T2, hw, C = x_patches.shape
        ph, pw = self.patch_size
        Nh = H // ph
        Nw = W // pw
        x = x_patches.permute(0, 2, 1, 4, 3)  # (B, T2, n, C, hw)
        x = x.reshape(B, T2, Nh, Nw, C, ph, pw)
        x = x.permute(0, 1, 4, 2, 5, 3, 6)  # (B, T2, C, Nh, ph, Nw, pw)
        x = x.reshape(B, T2, C, H, W)
        x = x.permute(0, 2, 1, 3, 4)  # (B, C, T2, H, W)
        return x

    def forward(self, x):
        # x: (B, T, C, H, W)
        B, T, C, H, W = x.shape
        assert T % 2 == 0, "T must be even for frame pairing"

        x_patch, H_pad, W_pad = self.unfold_patches(x)  # (B, T, n, hw, C)
        B, T, n, hw, C = x_patch.shape

        Q = self.q_proj(x_patch)  # (B, T, n, hw, C)
        K = self.k_proj(x_patch)
        V = self.v_proj(x_patch)

        # Attention Q·K^T → (B, n, T, hw, hw)
        QK = torch.einsum("btnic,btnjc->bntij", Q, K)  # Q·K^T

        # 相邻帧 Attention 差分
        QK_diff = QK[:, :, ::2] - QK[:, :, 1::2]  # (B, n, T/2, hw, hw)
        QK_diff = F.softmax(QK_diff, dim=-1)

        # V 平均 → (B, n, T/2, hw, C)
        V_mean = 0.5 * (V[:, ::2] + V[:, 1::2])  # (B, T/2, n, hw, C)
        V_mean = V_mean.permute(0, 2, 1, 3, 4)  # (B, n, T/2, hw, C)

        # Attention output: (B, n, T/2, hw, C)
        out = torch.einsum("bntij,bntjc->bntic", QK_diff, V_mean)

        # Fold patch → (B, C, T/2, H, W)
        out = self.fold_patches(out, H_pad, W_pad)
        out = out[:, :, :, :H, :W]  # remove padding
        return out

    
model = DifferentialAttentionHalfTime(embed_dim=128, patch_size=(8, 8))
x = torch.randn(128, 14, 128, 32, 22)  # (B, T, C, H, W) with T even
out = model(x)
print(out.shape)  # expected (128, 128, 7, 32, 22)
