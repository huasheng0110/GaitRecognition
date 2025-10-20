# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from ..modules import PackSequenceWrapper, FeatureFusion, FusionModule, pairwise_temporal_diff
# from torchvision.models.resnet import BasicBlock, Bottleneck, ResNet
# from ..modules import BasicConv2d
# from ..BasicBlock3D import BasicBlock3D
# from ..BasicBlockP3D import BasicBlockP3D


# class TemporalInsertFusion(nn.Module):
#     def __init__(self, channels):
#         super().__init__()
#         self.fusion_conv = nn.Conv3d(3, 2, kernel_size=(3, 1, 1), padding=(1, 0, 0))

#     def forward(self, s_feat, d_feat):
#         B, T, C, H, W = s_feat.shape
#         T_half = d_feat.shape[1]

#         s_feat = s_feat.view(B, T_half, 2, C, H, W)
#         d_feat = d_feat.unsqueeze(2)  # [B, T/2, 1, C, H, W]
#         x = torch.cat([s_feat[:, :, 0:1], d_feat, s_feat[:, :, 1:2]], dim=2)
#         x = x.view(B * T_half, 3, C, H, W)

#         x = self.fusion_conv(x)  # [B*T_half, 2, C, H, W]
#         x = x.view(B, T_half * 2, C, H, W)
#         return x


# class DynamicFeatureModule(nn.Module):
#     def __init__(self, in_channels, out_channels):
#         super().__init__()
#         self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))

#     def forward(self, x):
#         x = pairwise_temporal_diff(x)  # T -> T/2
#         return self.conv(x)


# class ResNet9_P3D(nn.Module):
#     def __init__(self, block, channels=[64, 128, 256, 512], in_channel=1,
#                  layers=[1, 1, 1, 1], strides=[1, 2, 2, 1], norm_layer=None):
#         super(ResNet9_P3D, self).__init__()
#         if block in block_map:
#             block = block_map[block]
#         else:
#             raise ValueError("Invalid block type.")

#         if norm_layer is None:
#             norm_layer = nn.BatchNorm3d

#         self.inplanes = channels[0]

#         self.conv0 = nn.Conv3d(in_channel, self.inplanes, kernel_size=3, stride=1, padding=1, bias=False)
#         self.bn0 = norm_layer(self.inplanes)
#         self.relu = nn.ReLU(inplace=True)

#         self.block1 = self._make_layer(block, channels[0], layers[0], stride=strides[0], norm_layer=norm_layer)
#         self.block2 = self._make_layer(block, channels[1], layers[1], stride=strides[1], norm_layer=norm_layer)
#         self.block3 = self._make_layer(block, channels[2], layers[2], stride=strides[2], norm_layer=norm_layer)
#         self.block4 = self._make_layer(block, channels[3], layers[3], stride=strides[3], norm_layer=norm_layer)

#         # DFM 模块
#         self.dfm1 = DynamicFeatureModule(channels[0], channels[1])
#         self.dfm2 = DynamicFeatureModule(channels[1] * 2, channels[2])
#         self.dfm3 = DynamicFeatureModule(channels[2] * 2, channels[3])

#         # A模块融合器
#         self.A1 = TemporalInsertFusion(channels[1])
#         self.A2 = TemporalInsertFusion(channels[2])
#         self.A3 = TemporalInsertFusion(channels[3])

#         self.TP = PackSequenceWrapper(lambda x, dim, keepdim=False: torch.mean(x, dim=dim, keepdim=keepdim))

#     def _make_layer(self, block, planes, blocks, stride, norm_layer):
#         if isinstance(stride, int):
#             stride = (1, stride, stride)
#         elif isinstance(stride, list):
#             stride = tuple(stride)

#         downsample = None
#         if stride != (1, 1, 1) or self.inplanes != planes * block.expansion:
#             downsample = nn.Sequential(
#                 nn.Conv3d(self.inplanes, planes * block.expansion,
#                           kernel_size=1, stride=stride, bias=False),
#                 norm_layer(planes * block.expansion),
#             )

#         layers = [block(self.inplanes, planes, stride=stride,
#                         downsample=downsample, norm_layer=norm_layer)]
#         self.inplanes = planes * block.expansion
#         for _ in range(1, blocks):
#             layers.append(block(self.inplanes, planes, stride=(1, 1, 1), norm_layer=norm_layer))
#         return nn.Sequential(*layers)

#     def forward(self, x, seqL=None):
#         x = self.relu(self.bn0(self.conv0(x)))
#         s1 = self.block1(x)  # -> s1

#         s2 = self.block2(s1)  # -> s2
#         d1 = self.dfm1(s1)    # -> d1
#         a1 = self.A1(s2, d1)  # -> a1

#         s3 = self.block3(s2)  # block3(s2)
#         d2 = self.dfm2(a1)    # d2 from a1
#         a2 = self.A2(s3, d2)  # -> a2

#         s4 = self.block4(s3)  # s4
#         d3 = self.dfm3(a2)    # d3
#         out = self.A3(s4, d3) # final fusion

#         return out

import torch
import torch.nn as nn
import torch.nn.functional as F
from ..modules import pairwise_temporal_diff, PackSequenceWrapper

# === 动态特征提取模块 ===
class DynamicFeatureModule(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))

    def forward(self, x):  # [B, C, T, H, W]
        x = pairwise_temporal_diff(x)  # → T // 2
        return self.conv(x)

# === 时间插入融合模块 ===
class TemporalInsertFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.fusion_conv = nn.Conv3d(3, 2, kernel_size=(3, 1, 1), padding=(1, 0, 0))

    def forward(self, s_feat, d_feat):  # [B,T,C,H,W] & [B,T/2,C,H,W]
        B, T, C, H, W = s_feat.shape
        T_half = d_feat.shape[1]
        s_feat = s_feat.view(B, T_half, 2, C, H, W)
        d_feat = d_feat.unsqueeze(2)  # [B, T/2, 1, C, H, W]
        x = torch.cat([s_feat[:, :, 0:1], d_feat, s_feat[:, :, 1:2]], dim=2)
        x = x.view(B * T_half, 3, C, H, W)
        x = self.fusion_conv(x)  # [B*T/2, 2, C, H, W]
        x = x.view(B, T, C, H, W)
        return x

# === 主干网络（2D 卷积） ===
class ResNet9_2DTemporal(nn.Module):
    def __init__(self, in_channels=1, channels=[64, 128, 256, 512]):
#         if block in block_map.keys():
#             block = block_map[block]
#         else:
#             raise ValueError(
#                 "Error type for -block-Cfg-, supported: 'BasicBlock' or 'Bottleneck'.")
#         self.maxpool_flag = maxpool
        super().__init__()
        self.conv0 = nn.Conv3d(in_channels, channels[0], kernel_size=(1,3,3), padding=(0,1,1), bias=False)
        self.bn0 = nn.BatchNorm3d(channels[0])
        self.relu = nn.ReLU(inplace=True)

        def conv2d_block(in_c, out_c, stride=1):
            return nn.Sequential(
                nn.Conv3d(in_c, out_c, kernel_size=(1, 3, 3), stride=(1,stride,stride), padding=(0,1,1), bias=False),
                nn.BatchNorm3d(out_c),
                nn.ReLU(inplace=True),
                nn.Conv3d(out_c, out_c, kernel_size=(1, 3, 3), stride=1, padding=(0,1,1), bias=False),
                nn.BatchNorm3d(out_c),
                nn.ReLU(inplace=True)
            )

        self.block1 = conv2d_block(channels[0], channels[0])
        self.block2 = conv2d_block(channels[0], channels[1], stride=2)
        self.block3 = conv2d_block(channels[1], channels[2], stride=2)
        self.block4 = conv2d_block(channels[2], channels[3])

        self.dfm1 = DynamicFeatureModule(channels[0], channels[1])
        self.dfm2 = DynamicFeatureModule(channels[1], channels[2])
        self.dfm3 = DynamicFeatureModule(channels[2], channels[3])

        self.A1 = TemporalInsertFusion(channels[1])
        self.A2 = TemporalInsertFusion(channels[2])
        self.A3 = TemporalInsertFusion(channels[3])

        self.TP = PackSequenceWrapper(lambda x, dim, keepdim=False: torch.mean(x, dim=dim, keepdim=keepdim))

    def forward(self, x, seqL=None):  # x: [B, 1, T, H, W]
        x = self.relu(self.bn0(self.conv0(x)))      # → [B, 64, T, H, W]
        s1 = self.block1(x)                          # → s1
        s2 = self.block2(s1)                         # → s2
        d1 = self.dfm1(s1)                           # → d1
        a1 = self.A1(s2.permute(0,2,1,3,4), d1.permute(0,2,1,3,4))  # [B,T,C,H,W]
        a1 = a1.permute(0,2,1,3,4)                   # 回转为 [B,C,T,H,W]

        s3 = self.block3(s2)                         # → s3
        d2 = self.dfm2(a1)
        a2 = self.A2(s3.permute(0,2,1,3,4), d2.permute(0,2,1,3,4))
        a2 = a2.permute(0,2,1,3,4)

        s4 = self.block4(s3)                         # → s4
        d3 = self.dfm3(a2)
        out = self.A3(s4.permute(0,2,1,3,4), d3.permute(0,2,1,3,4))
        out = out.permute(0,2,1,3,4)                 # [B, C, T, H, W]

        return out  # 可接 Temporal Pooling 与 HPP 等模块
if __name__ == "__main__":
    model = ResNet9_2DTemporal()
    x = torch.randn(128, 1, 30, 64, 44)  # [B, 1, T, H, W]
    out = model(x)
    print(out.shape)  # e.g. [2, 512, T/4, H/4, W/4]
