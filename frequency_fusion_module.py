"""
频域感知融合模块
在特征级别进行频域分析和融合
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class FrequencyDomainFusion(nn.Module):
    """
    频域感知融合模块
    
    在特征图上进行频域分析：
    1. FFT变换到频域
    2. 分离高频和低频成分
    3. 自适应融合频域信息
    4. IFFT变换回空域
    """
    
    def __init__(self, in_channels, high_freq_boost=1.5, low_freq_preserve=0.3):
        """
        Args:
            in_channels: 输入特征图通道数
            high_freq_boost: 高频增强系数
            low_freq_preserve: 低频保留系数
        """
        super(FrequencyDomainFusion, self).__init__()
        self.in_channels = in_channels
        self.high_freq_boost = high_freq_boost
        self.low_freq_preserve = low_freq_preserve
        
        # 可学习的高频/低频权重
        self.freq_weights = nn.Parameter(torch.tensor([high_freq_boost, low_freq_preserve]))
        
        # 频域特征融合卷积
        self.freq_fusion = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 1)
        )
        
        # 自适应融合权重
        self.adaptive_weight = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 4, 2, 1),  # [high_freq_weight, low_freq_weight]
            nn.Softmax(dim=1)
        )
    
    def fft_shift_2d(self, x):
        """2D FFT shift"""
        B, C, H, W = x.shape
        # 在最后两个维度上进行fftshift
        shifted = torch.fft.fftshift(x, dim=(-2, -1))
        return shifted
    
    def ifft_shift_2d(self, x):
        """2D IFFT shift"""
        B, C, H, W = x.shape
        # 在最后两个维度上进行ifftshift
        shifted = torch.fft.ifftshift(x, dim=(-2, -1))
        return shifted
    
    def forward(self, x):
        """
        Args:
            x: 输入特征图 [B, C, H, W]
        
        Returns:
            enhanced_x: 频域增强后的特征图 [B, C, H, W]
            freq_info: 频域信息字典（用于可视化）
        """
        B, C, H, W = x.shape
        
        # 转换为复数进行FFT
        x_complex = torch.complex(x, torch.zeros_like(x))
        
        # FFT变换到频域
        freq_domain = torch.fft.fft2(x_complex)
        freq_domain_shifted = self.fft_shift_2d(freq_domain)
        
        # 分离高频和低频成分
        center_h, center_w = H // 2, W // 2
        
        # 创建频率掩码（低频在中心，高频在边缘）
        y_coords, x_coords = torch.meshgrid(
            torch.arange(H, device=x.device, dtype=torch.float32),
            torch.arange(W, device=x.device, dtype=torch.float32),
            indexing='ij'
        )
        
        # 计算到中心的距离
        dist_from_center = torch.sqrt(
            (y_coords - center_h) ** 2 + (x_coords - center_w) ** 2
        )
        max_dist = torch.sqrt(torch.tensor(center_h ** 2 + center_w ** 2, device=x.device))
        
        # 归一化距离 [0, 1]
        normalized_dist = dist_from_center / (max_dist + 1e-8)
        
        # 低频掩码（中心区域）
        cutoff_ratio = 0.15  # 15%的区域为低频
        low_freq_mask = (normalized_dist < cutoff_ratio).float()
        high_freq_mask = 1.0 - low_freq_mask
        
        # 扩展到batch和channel维度
        low_freq_mask = low_freq_mask.unsqueeze(0).unsqueeze(0).expand(B, C, -1, -1)
        high_freq_mask = high_freq_mask.unsqueeze(0).unsqueeze(0).expand(B, C, -1, -1)
        
        # 获取自适应权重
        adaptive_weights = self.adaptive_weight(x)  # [B, 2, 1, 1]
        high_weight = adaptive_weights[:, 0:1, :, :]
        low_weight = adaptive_weights[:, 1:2, :, :]
        
        # 应用频率掩码和权重
        high_freq_component = freq_domain_shifted * high_freq_mask.unsqueeze(-1).to(torch.complex64)
        low_freq_component = freq_domain_shifted * low_freq_mask.unsqueeze(-1).to(torch.complex64)
        
        # 增强高频，保留低频
        enhanced_high = high_freq_component * (self.freq_weights[0] * high_weight)
        enhanced_low = low_freq_component * (self.freq_weights[1] * low_weight)
        
        # 融合
        enhanced_freq = enhanced_high + enhanced_low
        
        # IFFT变换回空域
        enhanced_freq_unshifted = self.ifft_shift_2d(enhanced_freq)
        enhanced_complex = torch.fft.ifft2(enhanced_freq_unshifted)
        enhanced_real = enhanced_complex.real
        
        # 频域特征融合
        enhanced_x = self.freq_fusion(enhanced_real)
        
        # 残差连接
        enhanced_x = enhanced_x + x
        
        # 保存频域信息用于可视化
        freq_info = {
            'high_freq_magnitude': torch.abs(high_freq_component).mean(dim=1, keepdim=True),
            'low_freq_magnitude': torch.abs(low_freq_component).mean(dim=1, keepdim=True),
            'adaptive_weights': adaptive_weights
        }
        
        return enhanced_x, freq_info


class AdaptiveFrequencyFusion(nn.Module):
    """
    自适应频域融合模块
    根据特征内容自适应调整频域融合策略
    """
    
    def __init__(self, in_channels, num_scales=3):
        """
        Args:
            in_channels: 输入通道数
            num_scales: 多尺度频域分析的数量
        """
        super(AdaptiveFrequencyFusion, self).__init__()
        self.num_scales = num_scales
        
        # 多尺度频域融合
        self.freq_modules = nn.ModuleList([
            FrequencyDomainFusion(in_channels) for _ in range(num_scales)
        ])
        
        # 尺度融合
        self.scale_fusion = nn.Sequential(
            nn.Conv2d(in_channels * num_scales, in_channels, 1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        """
        Args:
            x: 输入特征图 [B, C, H, W]
        
        Returns:
            enhanced_x: 增强后的特征图
            freq_info_list: 频域信息列表
        """
        enhanced_features = []
        freq_info_list = []
        
        for freq_module in self.freq_modules:
            enhanced, freq_info = freq_module(x)
            enhanced_features.append(enhanced)
            freq_info_list.append(freq_info)
        
        # 融合多尺度频域特征
        fused = torch.cat(enhanced_features, dim=1)
        enhanced_x = self.scale_fusion(fused)
        
        # 残差连接
        enhanced_x = enhanced_x + x
        
        return enhanced_x, freq_info_list

