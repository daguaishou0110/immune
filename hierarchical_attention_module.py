"""
层次化病灶注意力模块（特征级别）
在特征图上应用多尺度注意力机制，突出病灶区域
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np


class HierarchicalLesionAttention(nn.Module):
    """
    层次化病灶注意力模块
    
    融合三个层次的注意力：
    1. 局部注意力：多尺度卷积，捕获局部细节
    2. 全局注意力：全局池化+自注意力，捕获全局上下文
    3. 结构注意力：梯度/边缘检测，突出结构信息
    """
    
    def __init__(self, in_channels, reduction=4, kernel_sizes=[3, 5, 7]):
        """
        Args:
            in_channels: 输入特征图通道数
            reduction: 通道缩减比例
            kernel_sizes: 多尺度卷积核大小列表
        """
        super(HierarchicalLesionAttention, self).__init__()
        self.in_channels = in_channels
        self.reduction = reduction
        self.kernel_sizes = kernel_sizes
        
        # 局部注意力分支：多尺度卷积
        self.local_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, in_channels // reduction, k, padding=k//2, groups=in_channels//reduction),
                nn.BatchNorm2d(in_channels // reduction),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels // reduction, in_channels, 1),
            ) for k in kernel_sizes
        ])
        self.local_fusion = nn.Conv2d(len(kernel_sizes) * in_channels, in_channels, 1)
        
        # 全局注意力分支：全局池化 + 自注意力
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels),
            nn.Sigmoid()
        )
        
        # 结构注意力分支：Sobel算子模拟（通过卷积实现）
        self.structure_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 3, padding=1),
            nn.BatchNorm2d(in_channels // reduction),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1),
            nn.Sigmoid()
        )
        
        # 融合三种注意力的权重
        self.attention_weights = nn.Parameter(torch.tensor([0.4, 0.4, 0.2]))  # [local, global, structure]
        
        # 输出融合
        self.output_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        """
        Args:
            x: 输入特征图 [B, C, H, W]
        
        Returns:
            enhanced_x: 增强后的特征图 [B, C, H, W]
            attention_map: 注意力图 [B, 1, H, W]（用于可视化）
        """
        B, C, H, W = x.shape
        
        # 1. 局部注意力：多尺度卷积
        local_features = []
        for conv in self.local_convs:
            local_features.append(conv(x))
        local_concat = torch.cat(local_features, dim=1)
        local_att = torch.sigmoid(self.local_fusion(local_concat))
        
        # 2. 全局注意力：全局池化 + FC
        global_pooled = self.global_pool(x).view(B, C)
        global_att = self.global_fc(global_pooled).view(B, C, 1, 1)
        
        # 3. 结构注意力：梯度/边缘检测
        # 使用可学习的卷积模拟Sobel算子
        structure_att = self.structure_conv(x)
        
        # 归一化注意力权重
        weights = F.softmax(self.attention_weights, dim=0)
        
        # 融合三种注意力
        combined_att = (
            weights[0] * local_att +
            weights[1] * global_att +
            weights[2] * structure_att
        )
        
        # 应用注意力到特征图
        enhanced_x = x * combined_att
        
        # 残差连接
        enhanced_x = enhanced_x + x
        
        # 输出卷积
        enhanced_x = self.output_conv(enhanced_x)
        
        # 生成注意力图用于可视化（平均所有通道）
        attention_map = combined_att.mean(dim=1, keepdim=True)
        
        return enhanced_x, attention_map


class MultiScaleHierarchicalAttention(nn.Module):
    """
    多尺度层次化注意力模块
    在不同尺度上应用层次化注意力
    """
    
    def __init__(self, in_channels, scales=[1, 2, 4]):
        """
        Args:
            in_channels: 输入通道数
            scales: 下采样尺度列表
        """
        super(MultiScaleHierarchicalAttention, self).__init__()
        self.scales = scales
        
        # 为每个尺度创建注意力模块
        self.attention_modules = nn.ModuleList([
            HierarchicalLesionAttention(in_channels) for _ in scales
        ])
        
        # 特征融合
        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels * len(scales), in_channels, 1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        """
        Args:
            x: 输入特征图 [B, C, H, W]
        
        Returns:
            enhanced_x: 增强后的特征图
            attention_maps: 多尺度注意力图列表
        """
        B, C, H, W = x.shape
        enhanced_features = []
        attention_maps = []
        
        for scale, att_module in zip(self.scales, self.attention_modules):
            if scale == 1:
                # 原始尺度
                enhanced, att_map = att_module(x)
            else:
                # 下采样
                downsampled = F.avg_pool2d(x, kernel_size=scale, stride=scale)
                enhanced, att_map = att_module(downsampled)
                # 上采样回原尺寸
                enhanced = F.interpolate(enhanced, size=(H, W), mode='bilinear', align_corners=False)
                att_map = F.interpolate(att_map, size=(H, W), mode='bilinear', align_corners=False)
            
            enhanced_features.append(enhanced)
            attention_maps.append(att_map)
        
        # 融合多尺度特征
        fused = torch.cat(enhanced_features, dim=1)
        enhanced_x = self.fusion(fused)
        
        # 残差连接
        enhanced_x = enhanced_x + x
        
        return enhanced_x, attention_maps

