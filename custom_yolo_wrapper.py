"""
自定义YOLO模型包装器
集成层次化注意力和频域融合模块到YOLO模型中
"""

import torch
import torch.nn as nn
from ultralytics import YOLO
from hierarchical_attention_module import HierarchicalLesionAttention, MultiScaleHierarchicalAttention
from frequency_fusion_module import FrequencyDomainFusion, AdaptiveFrequencyFusion


class EnhancedYOLO(nn.Module):
    """
    增强的YOLO模型
    在YOLO的特征提取层中插入层次化注意力和频域融合模块
    """
    
    def __init__(self, yolo_model, use_hierarchical_attention=True, use_frequency_fusion=True):
        """
        Args:
            yolo_model: 原始YOLO模型
            use_hierarchical_attention: 是否使用层次化注意力
            use_frequency_fusion: 是否使用频域融合
        """
        super(EnhancedYOLO, self).__init__()
        self.yolo_model = yolo_model
        self.use_hierarchical_attention = use_hierarchical_attention
        self.use_frequency_fusion = use_frequency_fusion
        
        # 获取YOLO的特征提取层
        self.backbone = yolo_model.model.model  # YOLO的内部模型结构
        
        # 找到合适的插入位置（通常在backbone的中间层）
        # YOLOv8的结构：model.model 包含 backbone, head等
        if hasattr(self.backbone, 'model'):
            # YOLOv8结构
            backbone_layers = self.backbone.model
        else:
            # 其他结构
            backbone_layers = self.backbone
        
        # 确定特征图通道数（通常在64-512之间）
        # 这里需要根据实际模型结构确定
        self.feature_channels = self._get_feature_channels()
        
        # 创建增强模块
        if use_hierarchical_attention:
            # 在多个特征层插入注意力
            self.attention_modules = nn.ModuleDict()
            for i, ch in enumerate(self.feature_channels):
                self.attention_modules[f'layer_{i}'] = MultiScaleHierarchicalAttention(ch)
        else:
            self.attention_modules = nn.ModuleDict()
        
        if use_frequency_fusion:
            # 在多个特征层插入频域融合
            self.freq_modules = nn.ModuleDict()
            for i, ch in enumerate(self.feature_channels):
                self.freq_modules[f'layer_{i}'] = AdaptiveFrequencyFusion(ch)
        else:
            self.freq_modules = nn.ModuleDict()
        
        # Hook函数用于在forward过程中插入增强模块
        self.hooks = []
        self._register_hooks()
    
    def _get_feature_channels(self):
        """获取特征图通道数"""
        # 根据YOLOv8的典型结构，特征图通道数通常是：
        # [64, 128, 256, 512] 或类似
        # 这里使用常见的通道数，实际使用时需要根据模型调整
        return [64, 128, 256, 512]
    
    def _register_hooks(self):
        """注册hook函数，在特征提取过程中插入增强模块"""
        def make_hook(layer_name, att_module, freq_module):
            def hook(module, input, output):
                # 如果output是tuple，取第一个
                if isinstance(output, (list, tuple)):
                    feat = output[0] if len(output) > 0 else output
                else:
                    feat = output
                
                # 应用频域融合
                if freq_module is not None and self.use_frequency_fusion:
                    feat, _ = freq_module(feat)
                
                # 应用层次化注意力
                if att_module is not None and self.use_hierarchical_attention:
                    feat, _ = att_module(feat)
                
                # 返回增强后的特征
                if isinstance(output, (list, tuple)):
                    return (feat,) + output[1:]
                else:
                    return feat
            
            return hook
        
        # 在backbone的关键层注册hook
        # 这里需要根据实际YOLO模型结构调整
        layer_idx = 0
        for name, module in self.backbone.named_modules():
            # 找到卷积层或特征提取层
            if isinstance(module, (nn.Conv2d, nn.ModuleList)) and layer_idx < len(self.feature_channels):
                # ModuleDict没有get方法，使用字典访问方式
                att_key = f'layer_{layer_idx}'
                att_module = self.attention_modules[att_key] if (self.use_hierarchical_attention and att_key in self.attention_modules) else None
                freq_key = f'layer_{layer_idx}'
                freq_module = self.freq_modules[freq_key] if (self.use_frequency_fusion and freq_key in self.freq_modules) else None
                
                if att_module is not None or freq_module is not None:
                    hook = make_hook(name, att_module, freq_module)
                    handle = module.register_forward_hook(hook)
                    self.hooks.append(handle)
                    layer_idx += 1
                    
                    if layer_idx >= len(self.feature_channels):
                        break
    
    def forward(self, *args, **kwargs):
        """前向传播"""
        return self.yolo_model(*args, **kwargs)
    
    def train(self, mode=True):
        """设置训练模式"""
        super().train(mode)
        self.yolo_model.train(mode)
        return self
    
    def eval(self):
        """设置评估模式"""
        super().eval()
        self.yolo_model.eval()
        return self
    
    def __getattr__(self, name):
        """代理其他属性到yolo_model"""
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.yolo_model, name)


def create_enhanced_yolo(model_version='yolov8n', weights=None, 
                        use_hierarchical_attention=True, 
                        use_frequency_fusion=True):
    """
    创建增强的YOLO模型
    
    Args:
        model_version: YOLO模型版本
        weights: 预训练权重路径
        use_hierarchical_attention: 是否使用层次化注意力
        use_frequency_fusion: 是否使用频域融合
    
    Returns:
        EnhancedYOLO模型实例
    """
    # 加载原始YOLO模型
    if weights:
        yolo_model = YOLO(weights)
    else:
        yolo_model = YOLO(f"{model_version}.pt")
    
    # 创建增强模型
    enhanced_model = EnhancedYOLO(
        yolo_model,
        use_hierarchical_attention=use_hierarchical_attention,
        use_frequency_fusion=use_frequency_fusion
    )
    
    return enhanced_model

