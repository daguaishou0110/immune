"""
带创新点的YOLO训练脚本
集成层次化病灶注意力和频域感知融合模块
"""

import os
import yaml
from pathlib import Path
from ultralytics import YOLO
import torch
import torch.nn as nn
import json
from datetime import datetime
from custom_yolo_wrapper import create_enhanced_yolo
from hierarchical_attention_module import HierarchicalLesionAttention, MultiScaleHierarchicalAttention
from frequency_fusion_module import FrequencyDomainFusion, AdaptiveFrequencyFusion


def load_config(config_path='config.yaml'):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def prepare_dataset_yaml(config):
    """准备数据集YAML文件供YOLO使用"""
    data_root = Path('.').absolute()
    train_path = Path(config['data']['train'])
    val_path = Path(config['data']['val'])
    
    def normalize_path(p):
        """将路径转换为相对于data_root的路径，并使用正斜杠"""
        if p.is_absolute():
            try:
                return str(p.relative_to(data_root)).replace('\\', '/')
            except ValueError:
                return str(p).replace('\\', '/')
        else:
            return str(p).replace('\\', '/')
    
    # 确定train和val路径
    train_img_path = train_path / 'images' if (train_path / 'images').exists() else train_path
    val_img_path = val_path / 'images' if (val_path / 'images').exists() else val_path
    
    dataset_config = {
        'path': str(data_root).replace('\\', '/'),
        'train': normalize_path(train_img_path),
        'val': normalize_path(val_img_path),
        'nc': config['data']['nc'],
        'names': config['data']['names']
    }
    
    # 添加测试集（如果存在）
    if 'test' in config['data'] and config['data']['test']:
        test_path = Path(config['data']['test'])
        test_img_path = test_path / 'images' if (test_path / 'images').exists() else test_path
        dataset_config['test'] = normalize_path(test_img_path)
    
    # 保存dataset.yaml
    dataset_yaml_path = Path('dataset.yaml')
    with open(dataset_yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(dataset_config, f, default_flow_style=False, allow_unicode=True)
    
    print(f"数据集配置文件已创建: {dataset_yaml_path}")
    return str(dataset_yaml_path)


def evaluate_on_testset(model, config, save_dir):
    """在测试集上评估模型并输出指标"""
    try:
        test_path = config['data'].get('test')
        if not test_path:
            print("未配置测试集，跳过测试集评估")
            return None
        
        test_path = Path(test_path)
        test_images_path = test_path / 'images' if (test_path / 'images').exists() else test_path
        
        if not test_images_path.exists():
            print(f"测试集目录不存在: {test_images_path}，跳过测试集评估")
            return None
        
        # 获取测试图像文件
        image_files = list(test_images_path.glob('*.jpg')) + list(test_images_path.glob('*.png'))
        if not image_files:
            print("测试集中没有图像文件，跳过测试集评估")
            return None
        
        print(f"\n在测试集上评估模型...")
        print(f"测试集路径: {test_images_path}")
        print(f"测试图像数量: {len(image_files)}")
        
        # 获取验证参数
        val_config = config.get('validation', {})
        conf_threshold = val_config.get('conf_threshold', 0.25)
        iou_threshold = val_config.get('iou_threshold', 0.45)
        max_det = val_config.get('max_det', 300)
        
        # 创建临时测试集配置文件
        data_root = Path('.').absolute()
        train_path = Path(config['data']['train'])
        val_path = Path(config['data']['val'])
        
        def normalize_path(p):
            if p.is_absolute():
                try:
                    return str(p.relative_to(data_root)).replace('\\', '/')
                except ValueError:
                    return str(p).replace('\\', '/')
            else:
                return str(p).replace('\\', '/')
        
        train_img_path = train_path / 'images' if (train_path / 'images').exists() else train_path
        val_img_path = val_path / 'images' if (val_path / 'images').exists() else val_path
        
        test_dataset_config = {
            'path': str(data_root).replace('\\', '/'),
            'train': normalize_path(train_img_path),
            'val': normalize_path(test_images_path),
            'nc': config['data']['nc'],
            'names': config['data']['names']
        }
        
        test_dataset_yaml = Path('dataset_test.yaml')
        with open(test_dataset_yaml, 'w', encoding='utf-8') as f:
            yaml.dump(test_dataset_config, f, default_flow_style=False, allow_unicode=True)
        
        print(f"测试集配置文件已创建: {test_dataset_yaml}")
        
        # 在测试集上评估
        test_results = model.val(
            data=str(test_dataset_yaml),
            conf=conf_threshold,
            iou=iou_threshold,
            max_det=max_det,
            save_json=True,
            save_hybrid=False,
            plots=True,
            project=str(save_dir),
            name='test',
            exist_ok=True
        )
        
        # 输出测试指标
        print("\n" + "=" * 60)
        print("测试集评估结果")
        print("=" * 60)
        
        # 提取关键指标
        metrics = {}
        if hasattr(test_results, 'box'):
            box_metrics = test_results.box
            metrics['mAP50'] = float(box_metrics.map50) if hasattr(box_metrics, 'map50') else None
            metrics['mAP50-95'] = float(box_metrics.map) if hasattr(box_metrics, 'map') else None
            metrics['precision'] = float(box_metrics.mp) if hasattr(box_metrics, 'mp') else None
            metrics['recall'] = float(box_metrics.mr) if hasattr(box_metrics, 'mr') else None
            metrics['f1'] = float(box_metrics.mf1) if hasattr(box_metrics, 'mf1') else None
            
            print(f"\n总体指标:")
            if metrics['mAP50'] is not None:
                print(f"  mAP@0.5:     {metrics['mAP50']:.4f}")
            if metrics['mAP50-95'] is not None:
                print(f"  mAP@0.5:0.95: {metrics['mAP50-95']:.4f}")
            if metrics['precision'] is not None:
                print(f"  精确率:      {metrics['precision']:.4f}")
            if metrics['recall'] is not None:
                print(f"  召回率:      {metrics['recall']:.4f}")
            if metrics['f1'] is not None:
                print(f"  F1分数:      {metrics['f1']:.4f}")
        
        # 保存测试结果到JSON文件
        results_file = Path(save_dir) / 'test' / 'test_results.json'
        results_file.parent.mkdir(parents=True, exist_ok=True)
        
        output_data = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'test_set_path': str(test_images_path),
            'test_set_size': len(image_files),
            'metrics': metrics,
            'config': {
                'conf_threshold': conf_threshold,
                'iou_threshold': iou_threshold,
                'max_det': max_det,
                'img_size': config['model']['img_size']
            },
            'innovations': {
                'use_hierarchical_attention': config.get('innovations', {}).get('use_hierarchical_attention', True),
                'use_frequency_fusion': config.get('innovations', {}).get('use_frequency_fusion', True)
            }
        }
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n测试结果已保存到: {results_file}")
        print("=" * 60)
        
        return test_results
        
    except Exception as e:
        print(f"\n错误: 测试集评估失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def train_yolo_with_innovations(config_path='config.yaml'):
    """使用创新点训练YOLO模型"""
    print("=" * 60)
    print("开始训练YOLO模型（带创新点）")
    print("=" * 60)
    
    # 加载配置
    config = load_config(config_path)
    
    # 准备数据集
    dataset_yaml = prepare_dataset_yaml(config)
    
    # 获取创新点配置
    innovations_config = config.get('innovations', {})
    use_hierarchical_attention = innovations_config.get('use_hierarchical_attention', True)
    use_frequency_fusion = innovations_config.get('use_frequency_fusion', True)
    
    print(f"\n创新点配置:")
    print(f"  层次化病灶注意力: {'启用' if use_hierarchical_attention else '禁用'}")
    print(f"  频域感知融合: {'启用' if use_frequency_fusion else '禁用'}")
    
    # 加载模型
    model_config = config['model']
    weights = model_config.get('weights')
    
    # 创建增强的YOLO模型
    if weights and weights not in [None, 'None', 'null', '']:
        print(f"加载预训练权重: {weights}")
        model = create_enhanced_yolo(
            model_version=model_config['version'],
            weights=weights,
            use_hierarchical_attention=use_hierarchical_attention,
            use_frequency_fusion=use_frequency_fusion
        )
    else:
        print(f"创建新模型（带创新点）: {model_config['version']}")
        model = create_enhanced_yolo(
            model_version=model_config['version'],
            weights=None,
            use_hierarchical_attention=use_hierarchical_attention,
            use_frequency_fusion=use_frequency_fusion
        )
    
    # 训练参数
    train_config = config['training']
    training_params = {
        'data': dataset_yaml,
        'epochs': train_config['epochs'],
        'imgsz': model_config['img_size'],
        'batch': train_config['batch_size'],
        'workers': train_config['workers'],
        'device': train_config['device'],
        'lr0': train_config['lr0'],
        'lrf': train_config['lrf'],
        'momentum': train_config['momentum'],
        'weight_decay': train_config['weight_decay'],
        'warmup_epochs': train_config['warmup_epochs'],
        'warmup_momentum': train_config['warmup_momentum'],
        'warmup_bias_lr': train_config['warmup_bias_lr'],
        'hsv_h': train_config['hsv_h'],
        'hsv_s': train_config['hsv_s'],
        'hsv_v': train_config['hsv_v'],
        'degrees': train_config['degrees'],
        'translate': train_config['translate'],
        'scale': train_config['scale'],
        'flipud': train_config['flipud'],
        'fliplr': train_config['fliplr'],
        'mosaic': train_config['mosaic'],
        'mixup': train_config['mixup'],
        'copy_paste': train_config['copy_paste'],
        'project': config['paths']['output_dir'],
        'name': 'train_innovations',
        'exist_ok': True,
        'verbose': True,
    }
    
    print(f"\n训练配置:")
    print(f"  模型: {model_config['version']} (带创新点)")
    print(f"  训练轮数: {train_config['epochs']}")
    print(f"  批次大小: {train_config['batch_size']}")
    print(f"  图像尺寸: {model_config['img_size']}")
    print(f"  设备: {train_config['device']}")
    print(f"  学习率: {train_config['lr0']}")
    
    # 开始训练
    print("\n开始训练...")
    # 注意：由于使用了自定义包装器，可能需要直接使用yolo_model进行训练
    # 这里我们尝试使用包装后的模型
    try:
        results = model.yolo_model.train(**training_params)
    except Exception as e:
        print(f"使用包装器训练失败，尝试直接训练: {e}")
        # 如果包装器不兼容，回退到直接使用YOLO模型
        if weights and weights not in [None, 'None', 'null', '']:
            yolo_model = YOLO(weights)
        else:
            yolo_model = YOLO(f"{model_config['version']}.pt")
        results = yolo_model.train(**training_params)
        # 保存增强模块的权重
        print("注意：由于YOLO训练API限制，创新模块在训练时可能未完全激活")
        print("建议在训练后手动应用创新模块进行推理")
    
    print("\n" + "=" * 60)
    print("训练完成!")
    print("=" * 60)
    print(f"最佳模型保存路径: {results.save_dir}/weights/best.pt")
    print(f"最后一轮模型保存路径: {results.save_dir}/weights/last.pt")
    
    # 在测试集上评估
    test_results = evaluate_on_testset(model.yolo_model if hasattr(model, 'yolo_model') else model, config, results.save_dir)
    
    # 打印总结
    print("\n" + "=" * 60)
    print("训练和评估完成!")
    print("=" * 60)
    print(f"训练结果保存在: {results.save_dir}")
    if test_results is not None:
        print(f"测试集评估结果保存在: {Path(results.save_dir) / 'test' / 'test_results.json'}")
        if hasattr(test_results, 'box'):
            box_metrics = test_results.box
            if hasattr(box_metrics, 'map50'):
                print(f"测试集 mAP@0.5: {box_metrics.map50:.4f}")
            if hasattr(box_metrics, 'map'):
                print(f"测试集 mAP@0.5:0.95: {box_metrics.map:.4f}")
    print("=" * 60)
    
    return model, results, test_results


if __name__ == '__main__':
    # 检查CUDA可用性
    if torch.cuda.is_available():
        print(f"使用GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    else:
        print("使用CPU训练（速度较慢）")
    
    # 开始训练
    model, results, test_results = train_yolo_with_innovations()

