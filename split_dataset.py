"""
数据集划分脚本
将原始数据集划分为训练集、验证集和测试集
支持YOLO格式标签
"""

import shutil
import random
from pathlib import Path
from collections import defaultdict
import json
from datetime import datetime
import argparse


def find_corresponding_label(image_file, label_dir=None, label_ext='.txt'):
    """
    查找对应的标签文件
    
    Args:
        image_file: 图像文件路径
        label_dir: 标签目录路径
        label_ext: 标签文件扩展名
    
    Returns:
        标签文件路径，如果不存在则返回None
    """
    if label_dir is None:
        return None
    
    label_dir = Path(label_dir)
    image_stem = image_file.stem
    
    # 尝试多种可能的标签文件名
    possible_names = [
        label_dir / f"{image_stem}{label_ext}",
        label_dir / f"{image_file.name.replace(image_file.suffix, label_ext)}",
    ]
    
    for possible_name in possible_names:
        if possible_name.exists():
            return possible_name
    
    return None


def validate_yolo_label(label_file):
    """
    验证YOLO格式标签文件
    
    Args:
        label_file: 标签文件路径
    
    Returns:
        bool: 标签文件是否有效
    """
    try:
        with open(label_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split()
            if len(parts) < 5:
                return False
            
            try:
                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                
                # 验证值是否在有效范围内
                if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 
                        0 <= width <= 1 and 0 <= height <= 1):
                    return False
            except ValueError:
                return False
        
        return True
    except Exception:
        return False


def get_label_classes(label_file):
    """
    从标签文件中提取类别ID
    
    Args:
        label_file: 标签文件路径
    
    Returns:
        set: 类别ID集合
    """
    classes = set()
    try:
        with open(label_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split()
                    if len(parts) >= 5:
                        try:
                            class_id = int(parts[0])
                            classes.add(class_id)
                        except ValueError:
                            pass
    except Exception:
        pass
    return classes


def split_dataset(
    source_images_dir,
    source_labels_dir,
    output_path,
    train_ratio=0.7,
    val_ratio=0.2,
    test_ratio=0.1,
    seed=42,
    stratify_by_class=False
):
    """
    划分数据集
    
    Args:
        source_images_dir: 源图像目录
        source_labels_dir: 源标签目录
        output_path: 输出目录
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
        seed: 随机种子
        stratify_by_class: 是否按类别分层划分
    """
    source_images_dir = Path(source_images_dir)
    source_labels_dir = Path(source_labels_dir) if source_labels_dir else None
    output_path = Path(output_path)
    
    # 验证比例
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("训练集、验证集和测试集的比例之和必须等于1.0")
    
    # 设置随机种子
    random.seed(seed)
    
    # 获取所有图像文件
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(source_images_dir.glob(f'*{ext}')))
        image_files.extend(list(source_images_dir.glob(f'*{ext.upper()}')))
    
    # 去重并排序
    image_files = sorted(set(image_files))
    print(f"找到 {len(image_files)} 个图像文件")
    
    # 验证图像-标签对
    valid_pairs = []
    missing_labels = []
    invalid_labels = []
    class_counts = defaultdict(int)
    
    for img_file in image_files:
        if source_labels_dir:
            label_file = find_corresponding_label(img_file, source_labels_dir)
            if label_file is None:
                missing_labels.append(img_file.name)
                continue
            
            if not validate_yolo_label(label_file):
                invalid_labels.append(img_file.name)
                continue
            
            # 统计类别
            classes = get_label_classes(label_file)
            for cls in classes:
                class_counts[cls] += 1
        else:
            label_file = None
        
        valid_pairs.append((img_file, label_file))
    
    print(f"有效图像-标签对: {len(valid_pairs)}")
    if missing_labels:
        print(f"警告: {len(missing_labels)} 个图像文件缺少对应的标签文件")
    if invalid_labels:
        print(f"警告: {len(invalid_labels)} 个图像文件的标签格式无效")
    
    # 划分数据集
    if stratify_by_class and class_counts:
        # 按类别分层划分
        class_pairs = defaultdict(list)
        for pair in valid_pairs:
            if pair[1]:
                classes = get_label_classes(pair[1])
                for cls in classes:
                    class_pairs[cls].append(pair)
        
        train_pairs = []
        val_pairs = []
        test_pairs = []
        
        for cls, pairs in class_pairs.items():
            random.shuffle(pairs)
            n = len(pairs)
            n_train = int(n * train_ratio)
            n_val = int(n * val_ratio)
            
            train_pairs.extend(pairs[:n_train])
            val_pairs.extend(pairs[n_train:n_train + n_val])
            test_pairs.extend(pairs[n_train + n_val:])
        
        # 去重（因为一个图像可能包含多个类别）
        train_pairs = list(set(train_pairs))
        val_pairs = list(set(val_pairs))
        test_pairs = list(set(test_pairs))
    else:
        # 随机划分
        random.shuffle(valid_pairs)
        n = len(valid_pairs)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        
        train_pairs = valid_pairs[:n_train]
        val_pairs = valid_pairs[n_train:n_train + n_val]
        test_pairs = valid_pairs[n_train + n_val:]
    
    print(f"\n数据集划分结果:")
    print(f"  训练集: {len(train_pairs)} 张")
    print(f"  验证集: {len(val_pairs)} 张")
    print(f"  测试集: {len(test_pairs)} 张")
    
    # 创建输出目录
    splits = {
        'train': train_pairs,
        'val': val_pairs,
        'test': test_pairs
    }
    
    for split_name, pairs in splits.items():
        split_images_dir = output_path / split_name / 'images'
        split_labels_dir = output_path / split_name / 'labels'
        split_images_dir.mkdir(parents=True, exist_ok=True)
        split_labels_dir.mkdir(parents=True, exist_ok=True)
        
        for img_file, label_file in pairs:
            # 复制图像
            shutil.copy2(img_file, split_images_dir / img_file.name)
            
            # 复制标签
            if label_file:
                shutil.copy2(label_file, split_labels_dir / label_file.name)
    
    # 保存划分信息
    split_info = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'source_images_dir': str(source_images_dir),
        'source_labels_dir': str(source_labels_dir) if source_labels_dir else None,
        'output_dir': str(output_path.absolute()),
        'train_ratio': train_ratio,
        'val_ratio': val_ratio,
        'test_ratio': test_ratio,
        'seed': seed,
        'stratify_by_class': stratify_by_class,
        'total_images': len(valid_pairs),
        'train_count': len(train_pairs),
        'val_count': len(val_pairs),
        'test_count': len(test_pairs),
        'class_counts': dict(class_counts) if class_counts else {},
        'missing_labels': len(missing_labels),
        'invalid_labels': len(invalid_labels) if invalid_labels else 0
    }
    
    info_file = output_path / 'split_info.json'
    with open(info_file, 'w', encoding='utf-8') as f:
        json.dump(split_info, f, indent=2, ensure_ascii=False)
    
    print(f"\n数据集划分完成!")
    print(f"输出目录: {output_path.absolute()}")
    print(f"划分信息已保存到: {info_file}")


def main():
    parser = argparse.ArgumentParser(description='划分数据集为训练集、验证集和测试集')
    parser.add_argument(
        '--source-images',
        type=str,
        default='dataset/data',
        help='源图像目录 (默认: dataset/data)'
    )
    parser.add_argument(
        '--source-labels',
        type=str,
        default='dataset/labels_yolo',
        help='源标签目录 (默认: dataset/labels_yolo)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='data',
        help='输出目录 (默认: data)'
    )
    parser.add_argument(
        '--train-ratio',
        type=float,
        default=0.7,
        help='训练集比例 (默认: 0.7)'
    )
    parser.add_argument(
        '--val-ratio',
        type=float,
        default=0.2,
        help='验证集比例 (默认: 0.2)'
    )
    parser.add_argument(
        '--test-ratio',
        type=float,
        default=0.1,
        help='测试集比例 (默认: 0.1)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='随机种子 (默认: 42)'
    )
    parser.add_argument(
        '--stratify',
        action='store_true',
        help='按类别分层划分'
    )
    
    args = parser.parse_args()
    
    split_dataset(
        source_images_dir=args.source_images,
        source_labels_dir=args.source_labels,
        output_path=args.output,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        stratify_by_class=args.stratify
    )


if __name__ == '__main__':
    main()

