#!/usr/bin/env python3
"""
使用地理信息特征训练DIMNet模型的示例脚本
"""

import os
import sys
import argparse
import torch
from torch.utils.data import DataLoader
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 添加路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wenet.DIMNet import GeographicVAE, GeoFeatureExtractor, CITY_GEO_MAPPING
from wenet.DIMNet.geo_vae import train_geo_vae
from wenet.dataset import Dataset
from wenet.dataset.processor import add_geo_features_to_batch


def create_geo_vae_model(latent_dim=32, device='cuda'):
    """
    创建并训练地理VAE模型
    
    Args:
        latent_dim: 潜在特征维度
        device: 设备
    
    Returns:
        训练好的GeographicVAE模型
    """
    logger.info("创建地理VAE模型...")
    geo_vae = GeographicVAE(latent_dim=latent_dim)
    
    logger.info(f"开始训练地理VAE模型，参数数量: {sum(p.numel() for p in geo_vae.parameters())}")
    trained_geo_vae = train_geo_vae(
        geo_vae, 
        num_epochs=500,
        lr=1e-3,
        batch_size=len(CITY_GEO_MAPPING),  # 使用所有城市作为一个批次
        device=device
    )
    
    return trained_geo_vae


def create_data_loader_with_geo(data_list_file, tokenizer, config, geo_feature_extractor=None):
    """
    创建包含地理信息的数据加载器
    
    Args:
        data_list_file: 数据列表文件
        tokenizer: 分词器
        config: 配置
        geo_feature_extractor: 地理特征提取器
    
    Returns:
        DataLoader
    """
    logger.info("创建数据加载器...")
    
    # 创建数据集
    dataset = Dataset(
        data_type='raw',
        data_list_file=data_list_file,
        tokenizer=tokenizer,
        conf=config.get('dataset_conf', {}),
        partition=True
    )
    
    # 如果有地理特征提取器，处理地理信息
    if geo_feature_extractor:
        def batch_process_with_geo(batch):
            # 原始批处理
            processed_batch = batch
            # 添加地理特征
            geo_batch = add_geo_features_to_batch(processed_batch, geo_feature_extractor)
            return geo_batch
        
        # 这里需要在数据集处理流水线中集成地理特征处理
        # 实际实现中需要修改wenet/dataset/dataset.py
    
    return dataset


def main():
    parser = argparse.ArgumentParser(description='Train DIMNet with geographic features')
    parser.add_argument('--config', required=True, help='配置文件路径')
    parser.add_argument('--data-list', required=True, help='训练数据列表文件')
    parser.add_argument('--model-dir', required=True, help='模型保存目录')
    parser.add_argument('--geo-latent-dim', type=int, default=32, help='地理特征潜在维度')
    parser.add_argument('--device', default='cuda', help='设备')
    
    args = parser.parse_args()
    
    # 检查设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")
    
    # 创建输出目录
    os.makedirs(args.model_dir, exist_ok=True)
    
    # Step 1: 创建并训练地理VAE模型
    logger.info("=" * 50)
    logger.info("步骤1: 训练地理VAE模型")
    logger.info("=" * 50)
    
    geo_vae = create_geo_vae_model(
        latent_dim=args.geo_latent_dim,
        device=device
    )
    
    # 保存地理VAE模型
    geo_vae_path = os.path.join(args.model_dir, 'geo_vae.pt')
    torch.save(geo_vae.state_dict(), geo_vae_path)
    logger.info(f"地理VAE模型已保存到: {geo_vae_path}")
    
    # Step 2: 创建地理特征提取器
    logger.info("=" * 50)
    logger.info("步骤2: 创建地理特征提取器")
    logger.info("=" * 50)
    
    geo_feature_extractor = GeoFeatureExtractor(geo_vae, use_pretrained=True)
    geo_feature_extractor = geo_feature_extractor.to(device)
    
    # Step 3: 测试地理特征提取
    logger.info("=" * 50)
    logger.info("步骤3: 测试地理特征提取")
    logger.info("=" * 50)
    
    # 测试几个城市
    test_cities = ["Beijing", "Shanghai", "Chengdu", "XiAn"]
    available_test_cities = [city for city in test_cities if city in geo_vae.city_to_idx]
    
    if available_test_cities:
        logger.info(f"测试城市: {available_test_cities}")
        city_indices = torch.tensor([geo_vae.city_to_idx[city] for city in available_test_cities])
        city_indices = city_indices.to(device)
        
        with torch.no_grad():
            geo_features = geo_feature_extractor(city_indices)
            logger.info(f"地理特征形状: {geo_features.shape}")
            
            for city, feature in zip(available_test_cities, geo_features):
                logger.info(f"{city}: {feature[:5].cpu().numpy()}")  # 显示前5维
    
    # Step 4: 显示如何在训练中使用
    logger.info("=" * 50)
    logger.info("步骤4: 训练配置示例")
    logger.info("=" * 50)
    
    logger.info("修改后的expression_habit_conf配置应该包含:")
    logger.info({
        "output_size": 256,
        "attention_heads": 4,
        "linear_units": 2048,
        "num_blocks": 6,
        "dropout_rate": 0.1,
        "positional_dropout_rate": 0.1,
        "attention_dropout_rate": 0.0,
        "input_layer": "linear",
        "normalize_before": True,
        "num_classes": 30,
        # 新增地理信息相关配置
        "use_geo_features": True,
        "geo_feature_dim": args.geo_latent_dim,
    })
    
    logger.info("\n数据处理时需要使用kespeech/local/make_raw_list_with_geo.py脚本")
    logger.info("该脚本会自动添加city, city_idx, city_lat, city_lng字段到数据中")
    
    # Step 5: 保存配置信息
    config_info = {
        'geo_latent_dim': args.geo_latent_dim,
        'geo_vae_path': geo_vae_path,
        'city_mapping': geo_vae.city_to_idx,
        'available_cities': list(CITY_GEO_MAPPING.keys()),
        'num_cities': len(CITY_GEO_MAPPING)
    }
    
    config_path = os.path.join(args.model_dir, 'geo_config.json')
    import json
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config_info, f, indent=2, ensure_ascii=False)
    
    logger.info(f"地理信息配置已保存到: {config_path}")
    
    logger.info("=" * 50)
    logger.info("地理信息特征集成完成!")
    logger.info("=" * 50)
    logger.info("下一步:")
    logger.info("1. 使用kespeech/local/make_raw_list_with_geo.py重新生成训练数据")
    logger.info("2. 修改训练配置文件，添加地理信息相关配置")
    logger.info("3. 使用修改后的DIMNet模型进行训练")


if __name__ == "__main__":
    main() 