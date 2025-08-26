#!/usr/bin/env python3
"""
测试地理信息特征功能的脚本
"""

import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import logging

# 设置路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wenet.DIMNet import (
    GeographicVAE, 
    GeoFeatureExtractor, 
    CITY_GEO_MAPPING,
    get_city_coordinates,
    normalize_coordinates
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_city_mapping():
    """测试城市映射功能"""
    logger.info("测试城市经纬度映射...")
    
    test_cities = ["Beijing", "Shanghai", "Chengdu", "XiAn", "Harbin"]
    
    for city in test_cities:
        if city in CITY_GEO_MAPPING:
            lat, lng = get_city_coordinates(city)
            norm_lat, norm_lng = normalize_coordinates(lat, lng)
            province = CITY_GEO_MAPPING[city]['province']
            
            logger.info(f"{city}: 原始坐标({lat:.4f}, {lng:.4f}) -> "
                       f"归一化坐标({norm_lat:.4f}, {norm_lng:.4f}) - {province}")
        else:
            logger.warning(f"{city} 不在支持的城市列表中")


def test_geo_vae():
    """测试地理VAE模型"""
    logger.info("测试地理VAE模型...")
    
    # 创建模型
    geo_vae = GeographicVAE(latent_dim=32)
    logger.info(f"模型参数数量: {sum(p.numel() for p in geo_vae.parameters())}")
    
    # 测试前向传播
    test_coords = torch.randn(4, 2)  # 4个样本，2维坐标
    recon_coords, mu, logvar = geo_vae(test_coords)
    
    logger.info(f"输入形状: {test_coords.shape}")
    logger.info(f"重构形状: {recon_coords.shape}")
    logger.info(f"均值形状: {mu.shape}")
    logger.info(f"对数方差形状: {logvar.shape}")
    
    # 测试损失计算
    losses = geo_vae.compute_loss(test_coords, recon_coords, mu, logvar)
    logger.info(f"损失: {losses}")
    
    # 测试城市嵌入获取
    test_city_names = ["Beijing", "Shanghai", "Chengdu"]
    available_cities = [city for city in test_city_names if city in geo_vae.city_to_idx]
    
    if available_cities:
        embeddings = geo_vae.get_city_embedding(available_cities)
        logger.info(f"城市嵌入形状: {embeddings.shape}")
        
        for city, embedding in zip(available_cities, embeddings):
            logger.info(f"{city} 嵌入 (前5维): {embedding[:5].detach().numpy()}")


def test_geo_feature_extractor():
    """测试地理特征提取器"""
    logger.info("测试地理特征提取器...")
    
    # 创建VAE和特征提取器
    geo_vae = GeographicVAE(latent_dim=32)
    geo_extractor = GeoFeatureExtractor(geo_vae, use_pretrained=True)
    
    # 测试城市索引
    test_cities = ["Beijing", "Shanghai", "Chengdu", "XiAn"]
    available_cities = [city for city in test_cities if city in geo_vae.city_to_idx]
    
    if available_cities:
        city_indices = torch.tensor([geo_vae.city_to_idx[city] for city in available_cities])
        
        with torch.no_grad():
            geo_features = geo_extractor(city_indices)
            
        logger.info(f"城市索引: {city_indices}")
        logger.info(f"地理特征形状: {geo_features.shape}")
        
        for i, (city, feature) in enumerate(zip(available_cities, geo_features)):
            logger.info(f"{city} (索引{city_indices[i]}): {feature[:5].numpy()}")


def visualize_city_distribution():
    """可视化城市分布"""
    logger.info("可视化城市地理分布...")
    
    if len(CITY_GEO_MAPPING) == 0:
        logger.warning("没有可用的城市数据")
        return
    
    # 收集所有城市的坐标
    cities = []
    coordinates = []
    provinces = []
    
    for city, info in CITY_GEO_MAPPING.items():
        cities.append(city)
        coordinates.append([info['lat'], info['lng']])
        provinces.append(info['province'])
    
    coordinates = np.array(coordinates)
    
    # 绘制地理分布图
    plt.figure(figsize=(12, 8))
    
    # 按省份着色
    unique_provinces = list(set(provinces))
    colors = plt.cm.tab20(np.linspace(0, 1, len(unique_provinces)))
    province_colors = {province: colors[i] for i, province in enumerate(unique_provinces)}
    
    for i, (city, coord, province) in enumerate(zip(cities, coordinates, provinces)):
        plt.scatter(coord[1], coord[0], 
                   c=[province_colors[province]], 
                   label=province if province not in plt.gca().get_legend_handles_labels()[1] else "",
                   alpha=0.7, s=60)
        
        # 添加城市名称标注
        plt.annotate(city, (coord[1], coord[0]), 
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=8, alpha=0.8)
    
    plt.xlabel('经度 (Longitude)')
    plt.ylabel('纬度 (Latitude)')
    plt.title('Kespeech数据集城市地理分布')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # 保存图片
    plt.savefig('city_geo_distribution.png', dpi=300, bbox_inches='tight')
    logger.info("城市分布图已保存为 city_geo_distribution.png")
    
    return coordinates, cities, provinces


def visualize_geo_features():
    """可视化地理特征的t-SNE降维结果"""
    logger.info("可视化地理特征t-SNE降维...")
    
    # 创建并训练简单的VAE模型
    geo_vae = GeographicVAE(latent_dim=16)  # 较小的维度便于可视化
    
    # 简单训练（少数epoch用于演示）
    optimizer = torch.optim.Adam(geo_vae.parameters(), lr=1e-3)
    train_data = geo_vae.city_coordinates
    
    geo_vae.train()
    for epoch in range(100):
        optimizer.zero_grad()
        recon, mu, logvar = geo_vae(train_data)
        losses = geo_vae.compute_loss(train_data, recon, mu, logvar)
        losses['total_loss'].backward()
        optimizer.step()
        
        if (epoch + 1) % 20 == 0:
            logger.info(f'Epoch {epoch+1}/100, Loss: {losses["total_loss"].item():.4f}')
    
    # 获取所有城市的特征
    geo_vae.eval()
    with torch.no_grad():
        mu, _ = geo_vae.encode(train_data)
        geo_features = mu.numpy()
    
    # t-SNE降维
    if geo_features.shape[0] > 1:
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(geo_features)-1))
        features_2d = tsne.fit_transform(geo_features)
        
        # 可视化
        plt.figure(figsize=(12, 8))
        
        cities = list(CITY_GEO_MAPPING.keys())
        provinces = [CITY_GEO_MAPPING[city]['province'] for city in cities]
        
        unique_provinces = list(set(provinces))
        colors = plt.cm.tab20(np.linspace(0, 1, len(unique_provinces)))
        province_colors = {province: colors[i] for i, province in enumerate(unique_provinces)}
        
        for i, (city, province) in enumerate(zip(cities, provinces)):
            plt.scatter(features_2d[i, 0], features_2d[i, 1],
                       c=[province_colors[province]],
                       label=province if province not in plt.gca().get_legend_handles_labels()[1] else "",
                       alpha=0.7, s=60)
            plt.annotate(city, (features_2d[i, 0], features_2d[i, 1]),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=8, alpha=0.8)
        
        plt.xlabel('t-SNE Dimension 1')
        plt.ylabel('t-SNE Dimension 2') 
        plt.title('城市地理特征t-SNE可视化')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plt.savefig('geo_features_tsne.png', dpi=300, bbox_inches='tight')
        logger.info("地理特征t-SNE图已保存为 geo_features_tsne.png")


def main():
    """主测试函数"""
    logger.info("=" * 60)
    logger.info("开始测试地理信息特征功能")
    logger.info("=" * 60)
    
    # 测试1: 城市映射
    test_city_mapping()
    
    logger.info("-" * 40)
    
    # 测试2: VAE模型
    test_geo_vae()
    
    logger.info("-" * 40)
    
    # 测试3: 特征提取器
    test_geo_feature_extractor()
    
    logger.info("-" * 40)
    
    # 测试4: 可视化
    try:
        visualize_city_distribution()
        visualize_geo_features()
    except Exception as e:
        logger.warning(f"可视化测试跳过（可能缺少matplotlib）: {e}")
    
    logger.info("=" * 60)
    logger.info("所有测试完成!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main() 