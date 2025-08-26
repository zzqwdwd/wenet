#!/usr/bin/env python3
"""
地理信息VAE模型
将离散的城市信息通过VAE编码为连续的地理特征向量
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Dict, List, Optional

from .city_geo_mapping import CITY_GEO_MAPPING, get_city_coordinates, normalize_coordinates


class GeographicVAE(nn.Module):
    """
    地理信息VAE模型
    
    该模型将城市的经纬度坐标编码为潜在的地理特征表示，
    并能够解码回经纬度坐标。
    """
    
    def __init__(
        self,
        input_dim: int = 2,  # 经纬度坐标
        latent_dim: int = 32,  # 潜在特征维度
        hidden_dims: List[int] = [64, 32],
        beta: float = 1.0,  # KL损失权重
    ):
        super(GeographicVAE, self).__init__()
        
        self.latent_dim = latent_dim
        self.beta = beta
        
        # 构建编码器
        encoder_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
            ])
            prev_dim = hidden_dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # 均值和方差网络
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)
        
        # 构建解码器
        decoder_layers = []
        prev_dim = latent_dim
        for hidden_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
            ])
            prev_dim = hidden_dim
        
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        decoder_layers.append(nn.Tanh())  # 输出范围[-1, 1]
        
        self.decoder = nn.Sequential(*decoder_layers)
        
        # 城市到索引的映射
        self.city_to_idx = {city: idx for idx, city in enumerate(CITY_GEO_MAPPING.keys())}
        self.idx_to_city = {idx: city for city, idx in self.city_to_idx.items()}
        self.num_cities = len(CITY_GEO_MAPPING)
        
        # 预计算所有城市的归一化坐标
        self._precompute_city_coordinates()
        
    def _precompute_city_coordinates(self):
        """预计算所有城市的归一化坐标"""
        coordinates = []
        for city in self.city_to_idx.keys():
            lat, lng = get_city_coordinates(city)
            norm_lat, norm_lng = normalize_coordinates(lat, lng)
            coordinates.append([norm_lat, norm_lng])
        
        self.register_buffer('city_coordinates', torch.tensor(coordinates, dtype=torch.float32))
    
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        编码器: 将经纬度坐标编码为潜在特征的均值和对数方差
        
        Args:
            x (torch.Tensor): 归一化的经纬度坐标 (batch_size, 2)
        
        Returns:
            tuple: (mu, logvar)
        """
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        重参数化技巧
        
        Args:
            mu (torch.Tensor): 均值
            logvar (torch.Tensor): 对数方差
        
        Returns:
            torch.Tensor: 采样的潜在向量
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        解码器: 将潜在特征解码为经纬度坐标
        
        Args:
            z (torch.Tensor): 潜在特征向量 (batch_size, latent_dim)
        
        Returns:
            torch.Tensor: 重构的归一化经纬度坐标 (batch_size, 2)
        """
        return self.decoder(z)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x (torch.Tensor): 输入的归一化经纬度坐标 (batch_size, 2)
        
        Returns:
            tuple: (重构坐标, mu, logvar)
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar
    
    def get_city_embedding(self, city_names: List[str]) -> torch.Tensor:
        """
        获取城市的地理特征嵌入
        
        Args:
            city_names (List[str]): 城市名称列表
        
        Returns:
            torch.Tensor: 城市的地理特征嵌入 (len(city_names), latent_dim)
        """
        coordinates = []
        for city in city_names:
            if city in self.city_to_idx:
                idx = self.city_to_idx[city]
                coordinates.append(self.city_coordinates[idx].unsqueeze(0))
            else:
                # 对于未知城市，使用零向量
                coordinates.append(torch.zeros(1, 2, device=self.city_coordinates.device))
        
        x = torch.cat(coordinates, dim=0)
        with torch.no_grad():
            mu, _ = self.encode(x)
        
        return mu
    
    def compute_loss(self, x: torch.Tensor, x_recon: torch.Tensor, 
                     mu: torch.Tensor, logvar: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        计算VAE损失
        
        Args:
            x (torch.Tensor): 原始输入
            x_recon (torch.Tensor): 重构输出
            mu (torch.Tensor): 编码均值
            logvar (torch.Tensor): 编码对数方差
        
        Returns:
            Dict[str, torch.Tensor]: 包含各项损失的字典
        """
        # 重构损失 (MSE)
        recon_loss = F.mse_loss(x_recon, x, reduction='mean')
        
        # KL散度损失
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
        
        # 总损失
        total_loss = recon_loss + self.beta * kl_loss
        
        return {
            'total_loss': total_loss,
            'recon_loss': recon_loss,
            'kl_loss': kl_loss
        }


class GeoFeatureExtractor(nn.Module):
    """
    地理特征提取器
    
    将城市名称或城市索引转换为地理特征向量
    """
    
    def __init__(self, geo_vae: GeographicVAE, use_pretrained: bool = True):
        super(GeoFeatureExtractor, self).__init__()
        
        self.geo_vae = geo_vae
        self.latent_dim = geo_vae.latent_dim
        
        if use_pretrained:
            # 冻结VAE参数
            for param in self.geo_vae.parameters():
                param.requires_grad = False
        
        # 城市嵌入查找表 (备用方案)
        self.city_embedding = nn.Embedding(geo_vae.num_cities, self.latent_dim)
    
    def forward(self, city_indices: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            city_indices (torch.Tensor): 城市索引 (batch_size,)
        
        Returns:
            torch.Tensor: 地理特征向量 (batch_size, latent_dim)
        """
        batch_size = city_indices.size(0)
        device = city_indices.device
        
        # 方法1: 使用VAE编码
        coordinates = self.geo_vae.city_coordinates[city_indices]  # (batch_size, 2)
        with torch.no_grad():
            mu, _ = self.geo_vae.encode(coordinates)
        
        # 方法2: 直接嵌入查找 (作为补充)
        embedded = self.city_embedding(city_indices)
        
        # 组合两种特征
        combined_features = mu + embedded
        
        return combined_features


def train_geo_vae(
    geo_vae: GeographicVAE, 
    num_epochs: int = 1000,
    lr: float = 1e-3,
    batch_size: int = 32,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
) -> GeographicVAE:
    """
    训练地理VAE模型
    
    Args:
        geo_vae (GeographicVAE): VAE模型
        num_epochs (int): 训练轮数
        lr (float): 学习率
        batch_size (int): 批次大小
        device (str): 设备
    
    Returns:
        GeographicVAE: 训练好的模型
    """
    geo_vae = geo_vae.to(device)
    optimizer = torch.optim.Adam(geo_vae.parameters(), lr=lr)
    
    # 准备训练数据 (所有城市的坐标)
    train_data = geo_vae.city_coordinates.to(device)
    
    geo_vae.train()
    for epoch in range(num_epochs):
        # 随机采样批次
        indices = torch.randperm(len(train_data))[:batch_size]
        batch_data = train_data[indices]
        
        optimizer.zero_grad()
        
        # 前向传播
        x_recon, mu, logvar = geo_vae(batch_data)
        
        # 计算损失
        losses = geo_vae.compute_loss(batch_data, x_recon, mu, logvar)
        
        # 反向传播
        losses['total_loss'].backward()
        optimizer.step()
        
        # 打印日志
        if (epoch + 1) % 100 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], '
                  f'Total Loss: {losses["total_loss"].item():.4f}, '
                  f'Recon Loss: {losses["recon_loss"].item():.4f}, '
                  f'KL Loss: {losses["kl_loss"].item():.4f}')
    
    return geo_vae


if __name__ == "__main__":
    # 测试代码
    print("创建地理VAE模型...")
    geo_vae = GeographicVAE(latent_dim=32)
    print(f"模型参数数量: {sum(p.numel() for p in geo_vae.parameters())}")
    
    # 测试模型
    print("\n测试模型...")
    test_cities = ["Beijing", "Shanghai", "Guangzhou", "Shenzhen"]
    available_cities = [city for city in test_cities if city in geo_vae.city_to_idx]
    
    if available_cities:
        embeddings = geo_vae.get_city_embedding(available_cities)
        print(f"城市嵌入形状: {embeddings.shape}")
        
        for city, embedding in zip(available_cities, embeddings):
            print(f"{city}: {embedding[:5].detach().numpy()}")  # 只显示前5维
    
    print("\n训练模型...")
    trained_vae = train_geo_vae(geo_vae, num_epochs=200, batch_size=16)
    
    print("\n训练完成!") 