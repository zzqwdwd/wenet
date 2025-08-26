# DIMNet地理信息特征集成

本文档描述了如何在DIMNet模型中集成kespeech数据集的说话者城市信息，通过VAE将离散城市映射为连续特征，并引入到expression_habit模块中。

## 功能概述

### 核心特性
- **城市地理映射**：支持kespeech数据集中26个城市的经纬度映射
- **VAE特征编码**：使用变分自编码器将离散城市信息映射为连续地理特征
- **Expression Habit集成**：在expression_habit模块中融合地理信息特征
- **端到端训练**：支持地理特征与主模型的联合优化

### 支持的城市
包括kespeech数据集中的所有城市：银川、哈尔滨、南京、廊坊、成都、大连等26个城市，涵盖中国8个方言区。

## 文件结构

```
wenet/DIMNet/
├── city_geo_mapping.py          # 城市经纬度映射表
├── geo_vae.py                   # 地理信息VAE模型
├── expression_habits.py         # 修改后的表达习惯模块（集成地理特征）
├── model.py                     # 修改后的DIMNet主模型
├── train_with_geo.py            # 地理特征训练示例脚本
├── test_geo_features.py         # 地理特征测试脚本
├── __init__.py                  # 模块导出
└── README_geo_features.md       # 本文档

kespeech/local/
├── make_raw_list_with_geo.py    # 集成地理信息的数据处理脚本
└── ...

kespeech/conf/
├── train_dimnet_with_geo.yaml   # 地理特征训练配置文件
└── ...
```

## 使用步骤

### 1. 数据预处理

使用新的数据处理脚本生成包含地理信息的训练数据：

```bash
cd kespeech/local
python make_raw_list_with_geo.py \
    --spk2city_file ../../Metadata/Metadata/spk2city \
    wav.scp text utt2subdialect utt2dur utt2spk spk2age spk2gender \
    train_geo.jsonl
```

生成的数据将包含以下字段：
- `city`: 城市名称
- `city_idx`: 城市索引
- `city_lat`: 城市纬度
- `city_lng`: 城市经度

### 2. 训练地理VAE模型

首先训练地理信息VAE模型：

```bash
cd wenet/DIMNet
python train_with_geo.py \
    --config ../../kespeech/conf/train_dimnet_with_geo.yaml \
    --data-list path/to/train_geo.jsonl \
    --model-dir ./geo_models \
    --geo-latent-dim 32
```

这将：
1. 训练一个32维的地理VAE模型
2. 创建地理特征提取器
3. 保存预训练模型和配置

### 3. 主模型训练

使用集成了地理特征的配置文件训练主模型：

```bash
python -m wenet.bin.train \
    --config kespeech/conf/train_dimnet_with_geo.yaml \
    --data_type raw \
    --train_data path/to/train_geo.jsonl \
    --cv_data path/to/cv_geo.jsonl \
    --model_dir exp/dimnet_with_geo
```

## 技术细节

### 地理特征编码

1. **坐标归一化**：将经纬度坐标归一化到[-1,1]范围
   ```python
   # 中国大陆范围: 纬度18-54°, 经度73-135°
   normalized_lat = 2 * (lat - 18) / (54 - 18) - 1
   normalized_lng = 2 * (lng - 73) / (135 - 73) - 1
   ```

2. **VAE架构**：
   - 编码器：2维输入 → 64 → 32 → 潜在维度（默认32维）
   - 解码器：潜在维度 → 32 → 64 → 2维输出
   - 损失：重构损失（MSE）+ KL散度损失

3. **特征融合**：在expression_habit模块中通过注意力机制融合地理特征
   ```python
   # 地理特征扩展到序列长度
   geo_expanded = geo_features.unsqueeze(1).expand(batch_size, seq_len, -1)
   # 特征拼接
   combined_feats = torch.cat([encoder_out, geo_expanded], dim=-1)
   # 注意力融合
   fused_feats = geo_attention(combined_feats)
   ```

### 配置参数

主要配置参数（在`train_dimnet_with_geo.yaml`中）：

```yaml
expression_habit_conf:
    use_geo_features: true      # 启用地理特征
    geo_feature_dim: 32         # 地理特征维度
    
dataset_conf:
    geo_conf:
        enable_geo_features: true
        geo_latent_dim: 32
        spk2city_file: "path/to/spk2city"
        
geo_features:
    vae_training:
        num_epochs: 500
        lr: 0.001
        beta: 1.0
```

## 测试和验证

### 功能测试

运行综合测试脚本：

```bash
cd wenet/DIMNet
python test_geo_features.py
```

该脚本将测试：
- 城市经纬度映射
- VAE模型前向传播
- 地理特征提取
- 可视化功能（如果可用）

### 可视化分析

如果安装了matplotlib和sklearn，可以生成：
- 城市地理分布图：`city_geo_distribution.png`
- 地理特征t-SNE降维图：`geo_features_tsne.png`

## 性能和效果

### 预期改进

1. **方言识别准确率提升**：地理信息有助于区分不同地区的方言特征
2. **说话人适应性增强**：地理特征提供额外的说话人上下文信息
3. **表达习惯建模优化**：地理位置与表达习惯存在相关性

### 计算开销

- 地理VAE模型：~10K参数，训练时间<1分钟
- 推理开销：每批次增加<1ms
- 内存开销：32维特征，忽略不计

## 故障排除

### 常见问题

1. **城市不存在警告**：
   ```
   WARNING: City 'Unknown' not found in mapping
   ```
   - 解决：检查spk2city映射文件，或在city_geo_mapping.py中添加新城市

2. **地理特征维度不匹配**：
   ```
   ERROR: Expected geo_feature_dim=32, got 16
   ```
   - 解决：确保VAE潜在维度与配置文件中geo_feature_dim一致

3. **VAE训练收敛慢**：
   - 调整学习率或beta参数
   - 增加训练轮数
   - 检查数据归一化

### 调试选项

在配置文件中启用调试选项：

```yaml
geo_features:
    visualization:
        log_city_distribution: true    # 记录城市分布
        save_geo_embeddings: true      # 保存地理嵌入
```

## 扩展和定制

### 添加新城市

1. 在`city_geo_mapping.py`中添加城市信息：
   ```python
   "NewCity": {"lat": xx.xxxx, "lng": xxx.xxxx, "province": "省份"}
   ```

2. 更新spk2city映射文件

3. 重新训练VAE模型

### 调整VAE架构

修改`geo_vae.py`中的网络结构：
```python
GeographicVAE(
    latent_dim=64,              # 增加潜在维度
    hidden_dims=[128, 64],      # 调整隐藏层
    beta=2.0                    # 调整KL权重
)
```

### 集成其他地理信息

可以扩展地理特征，包括：
- 海拔高度
- 气候类型
- 人口密度
- 经济发展水平

## 参考文献

1. Kingma, D.P. & Welling, M. Auto-Encoding Variational Bayes. ICLR 2014.
2. 中国方言地理信息系统相关研究
3. Kespeech数据集技术报告 