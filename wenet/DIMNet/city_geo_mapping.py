#!/usr/bin/env python3
"""
城市经纬度映射表
基于kespeech数据集中的城市信息，提供城市到经纬度的映射
"""

# 基于kespeech数据集中的城市，手工整理的经纬度信息
CITY_GEO_MAPPING = {
    "Yinchuan": {"lat": 38.4872, "lng": 106.2309, "province": "宁夏"},      # 银川
    "Harbin": {"lat": 45.7732, "lng": 126.6339, "province": "黑龙江"},       # 哈尔滨
    "Nanjing": {"lat": 32.0603, "lng": 118.7969, "province": "江苏"},       # 南京
    "Langfang": {"lat": 39.5209, "lng": 116.7037, "province": "河北"},      # 廊坊
    "Chengdu": {"lat": 30.6573, "lng": 104.0665, "province": "四川"},       # 成都
    "Dalian": {"lat": 38.9140, "lng": 121.6147, "province": "辽宁"},        # 大连
    "Yantai": {"lat": 37.4638, "lng": 121.4478, "province": "山东"},        # 烟台
    "XiAn": {"lat": 34.2744, "lng": 108.8892, "province": "陕西"},          # 西安
    "Qingdao": {"lat": 36.0671, "lng": 120.3826, "province": "山东"},       # 青岛
    "Zhengzhou": {"lat": 34.7466, "lng": 113.6253, "province": "河南"},     # 郑州
    "Shijiazhuang": {"lat": 38.0428, "lng": 114.5149, "province": "河北"},  # 石家庄
    "Changchun": {"lat": 43.8175, "lng": 125.3235, "province": "吉林"},     # 长春
    "Xingtai": {"lat": 37.0682, "lng": 114.5045, "province": "河北"},       # 邢台
    "Baoding": {"lat": 38.8738, "lng": 115.4648, "province": "河北"},       # 保定
    "Hefei": {"lat": 31.8483, "lng": 117.2725, "province": "安徽"},         # 合肥
    "Lanzhou": {"lat": 36.0611, "lng": 103.8343, "province": "甘肃"},       # 兰州
    "Shenyang": {"lat": 41.8057, "lng": 123.4315, "province": "辽宁"},      # 沈阳
    "Chengde": {"lat": 40.9543, "lng": 117.9342, "province": "河北"},       # 承德
    "Zhongwei": {"lat": 37.5143, "lng": 105.1895, "province": "宁夏"},      # 中卫
    "Chifeng": {"lat": 42.2684, "lng": 118.9564, "province": "内蒙古"},     # 赤峰
    "Guiyang": {"lat": 26.6470, "lng": 106.6302, "province": "贵州"},       # 贵阳
    "Kunming": {"lat": 25.0433, "lng": 102.7061, "province": "云南"},       # 昆明
    "Chongqing": {"lat": 29.5647, "lng": 106.5507, "province": "重庆"},     # 重庆
    "Jinan": {"lat": 36.6512, "lng": 117.1201, "province": "山东"},         # 济南
    "Beijing": {"lat": 39.9042, "lng": 116.4074, "province": "北京"},       # 北京
    "Chaoyang": {"lat": 41.5718, "lng": 120.4519, "province": "辽宁"},      # 朝阳
}

def get_city_coordinates(city_name):
    """
    获取城市的经纬度坐标
    
    Args:
        city_name (str): 城市名称
    
    Returns:
        tuple: (纬度, 经度) 或 (None, None) 如果城市不存在
    """
    if city_name in CITY_GEO_MAPPING:
        city_info = CITY_GEO_MAPPING[city_name]
        return city_info["lat"], city_info["lng"]
    else:
        return None, None

def get_city_province(city_name):
    """
    获取城市所在省份
    
    Args:
        city_name (str): 城市名称
    
    Returns:
        str: 省份名称，如果城市不存在则返回None
    """
    if city_name in CITY_GEO_MAPPING:
        return CITY_GEO_MAPPING[city_name]["province"]
    else:
        return None

def get_all_cities():
    """
    获取所有支持的城市列表
    
    Returns:
        list: 城市名称列表
    """
    return list(CITY_GEO_MAPPING.keys())

def normalize_coordinates(lat, lng):
    """
    将经纬度坐标归一化到[-1, 1]范围
    中国大陆范围大约: 纬度18-54, 经度73-135
    
    Args:
        lat (float): 纬度
        lng (float): 经度
    
    Returns:
        tuple: (归一化纬度, 归一化经度)
    """
    # 中国大陆经纬度范围
    lat_min, lat_max = 18.0, 54.0
    lng_min, lng_max = 73.0, 135.0
    
    # 归一化到[-1, 1]
    normalized_lat = 2 * (lat - lat_min) / (lat_max - lat_min) - 1
    normalized_lng = 2 * (lng - lng_min) / (lng_max - lng_min) - 1
    
    return normalized_lat, normalized_lng

if __name__ == "__main__":
    # 测试代码
    print("支持的城市数量:", len(CITY_GEO_MAPPING))
    print("所有城市:")
    for city in get_all_cities():
        lat, lng = get_city_coordinates(city)
        province = get_city_province(city)
        norm_lat, norm_lng = normalize_coordinates(lat, lng)
        print(f"{city}: ({lat:.4f}, {lng:.4f}) -> ({norm_lat:.4f}, {norm_lng:.4f}) - {province}") 