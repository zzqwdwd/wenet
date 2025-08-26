#!/usr/bin/env python3

import argparse
import json
import sys
import os

import numpy as np

# 添加wenet模块路径
sys.path.append(os.path.join(os.path.dirname(__file__), '../../'))

# 导入地理信息处理模块
try:
    from wenet.DIMNet.city_geo_mapping import get_city_coordinates, CITY_GEO_MAPPING
    GEO_AVAILABLE = True
except ImportError:
    print("Warning: Geographic features not available. Please check DIMNet installation.")
    GEO_AVAILABLE = False


def load_spk2city_mapping(spk2city_file):
    """加载说话者到城市的映射"""
    spk2city = {}
    if os.path.exists(spk2city_file):
        with open(spk2city_file, "r", encoding="utf8") as f:
            for line in f:
                arr = line.strip().split(maxsplit=1)
                if len(arr) == 2:
                    speaker_id, city = arr
                    spk2city[speaker_id] = city
    return spk2city


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate dataset with geographic features")
    parser.add_argument("--segments", default=None, help="segments file")
    parser.add_argument("wav_file", help="wav file")
    parser.add_argument("text_file", help="text file")
    parser.add_argument("utt2subdialect_file", help="utt2subdialect file")
    parser.add_argument("utt2dur_file", help="utt2dur file")
    parser.add_argument("utt2spk_file", help="utt2spk file")
    parser.add_argument("spk2age_file", help="spk2age file")
    parser.add_argument("spk2gender_file", help="spk2gender file")
    parser.add_argument("--spk2city_file", default="../../Metadata/Metadata/spk2city", 
                        help="speaker to city mapping file")
    parser.add_argument("output_file", help="output list file")
    args = parser.parse_args()

    # 加载说话者到城市的映射
    spk2city = load_spk2city_mapping(args.spk2city_file)
    print(f"Loaded {len(spk2city)} speaker-city mappings")

    # 年龄分3个桶
    spk2age_label = {}
    with open(args.spk2age_file, "r", encoding="utf8") as spk2age:
        ages = []
        for line in spk2age:
            arr = line.strip().split(maxsplit=1)
            key = arr[0]
            age = int(arr[1]) if len(arr) > 1 else 0
            ages.append(age)
        age_bins = np.percentile(np.sort(ages), [33, 66])
        spk2age.seek(0)
        for line in spk2age:
            arr = line.strip().split(maxsplit=1)
            key = arr[0]
            age = int(arr[1]) if len(arr) > 1 else 0
            age_label = np.digitize(age, age_bins).tolist()
            spk2age_label[key] = age_label

    spk2gender_label = {}
    with open(args.spk2gender_file, "r", encoding="utf8") as spk2gender:
        for spk2gender_line in spk2gender:
            arr = spk2gender_line.strip().split(maxsplit=1)
            key = arr[0]
            gender = arr[1] if len(arr) > 1 else ""
            gender = 1 if gender == "Male" else 0
            spk2gender_label[key] = gender

    # 语速分5个桶
    utt2speed_label = {}
    with open(args.utt2dur_file, "r", encoding="utf8") as utt2dur, open(
        args.text_file, "r", encoding="utf8"
    ) as text:
        speeds = []
        for utt2dur_line, text_line in zip(utt2dur, text):
            arr = utt2dur_line.strip().split(maxsplit=1)
            key = arr[0]
            dur = float(arr[1]) if len(arr) > 1 else 0.0
            arr2 = text_line.strip().split(maxsplit=1)
            key2 = arr2[0]
            txt = arr2[1] if len(arr2) > 1 else ""
            assert key == key2
            speed = len(txt) / dur if dur > 0 else 0  # tokens/second
            speeds.append(speed)
        speed_bins = np.percentile(np.sort(speeds), [20, 40, 60, 80])
        utt2dur.seek(0)
        text.seek(0)
        for utt2dur_line, text_line in zip(utt2dur, text):
            arr = utt2dur_line.strip().split(maxsplit=1)
            key = arr[0]
            dur = float(arr[1]) if len(arr) > 1 else 0.0
            arr2 = text_line.strip().split(maxsplit=1)
            key2 = arr2[0]
            txt = arr2[1] if len(arr2) > 1 else ""
            assert key == key2
            speed = len(txt) / dur if dur > 0 else 0  # tokens/second
            speed_label = np.digitize(speed, speed_bins).tolist()
            utt2speed_label[key] = speed_label

    # 处理地理信息
    if GEO_AVAILABLE:
        # 创建城市到索引的映射
        city_to_idx = {city: idx for idx, city in enumerate(CITY_GEO_MAPPING.keys())}
        print(f"Available cities for geographic features: {len(city_to_idx)}")
        
        # 统计城市分布
        city_distribution = {}
        for spk, city in spk2city.items():
            if city in city_distribution:
                city_distribution[city] += 1
            else:
                city_distribution[city] = 1
        print("City distribution:", city_distribution)

    # 计算表达习惯特征（包含地理信息）
    utt2expression_habit = {}
    utt2geo_info = {}
    expression_habits = []
    
    with open(args.utt2spk_file, "r", encoding="utf8") as utt2spk:
        for utt2spk_line in utt2spk:
            arr = utt2spk_line.strip().split(maxsplit=1)
            key = arr[0]
            spk = arr[1] if len(arr) > 1 else ""
            age_label = spk2age_label.get(spk, 0)
            gender_label = spk2gender_label.get(spk, 0)
            speed_label = utt2speed_label.get(key, 0)
            
            # 笛卡尔积编码 (原有的表达习惯特征)
            expression_habit = age_label * (2 * 5) + gender_label * 5 + speed_label
            expression_habits.append(expression_habit)
            utt2expression_habit[key] = expression_habit
            
            # 地理信息处理
            city = spk2city.get(spk, "Unknown")
            geo_info = {
                'city': city,
                'city_idx': city_to_idx.get(city, 0) if GEO_AVAILABLE else 0,
                'lat': 0.0,
                'lng': 0.0
            }
            
            if GEO_AVAILABLE and city in CITY_GEO_MAPPING:
                lat, lng = get_city_coordinates(city)
                if lat is not None and lng is not None:
                    geo_info['lat'] = lat
                    geo_info['lng'] = lng
                    
            utt2geo_info[key] = geo_info

    # 加载音频文件表
    wav_table = {}
    with open(args.wav_file, "r", encoding="utf8") as fin:
        for line in fin:
            arr = line.strip().split()
            assert len(arr) == 2
            wav_table[arr[0]] = arr[1]

    # 处理分段信息（如果存在）
    if args.segments is not None:
        segments_table = {}
        with open(args.segments, "r", encoding="utf8") as fin:
            for line in fin:
                arr = line.strip().split()
                assert len(arr) == 4
                segments_table[arr[0]] = (arr[1], float(arr[2]), float(arr[3]))

    # 生成最终的数据列表
    with open(args.text_file, "r", encoding="utf8") as fin, \
         open(args.utt2subdialect_file, "r", encoding="utf8") as fdialect, \
         open(args.output_file, "w", encoding="utf8") as fout:
        
        for line, dialect in zip(fin, fdialect):
            arr = line.strip().split(maxsplit=1)
            key = arr[0]
            txt = arr[1] if len(arr) > 1 else ""
            
            arr2 = dialect.strip().split(maxsplit=1)
            key2 = arr2[0]
            subdialect = arr2[1] if len(arr2) > 1 else ""
            assert key == key2
            
            expression_habit = utt2expression_habit.get(key, 0)
            geo_info = utt2geo_info.get(key, {'city': 'Unknown', 'city_idx': 0, 'lat': 0.0, 'lng': 0.0})
            
            # 构建数据行
            if args.segments is None:
                assert key in wav_table
                wav = wav_table[key]
                line_dict = {
                    'key': key,
                    'wav': wav,
                    'txt': txt,
                    'subdialect': subdialect,
                    'expression_habit': expression_habit,
                    'city': geo_info['city'],
                    'city_idx': geo_info['city_idx'],
                    'city_lat': geo_info['lat'],
                    'city_lng': geo_info['lng'],
                }
            else:
                assert key in segments_table
                wav_key, start, end = segments_table[key]
                wav = wav_table[wav_key]
                line_dict = {
                    'key': key,
                    'wav': wav,
                    'txt': txt,
                    'subdialect': subdialect,
                    'expression_habit': expression_habit,
                    'city': geo_info['city'],
                    'city_idx': geo_info['city_idx'],
                    'city_lat': geo_info['lat'],
                    'city_lng': geo_info['lng'],
                    'start': start,
                    'end': end,
                }
            
            json_line = json.dumps(line_dict, ensure_ascii=False)
            fout.write(json_line + "\n")

    print(f"Generated {fout.tell()} bytes of training data with geographic features")
    if GEO_AVAILABLE:
        geo_cities = set(info['city'] for info in utt2geo_info.values() if info['city'] != 'Unknown')
        print(f"Found geographic information for {len(geo_cities)} unique cities")
        print("Cities with geographic features:", sorted(geo_cities)) 