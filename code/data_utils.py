#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
data_utils.py

功能：
1. 从 .ann / .txt（brat 标注格式）构建标准化的 NER 数据：
   [
     {
       "id": "xxx",
       "text": "原始文本（不做会改变长度的清洗）",
       "entities": [
          {"id": "T1", "type": "DRUG", "start": 10, "end": 14, "text": "阿司匹林"},
          ...
       ]
     },
     ...
   ]

2. 数据分析与基础可视化（文本长度分布、实体分布等）
3. 一些可复用的特征函数（分词、char vocab、n-gram 统计、实体相对位置）

注意：
- 为了保证 .ann 里的 span 不失效，这里不会对 text 做会改变长度的清洗。
- 如果要做清洗，请先重算 span 再保存到 processed_data.json。
"""

import os
import re
import json
from pathlib import Path
from collections import Counter, defaultdict
from typing import List, Dict, Any, Tuple, Union, Optional

# 可选：特征相关要用到 jieba
import jieba

# 本项目内部绘图工具
from plot import (
    plot_entity_distribution,
    plot_text_length_distribution,
    plot_sample_count,
    plot_hist,
    plot_entity_type_distribution,
    plot_entity_position,
)


# ===================== DataProcessor =====================

class DataProcessor:
    def __init__(self, data_dir: Union[str, Path], entity_types: Optional[List[str]] = None):
        """
        Args:
            data_dir: 存放 .txt / .ann 的目录
            entity_types: 可选，实体类型列表，仅用于统计和过滤（不指定则不过滤）
        """
        self.data_dir = str(data_dir)
        self.entity_types = entity_types or [
            'DRUG', 'DRUG_INGREDIENT', 'DISEASE', 'SYMPTOM', 'SYNDROME',
            'DISEASE_GROUP', 'FOOD', 'FOOD_GROUP', 'PERSON_GROUP', 'DRUG_GROUP',
            'DRUG_DOSAGE', 'DRUG_TASTE', 'DRUG_EFFICACY'
        ]

    # ---------- 解析 .ann / .txt ----------

    def parse_ann_file(self, ann_path: Union[str, Path], txt_path: Union[str, Path]) -> Dict[str, Any]:
        """
        解析 .brat 标注文件 (.ann + .txt)，返回：
        {
          "text": 原始文本,
          "annotations": [
             {"id": "T1", "type": "DRUG", "start": 10, "end": 14, "text": "阿司匹林"},
             ...
          ]
        }
        """
        ann_path = str(ann_path)
        txt_path = str(txt_path)

        with open(txt_path, "r", encoding="utf-8") as f:
            text = f.read()

        annotations = []
        with open(ann_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) < 3:
                    continue
                ent_id = parts[0]
                ent_info = parts[1].split()
                ent_text = parts[2]

                if len(ent_info) < 3:
                    continue
                ent_type = ent_info[0]
                try:
                    start_pos = int(ent_info[1])
                    end_pos = int(ent_info[2])
                except ValueError:
                    continue

                # 如果给了 entity_types，可以在这里过滤
                if self.entity_types and ent_type not in self.entity_types:
                    # 有些场景下你也可以选择保留全部，这里先不过滤
                    pass

                annotations.append(
                    {
                        "id": ent_id,
                        "type": ent_type,
                        "start": start_pos,
                        "end": end_pos,
                        "text": ent_text,
                    }
                )

        return {"text": text, "annotations": annotations}

    def process_all_data(self) -> List[Dict[str, Any]]:
        """
        遍历 data_dir 目录下所有 .txt 文件，配对 .ann，解析为中间格式：
        [
          {
            "id": "xxx",
            "text": ...,
            "annotations": [...]
          },
          ...
        ]
        """
        processed_data = []
        files = [f for f in os.listdir(self.data_dir) if f.endswith(".txt")]

        for txt_file in files:
            file_id = txt_file[:-4]  # 去掉 .txt
            ann_file = file_id + ".ann"
            txt_path = os.path.join(self.data_dir, txt_file)
            ann_path = os.path.join(self.data_dir, ann_file)

            if not os.path.exists(ann_path):
                print(f"[!] 跳过 {txt_file}，未找到对应的 {ann_file}")
                continue

            try:
                data = self.parse_ann_file(ann_path, txt_path)
                data["id"] = file_id
                processed_data.append(data)
            except Exception as e:
                print(f"[!] 处理文件 {txt_file} 时出错: {e}")

        return processed_data

    # ---------- 标注验证 & 构建标准格式 ----------

    def validate_annotations(self, data: Dict[str, Any]) -> bool:
        """
        验证标注与原始文本是否匹配：
        - span 不越界
        - text[start:end] == 标注文本
        """
        text = data["text"]
        anns = data["annotations"]

        for ann in anns:
            start = ann["start"]
            end = ann["end"]
            ann_text = ann["text"]

            if start < 0 or end > len(text) or start >= end:
                print(f"[X] 标注位置越界: {ann}")
                return False

            extracted = text[start:end]
            if extracted != ann_text:
                print(f"[X] 标注文本不匹配: 标注='{ann_text}' vs 提取='{extracted}'")
                return False

        return True

    def build_standardized_format(self, processed_data):
        standardized_data = []
        
        for data in processed_data:
            # 不再对 text 做清洗，保持与 .txt 完全一致
            raw_text = data['text']
            
            # 用原始 text 验证标注
            if not self.validate_annotations(data):
                print(f"跳过文件 {data['id']} 因为标注验证失败")
                continue
                    
            standardized_item = {
                'id': data['id'],
                'text': raw_text,   # ✅ 这里改成原始文本
                'entities': []
            }
            
            for ann in data['annotations']:
                entity = {
                    'id': ann['id'],
                    'type': ann['type'],
                    'start': ann['start'],
                    'end': ann['end'],
                    'text': ann['text']
                }
                standardized_item['entities'].append(entity)
                
            standardized_data.append(standardized_item)
            
        return standardized_data


    # ---------- 数据分析 & 报告 / 可视化 ----------

    def analyze_data(self, standardized_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        统计文本长度、实体分布等信息，返回一个 dict 方便后续画图或写报告
        """
        entity_counter = Counter()
        text_lengths = []

        for item in standardized_data:
            text = item["text"]
            text_lengths.append(len(text))
            for ent in item.get("entities", []):
                entity_counter[ent["type"]] += 1

        length_stats = {
            "min": min(text_lengths) if text_lengths else 0,
            "max": max(text_lengths) if text_lengths else 0,
            "avg": (sum(text_lengths) / len(text_lengths)) if text_lengths else 0.0,
        }

        return {
            "entity_distribution": dict(entity_counter),
            "text_length_stats": length_stats,
            "text_lengths": text_lengths,
            "total_samples": len(standardized_data),
        }

    def save_processed_data(self, standardized_data: List[Dict[str, Any]], output_path: Union[str, Path]) -> None:
        output_path = str(output_path)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(standardized_data, f, ensure_ascii=False, indent=2)
        print(f"[*] 处理后的数据已保存到 {output_path}")

    def save_analysis_report(self, analysis_result: Dict[str, Any], report_path: Union[str, Path]) -> None:
        report_path = str(report_path)
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("# 数据分析报告\n\n")
            f.write("## 总体统计\n")
            f.write(f"- 样本总数: {analysis_result['total_samples']}\n\n")

            f.write("## 文本长度统计\n")
            f.write(f"- 最小长度: {analysis_result['text_length_stats']['min']}\n")
            f.write(f"- 最大长度: {analysis_result['text_length_stats']['max']}\n")
            f.write(f"- 平均长度: {analysis_result['text_length_stats']['avg']:.2f}\n\n")

            f.write("## 实体分布\n")
            for et, c in sorted(analysis_result["entity_distribution"].items()):
                f.write(f"- {et}: {c}\n")

        print(f"[*] 分析报告已保存到 {report_path}")

    def visualize_data(self, analysis_result: Dict[str, Any], output_dir: Union[str, Path]) -> None:
        """
        用 plot.py 里的函数做一些基础可视化：
        - 实体分布柱状图
        - 文本长度分布直方图
        - 样本总数“饼图”（其实就是一个简单图）
        """
        output_dir = str(output_dir)
        os.makedirs(output_dir, exist_ok=True)

        # 实体分布
        entity_dist_path = os.path.join(output_dir, "entity_distribution.png")
        plot_entity_distribution(analysis_result["entity_distribution"], entity_dist_path)

        # 文本长度分布
        text_len_path = os.path.join(output_dir, "text_length_distribution.png")
        plot_text_length_distribution(analysis_result["text_lengths"], text_len_path)

        # 样本总数
        sample_count_path = os.path.join(output_dir, "sample_count.png")
        plot_sample_count(analysis_result["total_samples"], sample_count_path)


# ===================== 通用加载 & 特征分析函数 =====================

def load_processed_data(path: Union[str, Path]) -> List[Dict[str, Any]]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"[*] 从 {path} 读取 processed_data，共 {len(data)} 条样本")
    return data


def init_tokenizer(tcm_user_dict: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """
    初始化 jieba（可选加载中医药自定义词典），返回一个 dict 方便扩展
    """
    if tcm_user_dict is not None:
        tcm_user_dict = Path(tcm_user_dict)
        if tcm_user_dict.exists():
            print(f"[*] 加载中医药用户词典: {tcm_user_dict}")
            jieba.load_userdict(str(tcm_user_dict))
        else:
            print(f"[!] 未找到中医药词典 {tcm_user_dict}，使用默认 jieba 词典")
    else:
        print("[*] 使用默认 jieba 词典")

    return {"jieba": jieba}


def tokenize_with_jieba(text: str) -> List[str]:
    return list(jieba.cut(text))


def split_sentences(text: str) -> List[str]:
    """简单按中英文句号/问号/感叹号等切句"""
    sents = re.split(r"[。；;！？!\?]", text)
    return [s.strip() for s in sents if s.strip()]


def analyze_tokenization(data: List[Dict[str, Any]]) -> Dict[str, List[int]]:
    """
    对 processed_data 做分词 & 长度统计。
    在原地给每个 sample 增加：
      - 'tokens_jieba'
      - 'chars'
    返回统计结果：
      {
        "text_len": [...],
        "jieba_token_len": [...],
        "char_len": [...]
      }
    """
    text_lens = []
    jieba_token_lens = []
    char_lens = []

    for sample in data:
        text = sample["text"]
        text_lens.append(len(text))

        tokens_j = tokenize_with_jieba(text)
        chars = list(text)

        jieba_token_lens.append(len(tokens_j))
        char_lens.append(len(chars))

        sample["tokens_jieba"] = tokens_j
        sample["chars"] = chars

    return {
        "text_len": text_lens,
        "jieba_token_len": jieba_token_lens,
        "char_len": char_lens,
    }


def build_char_vocab(
    data: List[Dict[str, Any]],
    min_freq: int,
    vocab_path: Union[str, Path],
) -> Dict[str, Any]:
    """
    统计字符频率，构建 char2id 映射并保存到 vocab_path。
    """
    counter = Counter()
    for sample in data:
        chars = sample.get("chars") or list(sample["text"])
        for ch in chars:
            counter[ch] += 1

    sorted_chars = [ch for ch, f in counter.most_common() if f >= min_freq]

    char2id = {
        "<PAD>": 0,
        "<UNK>": 1,
    }
    for i, ch in enumerate(sorted_chars, start=2):
        char2id[ch] = i

    vocab_path = Path(vocab_path)
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    with vocab_path.open("w", encoding="utf-8") as f:
        json.dump({"char2id": char2id, "freq": counter}, f, ensure_ascii=False, indent=2)

    print(f"[*] Char vocab size (>= {min_freq}): {len(char2id)}")
    print(f"[*] 已保存 char vocab 到 {vocab_path}")
    return {"char2id": char2id, "freq": counter}


def build_ngram_stats(
    data: List[Dict[str, Any]],
    ngram_range: Tuple[int, int],
    topk: int,
    stats_path: Union[str, Path],
) -> Dict[str, Any]:
    """
    基于 jieba 分词结果统计 n-gram 频率，保存 topk 到 stats_path。
    """
    from itertools import islice

    def gen_ngrams(tokens: List[str], n: int):
        for i in range(len(tokens) - n + 1):
            yield " ".join(tokens[i : i + n])

    ngram_counter: Dict[int, Counter] = defaultdict(Counter)

    for sample in data:
        tokens = sample.get("tokens_jieba") or tokenize_with_jieba(sample["text"])
        for n in range(ngram_range[0], ngram_range[1] + 1):
            for g in gen_ngrams(tokens, n):
                ngram_counter[n][g] += 1

    result: Dict[str, Any] = {}
    for n, cnt in ngram_counter.items():
        result[str(n)] = [
            {"ngram": ng, "freq": freq} for ng, freq in cnt.most_common(topk)
        ]
        print(f"[*] Top-{topk} {n}-gram 示例: {result[str(n)][:5]}")

    stats_path = Path(stats_path)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"[*] 已保存 n-gram 统计到 {stats_path}")
    return result


def compute_entity_position_features(
    data: List[Dict[str, Any]]
) -> Dict[str, List[float]]:
    """
    计算实体相对位置：pos = start / len(text)
    返回 {ent_type: [pos, ...]}
    """
    pos_by_type: Dict[str, List[float]] = defaultdict(list)

    for sample in data:
        text = sample["text"]
        L = len(text)
        if L == 0:
            continue
        for ent in sample.get("entities", []):
            start = ent["start"]
            ent_type = ent["type"]
            if 0 <= start < L:
                pos_by_type[ent_type].append(start / L)

    return pos_by_type


# ===================== CLI main =====================

def main():
    """
    简单命令行示例：
    1) 从原始 .ann/.txt 生成 processed_data.json + 基本分析：
       python data_utils.py preprocess \
         --data_dir ../data/train \
         --output_json ../user_data/model_data/processed_data.json \
         --report_path ../user_data/model_data/analysis_report.md \
         --vis_dir ../user_data/model_data/visualization

    2) 在 processed_data.json 上做特征可视化：
       python data_utils.py features \
         --processed_json ../user_data/model_data/processed_data.json \
         --out_dir ../user_data/model_data/feature_figures \
         --vocab_path ../user_data/model_data/char_vocab.json \
         --ngram_path ../user_data/model_data/ngram_stats.json \
         --tcm_dict ./tcm_user_dict.txt
    """
    import argparse

    parser = argparse.ArgumentParser(description="Data processing & feature analysis")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 子命令：preprocess
    p_pre = subparsers.add_parser("preprocess", help="Parse .ann/.txt and build processed_data.json")
    p_pre.add_argument("--data_dir", type=str, required=True, help="目录，包含 .txt/.ann")
    p_pre.add_argument("--output_json", type=str, required=True, help="processed_data.json 输出路径")
    p_pre.add_argument("--report_path", type=str, required=True, help="分析报告 md 路径")
    p_pre.add_argument("--vis_dir", type=str, required=True, help="可视化输出目录")

    # 子命令：features
    p_feat = subparsers.add_parser("features", help="Feature analysis on processed_data.json")
    p_feat.add_argument("--processed_json", type=str, required=True)
    p_feat.add_argument("--out_dir", type=str, required=True)
    p_feat.add_argument("--vocab_path", type=str, required=True)
    p_feat.add_argument("--ngram_path", type=str, required=True)
    p_feat.add_argument("--tcm_dict", type=str, default=None)

    args = parser.parse_args()

    if args.command == "preprocess":
        processor = DataProcessor(args.data_dir)
        print("[*] 正在解析原始数据...")
        raw_data = processor.process_all_data()
        print(f"[*] 解析完成，共 {len(raw_data)} 个样本")

        print("[*] 正在构建标准化格式...")
        standardized = processor.build_standardized_format(raw_data)
        print(f"[*] 标准化完成，有效样本数: {len(standardized)}")

        processor.save_processed_data(standardized, args.output_json)

        print("[*] 正在做基础统计...")
        analysis_result = processor.analyze_data(standardized)
        processor.save_analysis_report(analysis_result, args.report_path)
        processor.visualize_data(analysis_result, args.vis_dir)

        print("[*] 预处理完成")

    elif args.command == "features":
        data = load_processed_data(args.processed_json)
        init_tokenizer(args.tcm_dict)

        print("[*] 文本分词 & 长度统计...")
        stats = analyze_tokenization(data)

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # 长度分布
        plot_hist(
            stats["text_len"],
            title="Text Length Distribution (Characters)",
            xlabel="length of text",
            outfile=str(out_dir / "text_length_hist.png"),
            bins=50,
            log_y=True,
        )
        plot_hist(
            stats["jieba_token_len"],
            title="Jieba Token Length Distribution",
            xlabel="number of tokens",
            outfile=str(out_dir / "jieba_token_length_hist.png"),
            bins=50,
            log_y=True,
        )
        plot_hist(
            stats["char_len"],
            title="Character-level Length Distribution",
            xlabel="number of chars",
            outfile=str(out_dir / "char_length_hist.png"),
            bins=50,
            log_y=True,
        )

        # 字符 vocab
        build_char_vocab(data, min_freq=1, vocab_path=args.vocab_path)

        # n-gram 统计
        build_ngram_stats(
            data,
            ngram_range=(1, 2),
            topk=50,
            stats_path=args.ngram_path,
        )

        # 实体类型分布 & 位置分布
        plot_entity_type_distribution(
            data, outfile=str(out_dir / "entity_type_distribution.png")
        )
        pos_by_type = compute_entity_position_features(data)
        plot_entity_position(pos_by_type, outfile_prefix=str(out_dir / "entity"))

        print("[*] 特征分析完成")


if __name__ == "__main__":
    main()
