#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
plot.py

集中放各种可视化函数，供 data_utils / 其他脚本复用。
"""

from collections import Counter
from typing import Dict, List

import matplotlib.pyplot as plt


# ---------- 基础画图工具 ----------

def plot_hist(
    data_list: List[float],
    title: str,
    xlabel: str,
    outfile: str,
    bins: int = 50,
    log_y: bool = False,
) -> None:
    plt.figure()
    plt.hist(data_list, bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    if log_y:
        plt.yscale("log")
    plt.tight_layout()
    plt.savefig(outfile)
    plt.close()
    print(f"[*] Saved figure: {outfile}")


# ---------- data_utils 中用到的图 ----------

def plot_entity_distribution(entity_distribution: Dict[str, int], output_path: str) -> None:
    """
    实体分布柱状图（来自 DataProcessor.analyze_data 的 entity_distribution）
    """
    if not entity_distribution:
        print("[!] entity_distribution 为空，跳过绘图")
        return

    types = list(entity_distribution.keys())
    counts = [entity_distribution[t] for t in types]

    plt.figure(figsize=(10, 5))
    plt.bar(types, counts)
    plt.xticks(rotation=45, ha="right")
    plt.title("Entity Distribution")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"[*] 实体分布图已保存到 {output_path}")


def plot_text_length_distribution(text_lengths: List[int], output_path: str) -> None:
    """
    文本长度分布直方图
    """
    if not text_lengths:
        print("[!] text_lengths 为空，跳过绘图")
        return

    plot_hist(
        text_lengths,
        title="Text Length Distribution",
        xlabel="length of text",
        outfile=output_path,
        bins=50,
        log_y=True,
    )


def plot_sample_count(total_samples: int, output_path: str) -> None:
    """
    简单显示样本总数。这里用一个柱状图或饼图都可以，随便来个简单的。
    """
    plt.figure()
    plt.bar(["samples"], [total_samples])
    plt.title("Total Samples")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"[*] 样本总数图已保存到 {output_path}")


# ---------- 特征分析里用到的图 ----------

def plot_entity_type_distribution(data: List[dict], outfile: str) -> None:
    """
    输入 processed_data 列表，统计实体类型分布。
    """
    counter = Counter()
    for sample in data:
        for ent in sample.get("entities", []):
            counter[ent["type"]] += 1

    if not counter:
        print("[!] 没有实体，跳过实体类型分布绘图")
        return

    types = list(counter.keys())
    freqs = [counter[t] for t in types]

    plt.figure(figsize=(10, 5))
    plt.bar(types, freqs)
    plt.xticks(rotation=45, ha="right")
    plt.title("Entity Type Distribution")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(outfile)
    plt.close()
    print(f"[*] Saved entity type distribution: {outfile}")


def plot_entity_position(pos_by_type: Dict[str, List[float]], outfile_prefix: str, bins: int = 20) -> None:
    """
    为每种实体类型画一个相对位置直方图。
    pos_by_type: {ent_type: [pos_norm, ...]}
    """
    for ent_type, pos_list in pos_by_type.items():
        if not pos_list:
            continue
        outfile = f"{outfile_prefix}_pos_{ent_type}.png"
        plot_hist(
            pos_list,
            title=f"{ent_type} Relative Position Distribution",
            xlabel="start / len(text)",
            outfile=outfile,
            bins=bins,
            log_y=False,
        )
