#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
ensemble_and_stats.py

功能：
1. 读取多 seed 的 config 文件，统计每个 seed 的 best F1 / best thr
2. 计算 mean / std，并打印结果
3. 加载对应的 best 模型，在同一个 dev 集上做 logits ensemble 评估
4. 画一张 F1 曲线图（x=seed / ensemble，y=F1），英文标注
"""

import os
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple, DefaultDict
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split

# 这些模块和路径与你现有工程一致
from data_utils import load_processed_data
from models.models import BertGlobalPointerNER
from transformers import BertTokenizerFast


# ========= 一些通用配置（保持和 train_ner_adv_fp16 一致） =========
DATA_PATH = "/root/autodl-tmp/.autodl/project-drug/user_data/model_data/processed_data.json"
BERT_NAME = "/root/.cache/huggingface/hub/models--hfl--chinese-roberta-wwm-ext/snapshots/5c58d0b8ec1d9014354d691c538661bf00bfdb44"
DEV_RATIO = 0.2
MAX_SPAN_LEN = 24
MAX_PRED_PER_TYPE = 50


# ========= 工具 =========

def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        print("[*] Using device: MPS")
        return torch.device("mps")
    if torch.cuda.is_available():
        print("[*] Using device: CUDA")
        return torch.device("cuda")
    print("[*] Using device: CPU")
    return torch.device("cpu")


def set_seed(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ========= 数据结构 & 指标 =========

class Entity:
    def __init__(self, doc_id: str, start: int, end: int, label: str):
        self.doc_id = doc_id
        self.start = start
        self.end = end
        self.label = label


def strict_f1(
    gold_docs: Dict[str, List[Entity]],
    pred_docs: Dict[str, List[Entity]],
) -> Tuple[float, float, float]:
    gold_set = set()
    pred_set = set()

    for d, ents in gold_docs.items():
        for e in ents:
            gold_set.add((d, e.start, e.end, e.label))

    for d, ents in pred_docs.items():
        for e in ents:
            pred_set.add((d, e.start, e.end, e.label))

    inter = gold_set & pred_set
    tp = len(inter)
    p = tp / len(pred_set) if pred_set else 0.0
    r = tp / len(gold_set) if gold_set else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f1


def build_label_list(data: List[Dict[str, Any]]) -> List[str]:
    labels = set()
    for ex in data:
        for ent in ex.get("entities", []):
            labels.add(ent["type"])
    labels = sorted(labels)
    print("[*] Entity types:", labels)
    return labels


# ========= Dataset / collate，与 train_ner_adv_fp16 保持一致 =========

class GlobalPointerDataset(Dataset):
    def __init__(
        self,
        examples: List[Dict[str, Any]],
        tokenizer: BertTokenizerFast,
        label_list: List[str],
        max_len: int = 256,
    ):
        self.examples = examples
        self.tok = tokenizer
        self.label_list = label_list
        self.label2id = {l: i for i, l in enumerate(label_list)}
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ex = self.examples[idx]
        text = ex["text"]
        entities = ex.get("entities", [])
        doc_id = ex["id"]

        enc = self.tok(
            text,
            max_length=self.max_len,
            truncation=True,
            padding="max_length",
            return_offsets_mapping=True,
        )
        input_ids = torch.tensor(enc["input_ids"], dtype=torch.long)
        attention_mask = torch.tensor(enc["attention_mask"], dtype=torch.long)
        offsets = enc["offset_mapping"]

        L = len(input_ids)
        E = len(self.label_list)
        labels = torch.zeros(E, L, L, dtype=torch.float32)

        # char -> token 映射
        char2token = [-1] * len(text)
        for tok_idx, (s, e) in enumerate(offsets):
            for ch_pos in range(s, e):
                if 0 <= ch_pos < len(text) and char2token[ch_pos] == -1:
                    char2token[ch_pos] = tok_idx

        for ent in entities:
            ent_type = ent["type"]
            if ent_type not in self.label2id:
                continue
            label_id = self.label2id[ent_type]
            s_char = ent["start"]
            e_char = ent["end"] - 1

            if s_char < 0 or e_char >= len(text) or s_char > e_char:
                continue
            if s_char >= len(char2token) or e_char >= len(char2token):
                continue
            if char2token[s_char] == -1 or char2token[e_char] == -1:
                continue

            s_tok = char2token[s_char]
            e_tok = char2token[e_char]
            if s_tok >= self.max_len or e_tok >= self.max_len:
                continue

            labels[label_id, s_tok, e_tok] = 1.0

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "doc_id": doc_id,
            "text": text,
            "offsets": offsets,
        }


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    input_ids = torch.stack([b["input_ids"] for b in batch])
    attention_mask = torch.stack([b["attention_mask"] for b in batch])
    labels = torch.stack([b["labels"] for b in batch])
    doc_ids = [b["doc_id"] for b in batch]
    texts = [b["text"] for b in batch]
    offsets = [b["offsets"] for b in batch]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "doc_ids": doc_ids,
        "texts": texts,
        "offsets": offsets,
    }


# ========= 实体过滤 / gold 构造 / 解码 =========

def filter_entities_by_max_len(
    examples: List[Dict[str, Any]],
    tokenizer: BertTokenizerFast,
    max_len: int,
) -> List[Dict[str, Any]]:
    filtered = []
    for ex in examples:
        text = ex["text"]
        enc = tokenizer(
            text,
            max_length=max_len,
            truncation=True,
            padding="max_length",
            return_offsets_mapping=True,
        )
        offsets = enc["offset_mapping"]

        char2token = [-1] * len(text)
        for tok_idx, (s, e) in enumerate(offsets):
            for ch_pos in range(s, e):
                if 0 <= ch_pos < len(text) and char2token[ch_pos] == -1:
                    char2token[ch_pos] = tok_idx

        keep_ents = []
        for ent in ex.get("entities", []):
            s_char = ent["start"]
            e_char = ent["end"] - 1
            if s_char < 0 or e_char >= len(text) or s_char > e_char:
                continue
            if s_char >= len(char2token) or e_char >= len(char2token):
                continue
            if char2token[s_char] == -1 or char2token[e_char] == -1:
                continue
            s_tok = char2token[s_char]
            e_tok = char2token[e_char]
            if s_tok >= max_len or e_tok >= max_len:
                continue
            keep_ents.append(ent)

        new_ex = dict(ex)
        new_ex["entities"] = keep_ents
        filtered.append(new_ex)
    return filtered


def build_gold_docs_from_examples(
    examples: List[Dict[str, Any]]
) -> Dict[str, List[Entity]]:
    gold_docs: DefaultDict[str, List[Entity]] = defaultdict(list)
    for ex in examples:
        doc_id = ex["id"]
        for ent in ex.get("entities", []):
            gold_docs[doc_id].append(
                Entity(doc_id, ent["start"], ent["end"], ent["type"])
            )
    return gold_docs


def decode_entities_from_logits(
    logits: torch.Tensor,
    attention_mask: torch.Tensor,
    label_list: List[str],
    batch_doc_ids: List[str],
    batch_offsets: List[List[Tuple[int, int]]],
    threshold: float,
) -> Dict[str, List[Entity]]:
    """
    与 train_ner_adv_fp16 中的解码逻辑保持一致。
    """
    B, E, L, _ = logits.shape

    logits = logits.detach().cpu()
    attention_mask = attention_mask.cpu()

    pred_docs: DefaultDict[str, List[Entity]] = defaultdict(list)

    idxs = torch.arange(L)
    row = idxs.view(L, 1)
    col = idxs.view(1, L)
    dist = col - row
    base_span_mask_2d = (dist >= 0) & (dist < MAX_SPAN_LEN)

    for b in range(B):
        doc_id = batch_doc_ids[b]
        offsets = batch_offsets[b]
        attn_line = attention_mask[b].bool()

        offset_valid = torch.tensor(
            [(end > start) for (start, end) in offsets],
            dtype=torch.bool,
        )
        valid_tokens = attn_line & offset_valid

        if valid_tokens.sum() == 0:
            continue

        pair_mask = valid_tokens.unsqueeze(0) & valid_tokens.unsqueeze(1)
        span_mask_2d = pair_mask & base_span_mask_2d

        for e_id, ent_type in enumerate(label_list):
            scores_be = logits[b, e_id]
            mask_be = span_mask_2d & (scores_be > threshold)

            if not mask_be.any():
                continue

            scores = scores_be[mask_be]
            positions = mask_be.nonzero(as_tuple=False)

            if MAX_PRED_PER_TYPE > 0 and scores.numel() > MAX_PRED_PER_TYPE:
                _, topk_idx = torch.topk(scores, MAX_PRED_PER_TYPE)
                positions = positions[topk_idx]

            for pos in positions:
                i = int(pos[0].item())
                j = int(pos[1].item())
                s_char = offsets[i][0]
                e_char = offsets[j][1]
                pred_docs[doc_id].append(
                    Entity(doc_id, s_char, e_char, ent_type)
                )

    return pred_docs


# ========= 解析 config 文件，获取每个 seed 的 best F1 / thr =========

def parse_config_file(config_path: Path) -> Tuple[float, float]:
    """
    从 roberta_globalpointer_adv_seed{seed}_L{max_len}_bs{bs}_ep{ep}_config.txt
    里解析 best_f1 / best_thr
    """
    best_f1 = None
    best_thr = None
    with config_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("best_f1="):
                best_f1 = float(line.split("=")[1])
            elif line.startswith("best_thr="):
                best_thr = float(line.split("=")[1])
    if best_f1 is None or best_thr is None:
        raise ValueError(f"Config file {config_path} missing best_f1 / best_thr")
    return best_f1, best_thr


# ========= 主逻辑：统计 + ensemble =========

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--max_len", type=int, required=True)
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. 读取每个 seed 的 best F1 / thr ----
    seed_f1 = []
    seed_thr = []

    print(">>> Reading config files and collecting best F1 / threshold per seed...")
    for seed in args.seeds:
        cfg_path = model_dir / (
            f"roberta_globalpointer_adv_seed{seed}_L{args.max_len}_bs{args.batch_size}_ep{args.epochs}_config.txt"
        )

        if not cfg_path.exists():
            raise FileNotFoundError(
                f"Config file not found for seed={seed}: {cfg_path}"
            )

        bf1, bthr = parse_config_file(cfg_path)
        seed_f1.append(bf1)
        seed_thr.append(bthr)
        print(f"Seed {seed}: best_f1={bf1:.4f}, best_thr={bthr:.2f}")

    seed_f1 = np.array(seed_f1, dtype=float)
    seed_thr = np.array(seed_thr, dtype=float)

    mean_f1 = seed_f1.mean()
    std_f1 = seed_f1.std(ddof=0)

    print("\n========== Individual seeds summary ==========")
    print(f"Seeds        : {args.seeds}")
    print(f"Best F1 list : {seed_f1}")
    print(f"Mean F1      : {mean_f1:.4f}")
    print(f"Std  F1      : {std_f1:.4f}")

    # ---- 2. 准备 dev 数据，用于 ensemble 评估 ----
    print("\n>>> Preparing dev set for ensemble evaluation...")
    set_seed(12345)  # 固定一下，避免和训练时代码冲突
    device = get_device()

    data = load_processed_data(DATA_PATH)
    label_list = build_label_list(data)

    # 为了简单起见，这里用 seeds[0] 的 random_state 来划分 dev
    base_seed_for_split = args.seeds[0]
    train_data, dev_data = train_test_split(
        data, test_size=DEV_RATIO, random_state=base_seed_for_split
    )

    tokenizer = BertTokenizerFast.from_pretrained(BERT_NAME, local_files_only=True)
    dev_data = filter_entities_by_max_len(dev_data, tokenizer, args.max_len)

    gold_docs_dev = build_gold_docs_from_examples(dev_data)

    dev_ds = GlobalPointerDataset(dev_data, tokenizer, label_list, max_len=args.max_len)
    dev_loader = DataLoader(
        dev_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn
    )

    # ---- 3. 加载所有 seed 的 best 模型，用于 ensemble ----
    print("\n>>> Loading best models for ensemble...")
    models = []
    for seed in args.seeds:
        model_path = model_dir / (
            f"roberta_globalpointer_adv_seed{seed}_L{args.max_len}_bs{args.batch_size}_ep{args.epochs}_best.pt"
        )
        if not model_path.exists():
            raise FileNotFoundError(
                f"Best model file not found for seed={seed}: {model_path}"
            )

        model = BertGlobalPointerNER(BERT_NAME, ent_type_num=len(label_list))
        state = torch.load(model_path, map_location=device)
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        models.append(model)
        print(f"Loaded model for seed {seed} from {model_path}")

    # Ensemble threshold：简单起见，用所有 seed 的 best_thr 的均值
    ensemble_thr = float(seed_thr.mean())
    print(f"\n>>> Using ensemble threshold = {ensemble_thr:.4f} (mean of per-seed best_thr)")

    # ---- 4. 在 dev 上做 logits ensemble 推理 ----
    print("\n>>> Running ensemble evaluation on dev set...")
    pred_docs_ens: DefaultDict[str, List[Entity]] = defaultdict(list)

    with torch.no_grad():
        for batch in dev_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            # 收集每个模型的 logits，然后平均
            logits_list = []
            for model in models:
                logits = model(input_ids, attention_mask)  # [B, E, L, L]
                logits_list.append(logits)

            logits_stack = torch.stack(logits_list, dim=0)  # [M, B, E, L, L]
            logits_ens = logits_stack.mean(dim=0)          # [B, E, L, L]

            batch_pred = decode_entities_from_logits(
                logits_ens,
                attention_mask,
                label_list,
                batch["doc_ids"],
                batch["offsets"],
                threshold=ensemble_thr,
            )
            for d, ents in batch_pred.items():
                pred_docs_ens[d].extend(ents)

    p_ens, r_ens, f1_ens = strict_f1(gold_docs_dev, pred_docs_ens)
    print("\n========== Ensemble summary ==========")
    print(f"Ensemble P: {p_ens:.4f}, R: {r_ens:.4f}, F1: {f1_ens:.4f}")

    # ---- 5. 画 F1 曲线图（英文标注） ----
    print("\n>>> Plotting F1 scores figure...")

    x_labels = [str(s) for s in args.seeds] + ["ensemble"]
    y_values = list(seed_f1) + [f1_ens]

    x_positions = np.arange(len(x_labels))

    plt.figure(figsize=(8, 5))
    plt.plot(x_positions, y_values, marker="o")
    plt.xticks(x_positions, x_labels)
    plt.xlabel("Random Seed / Ensemble", fontsize=12)
    plt.ylabel("Best Dev Strict F1", fontsize=12)
    plt.title("F1 scores of different seeds and ensemble", fontsize=14)
    plt.grid(True, linestyle="--", alpha=0.6)

    # 标注 mean/std
    plt.axhline(mean_f1, linestyle="--", alpha=0.7, label=f"Mean F1 = {mean_f1:.4f}")
    plt.legend(loc="lower right")

    fig_path = out_dir / "f1_seeds_and_ensemble.png"
    plt.tight_layout()
    plt.savefig(fig_path, dpi=200)
    plt.close()

    print(f">>> F1 figure saved to: {fig_path}")
    print("\nAll done.")


if __name__ == "__main__":
    main()
