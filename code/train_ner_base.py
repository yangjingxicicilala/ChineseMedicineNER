#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
train_ner_base.py

Baseline：RoBERTa-GlobalPointer 训练中医药说明书 NER
- 不做实体可见性过滤
- 不做 FGM / FP16
- 阈值固定 THRESHOLD

运行方式：
    cd /root/autodl-tmp/.autodl/project-drug/code
    python train_ner_base.py
"""

import os
import sys
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any, Tuple, DefaultDict
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from transformers import BertTokenizerFast, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split

# 确保当前 code 目录在 sys.path
sys.path.append(os.path.dirname(__file__))

from data_utils import load_processed_data
from models.models import BertGlobalPointerNER


# =============== 配置 ===============

DATA_PATH = "/root/autodl-tmp/.autodl/project-drug/user_data/model_data/processed_data.json"
MODEL_DIR = "/root/autodl-tmp/.autodl/project-drug/models"

BERT_NAME = "/root/.cache/huggingface/hub/models--hfl--chinese-roberta-wwm-ext/snapshots/5c58d0b8ec1d9014354d691c538661bf00bfdb44"

FAST_DEBUG = False

MAX_LEN = 256
BATCH_SIZE = 4
EPOCHS = 15
LR = 2e-5
WARMUP_RATIO = 0.1
POS_WEIGHT_MAX = 50.0
PATIENCE = 3
THRESHOLD = 1.0
DEV_RATIO = 0.2

MAX_SPAN_LEN = 32
MAX_PRED_PER_TYPE = 50

SEED = 42


# =============== 工具函数 ===============

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        print("[*] Using device: MPS")
        return torch.device("mps")
    if torch.cuda.is_available():
        print("[*] Using device: CUDA")
        return torch.device("cuda")
    print("[*] Using device: CPU")
    return torch.device("cpu")


@dataclass
class Entity:
    doc_id: str
    start: int
    end: int
    label: str


def build_label_list(data: List[Dict[str, Any]]) -> List[str]:
    labels = set()
    for ex in data:
        for ent in ex.get("entities", []):
            labels.add(ent["type"])
    labels = sorted(labels)
    print("[*] 实体类型列表:", labels)
    return labels


def strict_f1(
    gold_docs: Dict[str, List[Entity]],
    pred_docs: Dict[str, List[Entity]],
) -> Tuple[float, float, float]:
    """严格实体 F1（doc_id + start + end + label 完全一致）"""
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


# =============== Dataset & collate ===============

class GlobalPointerDataset(Dataset):
    """
    对每条样本：
    - 用 tokenizer 编码文本
    - 构建 labels: [E, L, L] (0/1)
    """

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
        offsets = enc["offset_mapping"]  # List[Tuple[start_char, end_char]]

        L = len(input_ids)
        E = len(self.label_list)
        labels = torch.zeros(E, L, L, dtype=torch.float32)

        # char -> token 映射：覆盖该字符的第一个 token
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


# =============== 解码 & gold 构建 ===============

def decode_entities_from_logits(
    logits: torch.Tensor,
    attention_mask: torch.Tensor,
    label_list: List[str],
    batch_doc_ids: List[str],
    batch_offsets: List[List[Tuple[int, int]]],
    threshold: float,
) -> Dict[str, List[Entity]]:
    """
    logits: [B, E, L, L]
    attention_mask: [B, L]
    """
    B, E, L, _ = logits.shape

    logits = logits.detach().cpu()
    attention_mask = attention_mask.cpu()

    pred_docs: DefaultDict[str, List[Entity]] = defaultdict(list)

    idxs = torch.arange(L)
    row = idxs.view(L, 1)
    col = idxs.view(1, L)
    dist = col - row
    base_span_mask_2d = (dist >= 0) & (dist < MAX_SPAN_LEN)  # [L, L]

    for b in range(B):
        doc_id = batch_doc_ids[b]
        offsets = batch_offsets[b]
        attn_line = attention_mask[b].bool()  # [L]

        offset_valid = torch.tensor(
            [(end > start) for (start, end) in offsets],
            dtype=torch.bool,
        )
        valid_tokens = attn_line & offset_valid

        if valid_tokens.sum() == 0:
            continue

        pair_mask = valid_tokens.unsqueeze(0) & valid_tokens.unsqueeze(1)
        span_mask_2d = pair_mask & base_span_mask_2d  # [L, L]

        for e_id, ent_type in enumerate(label_list):
            scores_be = logits[b, e_id]  # [L, L]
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


# =============== 训练 & 评估 ===============

def train_and_eval(
    train_data: List[Dict[str, Any]],
    dev_data: List[Dict[str, Any]],
    label_list: List[str],
    device: torch.device,
) -> None:
    tokenizer = BertTokenizerFast.from_pretrained(BERT_NAME, local_files_only=True)

    train_ds = GlobalPointerDataset(train_data, tokenizer, label_list, max_len=MAX_LEN)
    dev_ds = GlobalPointerDataset(dev_data, tokenizer, label_list, max_len=MAX_LEN)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn
    )
    dev_loader = DataLoader(
        dev_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn
    )

    model = BertGlobalPointerNER(BERT_NAME, ent_type_num=len(label_list)).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    total_steps = len(train_loader) * max(1, EPOCHS)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * WARMUP_RATIO),
        num_training_steps=total_steps,
    )

    bce_raw = nn.BCEWithLogitsLoss(reduction="none")

    best_f1 = 0.0
    no_improve = 0
    model_dir = Path(MODEL_DIR)
    model_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = model_dir / "roberta_globalpointer_base_best.pt"

    gold_docs_dev = build_gold_docs_from_examples(dev_data)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        total_pos_labels = 0.0
        total_labels = 0.0

        for batch_idx, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            if batch_idx == 0:
                print("labels shape:", labels.shape)
                print("正样本数量:", labels.sum().item())
                print("样本 id:", batch["doc_ids"][0] if batch["doc_ids"] else "N/A")
                print("原文前 80 字:", batch["texts"][0][:80] if batch["texts"] else "N/A")
                print("批次大小:", len(batch["doc_ids"]))
                if labels.sum().item() > 0:
                    print("✓ 确认：这一批里确实有 span 被标成 1")
                else:
                    print("⚠ 注意：这一批里没有正样本")

            logits = model(input_ids, attention_mask)  # [B, E, L, L]
            B, E, L, _ = logits.shape

            attn_bool = attention_mask.bool()
            pair_mask = attn_bool.unsqueeze(1) & attn_bool.unsqueeze(2)

            idxs = torch.arange(L, device=device)
            row = idxs.view(L, 1)
            col = idxs.view(1, L)
            dist = col - row
            span_mask_2d = (dist >= 0) & (dist < MAX_SPAN_LEN)

            span_mask = pair_mask & span_mask_2d.unsqueeze(0)
            span_mask = span_mask.unsqueeze(1).expand(-1, E, -1, -1).bool()

            valid_logits = logits[span_mask]
            valid_labels = labels[span_mask]

            with torch.no_grad():
                pos = valid_labels.sum()
                total = valid_labels.numel()
                total_pos_labels += pos.item()
                total_labels += total

                if pos > 0:
                    neg = total - pos
                    raw_pos_weight = neg / pos
                    pos_weight_val = min(raw_pos_weight.item(), POS_WEIGHT_MAX)
                else:
                    pos_weight_val = 1.0

            loss_raw = bce_raw(valid_logits, valid_labels)
            if pos > 0:
                w = torch.ones_like(valid_labels)
                w[valid_labels > 0.5] = pos_weight_val
                loss = (loss_raw * w).mean()
            else:
                loss = loss_raw.mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()

        avg_loss = total_loss / max(1, len(train_loader))
        pos_ratio = total_pos_labels / max(1, total_labels)
        print(f"[Epoch {epoch}] train loss = {avg_loss:.6f}, pos_ratio = {pos_ratio:.8f}")

        # dev 评估（单一阈值）
        model.eval()
        pred_docs_all: DefaultDict[str, List[Entity]] = defaultdict(list)
        total_pred_ents = 0

        with torch.no_grad():
            for batch in dev_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                logits = model(input_ids, attention_mask)

                batch_pred = decode_entities_from_logits(
                    logits,
                    attention_mask,
                    label_list,
                    batch["doc_ids"],
                    batch["offsets"],
                    threshold=THRESHOLD,
                )
                for d, ents in batch_pred.items():
                    pred_docs_all[d].extend(ents)
                    total_pred_ents += len(ents)

        p, r, f1 = strict_f1(gold_docs_dev, pred_docs_all)
        print(
            f"[Epoch {epoch}] Dev Strict F1: "
            f"P={p:.4f}, R={r:.4f}, F1={f1:.4f}, #pred_ents={total_pred_ents}"
        )

        if f1 > best_f1:
            best_f1 = f1
            no_improve = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"  -> 新 best 基线模型已保存 (F1={best_f1:.4f})")
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(
                    f"Early stopping at epoch {epoch}, "
                    f"best F1={best_f1:.4f}"
                )
                break

    print(f"训练结束，Baseline Best Dev Strict F1 = {best_f1:.4f}")
    print(f"Best model path: {best_model_path}")


# =============== main ===============

def sanity_check_spans(data, num_samples=20):
    """随机检查几条样本的 span 是否和 text 对齐"""
    n = min(num_samples, len(data))
    indices = random.sample(range(len(data)), n)
    mismatch_cnt = 0
    total_ents = 0

    for idx in indices:
        ex = data[idx]
        text = ex["text"]
        for ent in ex.get("entities", []):
            total_ents += 1
            s, e = ent["start"], ent["end"]
            ent_text = ent["text"]
            if s < 0 or e > len(text) or s >= e:
                mismatch_cnt += 1
                print(f"[SPAN-OOB] id={ex['id']} span=({s},{e}) text_len={len(text)}")
                continue
            extracted = text[s:e]
            if extracted != ent_text:
                mismatch_cnt += 1
                print(
                    f"[SPAN-MISMATCH] id={ex['id']} "
                    f"type={ent['type']} "
                    f"span=({s},{e}) "
                    f"ann='{ent_text}' "
                    f"got='{extracted}'"
                )

    print(
        f"[*] Span sanity check: total_ents={total_ents}, "
        f"mismatch={mismatch_cnt}"
    )


def main():
    set_seed(SEED)
    device = get_device()

    data = load_processed_data(DATA_PATH)
    sanity_check_spans(data, num_samples=30)

    label_list = build_label_list(data)

    train_data, dev_data = train_test_split(
        data, test_size=DEV_RATIO, random_state=SEED
    )

    global MAX_LEN, BATCH_SIZE, EPOCHS, PATIENCE

    if FAST_DEBUG:
        train_data = train_data[:10]
        dev_data = train_data[:10]
        MAX_LEN = min(MAX_LEN, 128)
        BATCH_SIZE = min(BATCH_SIZE, 2)
        EPOCHS = 50
        PATIENCE = 100
        print(
            f"[*] TINY_DEBUG 模式: {len(train_data)} train, "
            f"{len(dev_data)} dev, max_len={MAX_LEN}, epochs={EPOCHS}, batch_size={BATCH_SIZE}"
        )
    else:
        print(
            f"[*] Train size = {len(train_data)}, Dev size = {len(dev_data)}, "
            f"max_len={MAX_LEN}, epochs={EPOCHS}, batch_size={BATCH_SIZE}"
        )

    train_and_eval(train_data, dev_data, label_list, device)


if __name__ == "__main__":
    main()
