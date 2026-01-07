#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
train_ner_adv_fp16.py

RoBERTa-GlobalPointer++:
- 实体可见性过滤（与 MAX_LEN 对齐）
- 动态 pos_weight
- FGM 对抗训练
- 混合精度 FP16
- Dev 上阈值自动搜索（多阈值 Strict F1）
- 训练过程可视化（英文）

用来做主实验、多 seed 训练、供 ensemble / 伪标签使用。

运行示例：
    python train_ner_adv_fp16.py --seed 42 --max_len 256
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
import argparse

import matplotlib
matplotlib.use("Agg")  # for headless environment
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(__file__))

from data_utils import load_processed_data
from models.models import BertGlobalPointerNER
from torch.cuda.amp import GradScaler, autocast


# =============== 配置 ===============

DATA_PATH = "/root/autodl-tmp/.autodl/project-drug/user_data/model_data/processed_data.json"
MODEL_DIR = "/root/autodl-tmp/.autodl/project-drug/models"

BERT_NAME = "/root/.cache/huggingface/hub/models--hfl--chinese-roberta-wwm-ext/snapshots/5c58d0b8ec1d9014354d691c538661bf00bfdb44"

FAST_DEBUG = False

DEFAULT_MAX_LEN = 256
DEFAULT_BATCH_SIZE = 4
DEFAULT_EPOCHS = 18
LR = 2e-5
WARMUP_RATIO = 0.1
POS_WEIGHT_MAX = 15.0  # 当前效果不错，可以先保留
PATIENCE = 3
DEV_RATIO = 0.2
MAX_SPAN_LEN = 24
MAX_PRED_PER_TYPE = 80
THRESHOLD_CANDIDATES = [0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0]



# =============== 工具 & FGM 类 ===============


class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        bce_loss = nn.functional.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss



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


class FGM:
    """
    对 embedding 层做一次性的 FGM 扰动
    emb_name 一般匹配 'embeddings.word_embeddings'
    """
    def __init__(self, model, emb_name: str = "embeddings.word_embeddings", epsilon: float = 1.0):
        self.model = model
        self.emb_name = emb_name
        self.epsilon = epsilon
        self.backup = {}

    def attack(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad and self.emb_name in name:
                if param.grad is None:
                    continue
                self.backup[name] = param.data.clone()
                norm = torch.norm(param.grad)
                if norm != 0 and not torch.isnan(norm):
                    r_at = self.epsilon * param.grad / norm
                    param.data.add_(r_at)

    def restore(self):
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data = self.backup[name]
        self.backup = {}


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


# =============== 实体过滤 & 解码 & gold ===============

def filter_entities_by_max_len(
    examples: List[Dict[str, Any]],
    tokenizer: BertTokenizerFast,
    max_len: int,
) -> List[Dict[str, Any]]:
    """
    只保留在 tokenizer 截断窗口 max_len 内可见的实体
    """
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


def decode_entities_from_logits(
    logits: torch.Tensor,
    attention_mask: torch.Tensor,
    label_list: List[str],
    batch_doc_ids: List[str],
    batch_offsets: List[List[Tuple[int, int]]],
    threshold: float,
) -> Dict[str, List[Entity]]:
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


# =============== 可视化辅助函数 ===============

def plot_and_save_curves(history: Dict[str, Any],
                         seed: int,
                         max_len: int,
                         batch_size: int,
                         epochs: int,
                         out_dir: Path):
    """
    使用英文标题/坐标轴说明对训练过程进行可视化。
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    suffix = f"seed{seed}_L{max_len}_bs{batch_size}_ep{epochs}"

    epochs_list = history["epoch"]

    # 1. Train loss
    plt.figure()
    plt.plot(epochs_list, history["train_loss"], marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")
    plt.title("Training Loss vs Epoch")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    loss_path = out_dir / f"training_loss_{suffix}.png"
    plt.savefig(loss_path)
    plt.close()
    print(f"[*] Saved figure: {loss_path}")

    # 2. Best Dev F1 (per epoch)
    plt.figure()
    plt.plot(epochs_list, history["dev_best_f1"], marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Best Dev Strict F1")
    plt.title("Best Dev Strict F1 vs Epoch")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    best_f1_path = out_dir / f"dev_best_f1_{suffix}.png"
    plt.savefig(best_f1_path)
    plt.close()
    print(f"[*] Saved figure: {best_f1_path}")

    # 3. Dev F1 per threshold
    plt.figure()
    for t in THRESHOLD_CANDIDATES:
        f1_list = history["dev_f1_by_thr"][t]
        plt.plot(epochs_list, f1_list, marker="o", label=f"thr={t}")
    plt.xlabel("Epoch")
    plt.ylabel("Dev Strict F1")
    plt.title("Dev Strict F1 vs Epoch (different thresholds)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    f1_thr_path = out_dir / f"dev_f1_by_threshold_{suffix}.png"
    plt.savefig(f1_thr_path)
    plt.close()
    print(f"[*] Saved figure: {f1_thr_path}")


# =============== 训练 & 评估（FGM + FP16 + 多阈值） ===============

def train_and_eval(
    train_data: List[Dict[str, Any]],
    dev_data: List[Dict[str, Any]],
    label_list: List[str],
    device: torch.device,
    max_len: int,
    batch_size: int,
    epochs: int,
    seed: int,
) -> None:
    tokenizer = BertTokenizerFast.from_pretrained(BERT_NAME, local_files_only=True)

    # 实体过滤
    print("[*] 按 MAX_LEN 过滤 train/dev 中超出可见范围的实体 ...")
    train_data = filter_entities_by_max_len(train_data, tokenizer, max_len)
    dev_data = filter_entities_by_max_len(dev_data, tokenizer, max_len)

    train_ds = GlobalPointerDataset(train_data, tokenizer, label_list, max_len=max_len)
    dev_ds = GlobalPointerDataset(dev_data, tokenizer, label_list, max_len=max_len)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn
    )
    dev_loader = DataLoader(
        dev_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn
    )

    model = BertGlobalPointerNER(BERT_NAME, ent_type_num=len(label_list)).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    total_steps = len(train_loader) * max(1, epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * WARMUP_RATIO),
        num_training_steps=total_steps,
    )

    focal_loss_fn = FocalLoss(alpha=1, gamma=2, reduction="none")
    scaler = GradScaler(enabled=(device.type == "cuda"))
    fgm = FGM(model, emb_name="embeddings.word_embeddings", epsilon=1.0)

    best_f1 = 0.0
    best_thr = THRESHOLD_CANDIDATES[0]
    no_improve = 0

    model_dir = Path(MODEL_DIR)
    model_dir.mkdir(parents=True, exist_ok=True)

    best_model_path = model_dir / (
        f"roberta_globalpointer_adv_seed{seed}_L{max_len}_bs{batch_size}_ep{epochs}_best.pt"
    )
    best_thr_path = model_dir / (
        f"roberta_globalpointer_adv_seed{seed}_L{max_len}_bs{batch_size}_ep{epochs}_best.thr.txt"
    )
    config_path = model_dir / (
        f"roberta_globalpointer_adv_seed{seed}_L{max_len}_bs{batch_size}_ep{epochs}_config.txt"
    )

    gold_docs_dev = build_gold_docs_from_examples(dev_data)

    # ===== 历史记录用于可视化 =====
    history = {
        "epoch": [],
        "train_loss": [],
        "pos_ratio": [],
        "dev_best_f1": [],
        "dev_best_thr": [],
        "dev_f1_by_thr": {t: [] for t in THRESHOLD_CANDIDATES},
    }

    for epoch in range(epochs):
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

            def forward_and_loss():
                with autocast(enabled=(device.type == "cuda")):
                    logits = model(input_ids, attention_mask)  # [B,E,L,L]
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
                        if total > 0:
                            pos_batch = pos.item()
                            total_batch = total
                        else:
                            pos_batch = 0.0
                            total_batch = 0.0

                        if pos > 0:
                            neg = total - pos
                            raw_pos_weight = neg / pos
                            pos_weight_val = min(raw_pos_weight.item(), POS_WEIGHT_MAX)
                        else:
                            pos_weight_val = 1.0

                    loss_raw = focal_loss_fn(valid_logits, valid_labels)
                    if pos > 0:
                        w = torch.ones_like(valid_labels)
                        w[valid_labels > 0.5] = pos_weight_val
                        loss = (loss_raw * w).mean()
                    else:
                        loss = loss_raw.mean()

                return loss, pos_batch, total_batch

            optimizer.zero_grad()

            # 正常 loss
            loss, pos_batch, total_batch = forward_and_loss()
            total_pos_labels += pos_batch
            total_labels += total_batch
            scaler.scale(loss).backward()

            # FGM 对抗 loss
            fgm.attack()
            loss_adv, _, _ = forward_and_loss()
            scaler.scale(loss_adv).backward()
            fgm.restore()

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += (loss.item() + loss_adv.item())

        avg_loss = total_loss / max(1, len(train_loader))
        pos_ratio = total_pos_labels / max(1, total_labels)
        print(f"[Epoch {epoch}] train loss = {avg_loss:.6f}, pos_ratio = {pos_ratio:.8f}")

        # 记录 train 侧指标
        history["epoch"].append(epoch)
        history["train_loss"].append(avg_loss)
        history["pos_ratio"].append(pos_ratio)

        # ========== Dev 多阈值搜索 ==========
        model.eval()
        pred_docs_by_thr = {t: defaultdict(list) for t in THRESHOLD_CANDIDATES}

        with torch.no_grad():
            for batch in dev_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                logits = model(input_ids, attention_mask)

                for t in THRESHOLD_CANDIDATES:
                    batch_pred = decode_entities_from_logits(
                        logits,
                        attention_mask,
                        label_list,
                        batch["doc_ids"],
                        batch["offsets"],
                        threshold=t,
                    )
                    for d, ents in batch_pred.items():
                        pred_docs_by_thr[t][d].extend(ents)

        epoch_best_f1 = -1.0
        epoch_best_thr = THRESHOLD_CANDIDATES[0]
        for t in THRESHOLD_CANDIDATES:
            p, r, f1 = strict_f1(gold_docs_dev, pred_docs_by_thr[t])
            num_pred = sum(len(v) for v in pred_docs_by_thr[t].values())
            print(
                f"[Epoch {epoch}] Dev Strict F1 @thr={t:.2f}: "
                f"P={p:.4f}, R={r:.4f}, F1={f1:.4f}, #pred_ents={num_pred}"
            )
            history["dev_f1_by_thr"][t].append(f1)

            if f1 > epoch_best_f1:
                epoch_best_f1 = f1
                epoch_best_thr = t

        history["dev_best_f1"].append(epoch_best_f1)
        history["dev_best_thr"].append(epoch_best_thr)

        print(f"[Epoch {epoch}] ==> epoch best thr={epoch_best_thr:.2f}, F1={epoch_best_f1:.4f}")

        if epoch_best_f1 > best_f1:
            best_f1 = epoch_best_f1
            best_thr = epoch_best_thr
            no_improve = 0
            torch.save(model.state_dict(), best_model_path)
            with best_thr_path.open("w", encoding="utf-8") as f:
                f.write(str(best_thr))
            print(f"  -> 新 best 模型已保存 (F1={best_f1:.4f}, thr={best_thr:.2f})")
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(
                    f"Early stopping at epoch {epoch}, "
                    f"best F1={best_f1:.4f}, best thr={best_thr:.2f}"
                )
                break

    print(f"训练结束，Best Dev Strict F1 = {best_f1:.4f}, best thr = {best_thr:.2f}")
    print(f"Best model path: {best_model_path}")
    print(f"Best threshold path: {best_thr_path}")

    # ===== 保存配置信息到 txt 文件 =====
    with config_path.open("w", encoding="utf-8") as f:
        f.write(
            f"seed={seed}\n"
            f"max_len={max_len}\n"
            f"batch_size={batch_size}\n"
            f"epochs={epochs}\n"
            f"pos_weight_max={POS_WEIGHT_MAX}\n"
            f"threshold_candidates={THRESHOLD_CANDIDATES}\n"
            f"best_f1={best_f1:.4f}\n"
            f"best_thr={best_thr:.2f}\n"
        )
    print(f"Config path: {config_path}")

    # ===== 可视化（英文）===== 
    plot_and_save_curves(
        history=history,
        seed=seed,
        max_len=max_len,
        batch_size=batch_size,
        epochs=epochs,
        out_dir=model_dir,
    )


# =============== main ===============

def sanity_check_spans(data, num_samples=20):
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_len", type=int, default=DEFAULT_MAX_LEN)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()

    data = load_processed_data(DATA_PATH)
    sanity_check_spans(data, num_samples=30)

    label_list = build_label_list(data)

    train_data, dev_data = train_test_split(
        data, test_size=DEV_RATIO, random_state=args.seed
    )

    if FAST_DEBUG:
        train_data = train_data[:10]
        dev_data = train_data[:10]
        args.max_len = min(args.max_len, 128)
        args.batch_size = min(args.batch_size, 2)
        args.epochs = 50
        print(
            f"[*] TINY_DEBUG 模式: {len(train_data)} train, "
            f"{len(dev_data)} dev, max_len={args.max_len}, epochs={args.epochs}, batch_size={args.batch_size}"
        )
    else:
        print(
            f"[*] Train size = {len(train_data)}, Dev size = {len(dev_data)}, "
            f"max_len={args.max_len}, epochs={args.epochs}, batch_size={args.batch_size}, seed={args.seed}"
        )

    train_and_eval(
        train_data,
        dev_data,
        label_list,
        device,
        max_len=args.max_len,
        batch_size=args.batch_size,
        epochs=args.epochs,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
