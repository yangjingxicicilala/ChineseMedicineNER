# RoBERTa-GlobalPointer++ 中药说明书命名实体识别（NER）

本项目面向**中医药/中药说明书**领域的命名实体识别任务，采用 **RoBERTa-wwm-ext + GlobalPointer** 作为主干模型，并集成多种联合优化策略：**FGM 对抗训练**、**AMP 混合精度（FP16）**、**动态类别不平衡加权（pos_weight）**、**长文本可见实体过滤（与 MAX_LEN 对齐）**、**开发集多阈值搜索（Strict F1）**，并支持**多随机种子训练统计 + logits 集成（ensemble）评估**与可视化。

> 典型难点：说明书文本较长、实体类型多样、样本稀缺且标签不平衡。

---

## 1. 方法与结论

- **Backbone**：`hfl/chinese-roberta-wwm-ext`
- **解码器**：GlobalPointer（span 级别打分，天然支持嵌套/重叠实体）
- **训练增强（RoBERTa-GlobalPointer++）**
  - **实体可见性过滤**：仅保留在 tokenizer 截断窗口 `MAX_LEN` 内仍“可见”的实体，避免长文本截断带来的监督噪声
  - **动态 pos_weight（上限截断）**：缓解极端类不平衡
  - **FGM 对抗训练**：对 embedding 层做一次扰动，提高鲁棒性
  - **AMP FP16**：提升训练效率（CUDA 环境）
  - **Dev 多阈值搜索**：在候选阈值集合上搜索 Strict F1 最优阈值
  - **训练过程可视化**：保存 loss、dev best F1、不同阈值曲线（英文标注图）
- **多种子集成（ensemble）**
  - 解析每个 seed 的 `best_f1 / best_thr`，统计 mean/std
  - 加载多个 seed 的 best 模型，在同一 dev 集上做 **logits 平均集成**
  - 绘制 `seed/ensemble` 的 F1 折线图

**报告结论（摘要信息）**：通过多随机种子模型集成与阈值优化，开发集 Strict F1 可提升至 **约 0.7**；部分特征明确实体（如 `DRUG_TASTE`）可获得较高 F1（例如 **88.05%**），少样本实体（如 `DRUG_GROUP`）性能仍受限，可结合段落过滤/文档级去重等后处理进一步优化。

---

## 2. 数据来源与实体类型
- **数据来源**：“当中医遇上大模型”：天池中医AI专题学习赛——本草寻踪·实体识别赛（https://tianchi.aliyun.com/competition/entrance/531824）。
- **实体类型如下**：
  - **药品(DRUG)**:中药名称，指在中医理论指导下，用于预防、治疗、诊断疾病并具有康复与保健作用的物质。中药主要来源于天然药及其加工品，包括植物药、动物药、矿物药及部分化学、生物制品类药物。例子: 六味地黄丸、逍遥散
  - **药物成分(DRUG_INGREDIENT)**: 中药组成成分，指中药复方中所含有的所有与该复方临床应用目的密切相关的药理活性成分。例子:当归、人参、枸杞
  - **疾病(DISEASE)**: 疾病名称，指人体在一定原因的损害性作用下，因自稳调节紊乱而发生的异常生命活动过程，是特定的异常病理情形，而且会影响生物体的部分或是所有器官。通常解释为“身体病况”（medical condition），而且伴随着特定的症状及医学征象。例子：高血压、心绞痛、糖尿病
  - **症状(SYMPTOM)**: 指疾病过程中机体内的一系列机能、代谢和形态结构异常变化所引起的病人主观上的异常感觉或某些客观病态改变。例子：头晕、心悸、小腹胀痛
  - **证候(SYNDROME)**: 中医学专用术语，概括为一系列有相互关联的症状总称，即通过望、闻、问、切四诊所获知的疾病过程中表现在整体层次上的机体反应状态及其运动、变化，简称证或者候，是指不同症状和体征的综合表现，单一的症状和体征无法表现一个完整的证候。 例子：血瘀、气滞、气血不足、气血两虚
  - **疾病分组(DISEASE_GROUP)**: 疾病涉及有人体组织部位的疾病名称的统称概念，非某项具体医学疾病。例子：肾病、肝病、肺病
  - **食物(FOOD)**:指能够满足机体正常生理和生化能量需求，并能延续正常寿命的物质。对人体而言，能够满足人的正常生活活动需求并利于寿命延长的物质称之为食物。例子：苹果、茶、木耳、萝卜
  - **食物分组(FOOD_GROUP)**: 中医中饮食养生中，将食物分为寒热温凉四性，同时中医药禁忌中对于具有某类共同属性食物的统称，记为食物分组。例子：油腻食物、辛辣食物、凉性食物
  - **人群(PERSON_GROUP)**: 中医药的适用及禁忌范围内相关特定人群。例子：孕妇、经期妇女、儿童、青春期少女
  - **药品分组(DRUG_GROUP)**: 具有某一类共同属性的药品类统称概念，非某项具体药品名。例子：止咳药、退烧药
  - **药物剂型(DRUG_DOSAGE)**: 药物在供给临床使用前，均必须制成适合于医疗和预防应用的形式，成为药物剂型。例子：浓缩丸、水蜜丸、糖衣片
  - **药物性味(DRUG_TASTE)**: 药品的性质和气味。例子：味甘、酸涩、气凉
  - **中药功效(DRUG_EFFICACY)**: 药品的主治功能和效果的统称，例子：滋阴补肾、去瘀生新、活血化瘀

---

## 3. 数据格式说明

### 3.1 原始标注格式（BRAT）
每个样本由一对文件组成：
- `xxxx.txt`：原始文本
- `xxxx.ann`：BRAT 标注文件

`.ann` 示例：
```

T1    DRUG 10 14    阿司匹林

````

### 3.2 标准化格式（processed_data.json）
由 `data_utils.py preprocess` 生成：

```json
[
  {
    "id": "1001",
    "text": "...",
    "entities": [
      {"id":"T1","type":"DRUG","start":10,"end":14,"text":"阿司匹林"}
    ]
  }
]
````

**重要约束**：

* 不对原始 text 做清洗，保持与 `.txt` 完全一致
* 严格验证 `text[start:end] == 标注文本`，不一致则跳过该样本

---

## 4. 环境依赖

硬件环境：RTX 4090(24GB) * 1
建议 Python >= 3.9。

主要依赖：

* `torch`
* `transformers`
* `scikit-learn`
* `matplotlib`
* `numpy`

## 5. 快速开始

### 5.1 数据预处理：BRAT → processed_data.json + 报告/图

```bash
python data_utils.py preprocess \
  --data_dir ./data/train \
  --output_json ./user_data/model_data/processed_data.json \
  --report_path ./user_data/model_data/analysis_report.md \
  --vis_dir ./user_data/model_data/visualization
```

产物：

* `processed_data.json`
* `analysis_report.md`
* `visualization/entity_distribution.png`
* `visualization/text_length_distribution.png`
* `visualization/sample_count.png`

---

### 5.2 可选：特征分析（jieba 分词、字符 vocab、ngram、实体位置分布）

```bash
python data_utils.py features \
  --processed_json ./user_data/model_data/processed_data.json \
  --out_dir ./user_data/model_data/feature_figures \
  --vocab_path ./user_data/model_data/char_vocab.json \
  --ngram_path ./user_data/model_data/ngram_stats.json \
  --tcm_dict ./tcm_user_dict.txt
```

产物（示例）：

* `text_length_hist.png`、`jieba_token_length_hist.png`、`char_length_hist.png`
* `entity_type_distribution.png`、`entity_*.png`（实体位置分布图）
* `char_vocab.json`、`ngram_stats.json`

---

### 5.3 单 seed 训练（FGM + AMP + 多阈值 Strict F1 搜索）

```bash
python train_ner_adv_fp16.py \
  --seed 42 \
  --max_len 256 \
  --batch_size 4 \
  --epochs 18
```

训练关键点：

* Dev 划分：`DEV_RATIO=0.2`，`random_state=seed`
* 长文本处理：tokenizer truncation 后仅保留窗口内“可见实体”（实体过滤）
* span mask：只考虑 `0 <= (j-i) < MAX_SPAN_LEN` 的跨度（默认 `MAX_SPAN_LEN=24`）
* 阈值候选：`THRESHOLD_CANDIDATES=[0.4,0.6,0.8,1.0,1.2,1.5,1.8,2.0]`
* 类不平衡：动态 pos_weight，且 `POS_WEIGHT_MAX=15.0` 上限截断
* 早停：`PATIENCE=3`

训练产物（按命名规则自动保存到 `MODEL_DIR`）：

* 最优模型：

  * `roberta_globalpointer_adv_seed{seed}_L{L}_bs{bs}_ep{ep}_best.pt`
* 最优阈值：

  * `roberta_globalpointer_adv_seed{seed}_L{L}_bs{bs}_ep{ep}_best.thr.txt`
* 配置与指标（包含 `best_f1 / best_thr`）：

  * `roberta_globalpointer_adv_seed{seed}_L{L}_bs{bs}_ep{ep}_config.txt`
* 可视化（英文标注）：

  * `training_loss_seed{seed}_L{L}_bs{bs}_ep{ep}.png`
  * `dev_best_f1_seed{seed}_L{L}_bs{bs}_ep{ep}.png`
  * `dev_f1_by_threshold_seed{seed}_L{L}_bs{bs}_ep{ep}.png`

---

### 5.4 多 seed 统计 + logits 集成（ensemble）评估

在你已经训练了多个 seed（例如 42/43/44/46/48）后运行：

```bash
python ensemble_and_stats.py \
  --seeds 42 43 44 46 48\
  --max_len 256 \
  --batch_size 4 \
  --epochs 18 \
  --model_dir ./models \
  --out_dir ./models/ensemble_out
```

脚本功能点（与你代码一致）：

1. 读取每个 seed 的 `*_config.txt`，解析 `best_f1 / best_thr`
2. 输出每个 seed 结果 + mean/std
3. 加载各 seed 的 `*_best.pt`，在同一 dev 集做 **logits 平均集成**
4. 集成阈值：默认取各 seed `best_thr` 的均值
5. 保存图：

   * `ensemble_out/f1_seeds_and_ensemble.png`

---

## 6. 评测指标：Strict F1（严格匹配）

本项目使用 **Strict span-level F1**：

一个预测实体只有在以下全部一致时才算 TP：

* `doc_id` 相同
* `start` 相同
* `end` 相同
* `label/type` 相同

用集合形式统计：
`(doc_id, start, end, label)`。

---

## 7. 长文本说明（与当前实现一致）

当前训练采用固定 `max_len` 截断（`padding=max_length`, `truncation=True`）。为避免截断导致的监督噪声，训练前会做**实体可见性过滤**：只保留仍映射到有效 token 的实体。

若你要覆盖完整长文本，可扩展：

* 滑窗（stride）训练/推理 + 跨窗合并
* 文档级去重、段落过滤等后处理（报告中已提及对部分实体有效）

---

## 8. 常见问题排查

* **标注不匹配**：`data_utils.py` 会严格检查 `text[start:end]` 是否等于 `.ann` 中实体文本，不一致将跳过该样本
* **某个 batch 没有正样本**：训练脚本在第一个 batch 会提示 `labels.sum()==0`，通常与类稀疏/截断过滤有关
* **CUDA OOM**：GlobalPointer 计算复杂度与 `L^2` 相关，优先降低 `--batch_size` 或 `--max_len`
* **RoBERTa 路径**：脚本目前用本地 HF cache snapshot 路径；若跨机器运行，需确保该路径存在或改为模型名下载


