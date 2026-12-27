# nina-info-identify

轻量级多语言信息分类框架（Python 3.15+，使用 `uv`、`ruff`、`ty`、`pytest`）。

首期聚焦**中英文垃圾信息 / 垃圾邮件二分类（`ham` / `spam`）**，覆盖邮件、短信、Telegram 群聊等多种文本场景；架构采用任务配置驱动与可插拔分类后端，方便后续扩展到其他分类任务，或接入 ONNX / Embedding / `llama-server` 等增强后端。

## 技术路线

- **首期主力**：双路 TF-IDF（字符 n-gram `2-4` + 词/占位符 n-gram `1-2`，`float32` 稀疏矩阵）+ 线性分类器对比（`logreg`、`linear_svc_cal`、`complement_nb`、`sgd_logreg`），通过 `skops` 安全序列化（不可用时回退 `joblib`）。
- **阈值策略**：默认以**保护正常信息（低误杀）**为优先，在验证集上选择满足 `Precision >= 0.98` 时 Recall 最高的阈值（采用最大间隔中点，若无法达到目标则回退 F1 最优），同时在评估报告中输出 `f1_optimal`、`precision_ge_95/98/99` 供对比。
- **为什么暂不引入 `llama.cpp` / GGUF / PyTorch**：在 4c8g 纯 CPU 机器上，传统线性模型训练秒级、推理亚毫秒级、内存占用小、可解释、且对 Python 3.15 wheel 支持完好；未来若需要处理语义改写/谐音诈骗或零样本冷启动新任务，可通过可选后端接入 ONNX Runtime INT8 或外部 `llama-server` HTTP 接口。

## 快速开始

```bash
# 安装依赖（Python 3.15+）
uv sync

# 查看可用数据集与任务
uv run nina datasets
uv run nina tasks

# 下载、解析、去重并分层划分公开中英文数据集（数据保存在被忽略的 data/ 目录）
uv run nina prepare --task spam --profile default
# 也支持 --profile fast（轻量快速验证）或 --profile full（额外包含 630MB 的 locuoco_email_300k）

# 训练并对比 4 个线性后端，选出最优模型保存到 artifacts/spam/<run_id>/
uv run nina train --task spam --cross-source

# 更快实验：启用多核并行 HashingVectorizer + 收紧 n-gram/长度（结果自动缓存到 data/cache/）
uv run nina train --task spam --vectorizer hashing --char-ngram 2,3 --max-chars 3000

# 最快：编译并使用可选 Zig 底层加速库（46 KB 纯 C ABI .so，零 Python 3.15 ABI 依赖）
uv run nina build-native
uv run nina train --task spam --vectorizer zig_hashing --char-ngram 2,4
uv run nina train --task spam --vectorizer zig_hashing --char-ngram 2,3 --max-chars 3000

# 查看评估报告与典型误判样本
uv run nina eval --task spam
uv run nina errors --task spam --limit 15

# 预测单条 / 邮件 / 文件 / 标准输入
uv run nina predict --text "恭喜您中奖5000元，点击 https://win.example.com 领取" --json
uv run nina predict --subject "Meeting tomorrow" --text "Please review the attached notes."
uv run nina predict --file messages.jsonl --json
```

## 实测基准（4 核 CPU / 8 GiB RAM，Python 3.15.3）

**数据集**：`--profile default` 拉取 7 个公开真实语料共 **156,801** 条原始样本，经跨来源规范化去重（剔除 **39,336** 条重复与 **7** 条标签冲突）后保留 **117,451** 条（train `93,961` / val `11,745` / test `11,745`；`en` 60,571、`zh` 41,920、`mixed` 14,930、`other` 30）。

**后端对比（验证集，目标 `Precision >= 0.98`）**：

| 后端 | 拟合耗时 | PR-AUC | Precision | Recall | F1 | 阈值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`linear_svc_cal`**（胜出） | 20.4s | **0.996904** | **0.9804** | **0.9769** | **0.9786** | 0.4911 |
| `logreg` | 14.7s | 0.996519 | 0.9801 | 0.9720 | 0.9760 | 0.5337 |
| `sgd_logreg` | 4.2s | 0.995464 | 0.9801 | 0.9632 | 0.9716 | 0.5746 |
| `complement_nb` | 0.5s | 0.978894 | 0.9801 | 0.7219 | 0.8314 | 0.9987 |

**最佳模型（`tfidf` `char 2-4` + `word 1-2`，`linear_svc_cal`，6.09 MiB）独立测试集表现**：

- **Overall（n=11,745）**：`Precision=0.9816` / `Recall=0.9789` / `F1=0.9802` / `Acc=0.9828` / `PR-AUC=0.997563` / `ROC-AUC=0.997935`
- **分语言**：`en` F1=`0.9813`（PR-AUC `0.9978`）、`zh` F1=`0.9747`（PR-AUC `0.9962`）、`mixed` F1=`0.9884`（PR-AUC `0.9994`）
- **分场景**：`email` F1=`0.9939`（FPR `0.53%`）、`sms` F1=`0.9843`、`chat` F1=`0.9440`（Telegram 语料含谐音/伪装广告及少量噪声标注）
- **SpamAssassin `hard_ham`**：`2/24` 误报（FPR `8.33%`）

**向量化与缓存加速对比**：

| 向量化方案 | 配置 | 训练集 `nnz` | 首次耗时 | 缓存命中 | 测试集 F1 | PR-AUC | 模型大小 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tfidf`（sklearn） | `char 2-4`，全长 | 75.9M | 166.5s | —（支持缓存） | **0.9802** | **0.997563** | **6.09 MiB** |
| `hashing`（sklearn 4 核并行） | `char 2-3`，`max_chars=3000` | 62.0M | 19.6s（快 8.5×） | **0.23s** | 0.9751 | 0.997190 | 17.88 MiB |
| `zig_hashing`（Zig 0.17 `.so`） | `char 2-4`，全长 | **107.6M** | **9.4s**（快 17.7×） | 1.6s | 0.9760 | 0.997296 | 18.34 MiB |
| `zig_hashing`（Zig 0.17 `.so`） | `char 2-3`，`max_chars=3000` | 62.0M | **5.5s**（快 30.3× / 3.6× vs 并行 sklearn） | 0.3s | 0.9758 | 0.997227 | 17.87 MiB |

**留一来源泛化评估（LOSO，模拟完全未见数据来源）**：

| 留出来源 | 样本数 | Precision | Recall | F1 | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| `uci_sms_spam` | 5,131 | 0.9708 | 0.9756 | 0.9732 | 0.996395 |
| `spamassassin` | 5,819 | 0.7651 | 0.9872 | 0.8621 | 0.976257 |
| `enron_spam` | 29,074 | 0.9476 | 0.8946 | 0.9203 | 0.974394 |
| `ccs_zh_sms` | 13,488 | 0.9370 | 0.5040 | 0.6555 | 0.931433 |
| `telegram_spam_ham_en` | 19,789 | 0.8972 | 0.6470 | 0.7519 | 0.885769 |
| `olivi9_zh_chat` | 11,731 | 0.8972 | 0.4259 | 0.5776 | 0.859958 |
| `trec06c` | 32,419 | 0.6813 | 0.9085 | 0.7786 | 0.744678 |

> 跨源泛化数据清晰表明：域内效果极好（F1 0.98），但面对**全新领域的中文群聊/谐音广告（`olivi9_zh_chat`）**或**年代差异大的语料（`trec06c`）**时召回率明显下降。

## 进阶实验：Zig 真 TF-IDF / 繁简与拼音 / `model2vec` 语义融合 / 外部 Benchmark

安装可选增强依赖（Python 3.15.3 均已验证预编译 wheel）：

```bash
uv sync --extra zh --extra semantic
uv run nina build-native
```

**受控 A/B 对比（`logreg`，目标 `Precision >= 0.98`）**：

| 方案 | 向量化耗时 | 测试集 F1 | PR-AUC | `ccs_zh_sms` LOSO F1 | `olivi9_zh_chat` LOSO F1 | `trec06c` LOSO PR-AUC | 模型大小 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zig_tfidf`（`char 2-4`，`min_df=3`，200k） | **14.8s** | 0.9722 | 0.996218 | 0.6405 | 0.5299 | 0.8909 | **2.23 MiB** |
| `+ zh_norm + pinyin + sqrt 加权` | 16.5s | **0.9776** | 0.997306 | 0.7384 | 0.5714 | **0.9135** | 2.92 MiB |
| 纯 `model2vec`（无稀疏特征） | 115.2s | 0.5539 | 0.940506 | 0.5867 | 0.3647 | 0.8258 | <0.01 MiB |
| **HYBRID 全融合（`+ model2vec`，`w=1.5`）** | 缓存复用 | 0.9758 | **0.997395** | **0.8454**（+20.5%） | **0.7427**（+21.3%） | 0.8777 | **2.92 MiB** |

**独立外部 Benchmark 横评（26,054 条零泄漏样本，永不进训练）**：

```bash
uv run nina benchmark prepare
uv run nina benchmark run
```

| 模型 | `ling_spam`（EN 邮件，n=2,605） | `fbs_zh_sms`（14 类中文伪基站，n=14,074） | `ccs_promo_boundary`（营销边界，n=9,375） |
| --- | --- | ---: | ---: |
| `tfidf linear_svc_cal`（旧基线） | P `0.6651` / R `0.9815` / F1 `0.7929` / PR-AUC `0.9573` | 召回 `0.7831` | 标记垃圾 `0.6611` |
| `zig_tfidf logreg` | P `0.6882` / R `0.9838` / F1 `0.8099` / PR-AUC `0.9700` | 召回 `0.7674` | 标记垃圾 `0.6421` |
| `zig_tfidf + zh_norm + pinyin + sqrt` | P `0.7302` / R `0.9815` / F1 `0.8374` / PR-AUC `0.9797` | 召回 `0.7927` | 标记垃圾 `0.7485` |
| 纯 `model2vec` | P `1.0000` / R `0.2794` / F1 `0.4368` / PR-AUC `0.9226` | 召回 `0.2388` | 标记垃圾 `0.2438` |
| **HYBRID 全融合** | **P `0.8668` / R `0.9769` / F1 `0.9186`（+12.6%） / PR-AUC `0.9864`** | **召回 `0.8021`** | 标记垃圾 `0.7076` |

**外部 Benchmark 暴露的关键发现（HYBRID 在 `fbs_zh_sms` 14 类上的召回率）**：
- 高召回类别（**91%–99.7%**）：`FR:Phishing(Other)` 99.7%、`FR:Financial` 99.4%、`AD:Loan` 99.3%、`IL:Fake_ID_and_invoice` 99.2%、`IL:Political_propaganda` 98.6%、`IL:Gambling` 98.4%、`IL:Escort_service` 98.2%、`AD:Real_estate` 97.8%、`AD:Retail` 94.0%、`AD:Other` 91.4%。
- **最大盲区**：**`FR:Phishing(Bank)`（n=1,900）仅 `23.6%`**——因为银行钓鱼短信刻意模仿官方通知口吻，与训练集中的正常通知短信重合度极高。
- **负结果记录（`--profile chifraud --max-per-source-label 20000 --max-chars 1500`）**：引入 `ChiFraud` 后，`ling_spam` F1 升至 **`0.9306`**（P `0.9170`）、`ccs_promo_boundary` 误标降至 `56.4%`，但因 `ChiFraud` 的正常类含大量金融/银行新闻，叠加阈值升至 `0.6409`，导致 `fbs_zh_sms` 召回跌至 **`0.6083`**（`FR:Phishing(Bank)` 跌至 `11.5%`）。因此**默认模型仍保留 `--profile default` 的 HYBRID（`20261227T162742Z_logreg_hybrid`）**，`chifraud` 仅作为可选实验档保留。
- **Zig v3 加速实测**：在 156,546 条（`max_chars=1500`）上，`zh_norm` **`1.1s`**（相对 Python `opencc` **55×**，逐条一致率 **100%**）、`zig_tfidf` **`12.1s`**、`pinyin` 通道 **`18.2s`**（其中 Zig 转换本身仅 `< 0.5s`，相对 Python `pypinyin` **241×**）、`potion-128M` 编码 **`25.0s`**。

## 反馈闭环与目标域阈值重标定

```bash
# 推理时记录灰区不确定样本（默认 score in [0.25, 0.75]）
uv run nina predict --text "..." --log-grayzone

# 手动记录用户纠错
uv run nina feedback add --text "新的诈骗暗语..." --label spam --note "漏报"
uv run nina feedback list

# 合并用户纠错并用 zig_tfidf 快速重训；通过固定验证/测试门禁后才原子切换 latest.json
uv run nina feedback apply --vectorizer zig_tfidf --backend logreg

# 免重训：用少量目标域标注样本重标定阈值
uv run nina calibrate --file target_domain.jsonl --target-name my_group --save
uv run nina predict --text "..." --source my_group
```

## Python API

```python
from nina import NinaPredictor

predictor = NinaPredictor.from_task("spam")
result = predictor.predict_one("恭喜您中奖5000元，点击领取")
print(result.label, result.score, result.threshold, result.language)
```

## 目录结构

```text
src/nina/
├── types.py              # 核心 dataclass 与 ClassifierBackend Protocol
├── text.py               # NFKC/HTML/URL/邮箱/手机号/金额规范化与语种分桶
├── tasks/                # 任务注册表（新增分类任务只需添加配置）
├── datasets/             # 公开数据集注册、缓存下载、多格式解析、去重冲突消解与分层划分
├── models/               # 可插拔分类后端（当前为双路 TF-IDF + 线性模型）
├── eval.py               # 二分类指标、分语言/分来源/分场景评估、阈值扫描与误判挖掘
├── train.py              # 多后端对比、LOSO 跨源泛化评估、manifest/report 落盘
├── predict.py            # 单条/批量推理封装
└── cli.py                # nina 命令行入口
```

## 数据集来源与许可

所有原始数据集仅由脚本拉取到本地 `.gitignore` 忽略的 `data/` 目录，不进入 Git 仓库：

| 名称 | 语种 / 场景 | 说明 | 许可 |
| --- | --- | --- | --- |
| `uci_sms_spam` | EN / sms | UCI SMS Spam Collection（5,574 条英文短信） | CC BY 4.0 |
| `enron_spam` | EN / email | Enron-Spam（~33.7k 英文邮件，含主题） | Public domain / research |
| `spamassassin` | EN / email | Apache SpamAssassin 公共语料（含 `hard_ham`） | Apache public corpus |
| `telegram_spam_ham_en` | EN / chat | Telegram 英文群聊正常/垃圾消息（~20.3k） | WTFPL |
| `trec06c` | ZH / email | TREC 2006 中文垃圾邮件语料（~64.6k） | Academic / TREC research |
| `olivi9_zh_chat` | ZH / chat | 真实中文 Telegram 群组广告/正常聊天（~12.1k） | GitHub public |
| `ccs_zh_sms` | ZH / sms | CCS 中文伪装垃圾短信（保守过滤：仅取明确通知/新闻/沟通/评价作为 `ham`，`label=1` 作为 `spam`） | Academic / GitHub public |
| `locuoco_email_300k` | EN / email | 仅 `--profile full`：250k+ ham/phish/spam 邮件集合（~630 MB） | MIT |

## 扩展新分类任务或新后端

1. **新任务**：在 `src/nina/tasks/` 下新增模块调用 `register_task(TaskConfig(...))`，并在 `src/nina/tasks/__init__.py` 导入即可。
2. **新后端**：实现 `ClassifierBackend` 协议（`name`、`labels`、`positive_label`、`fit`、`predict_positive_scores`、`save`），例如基于 `onnxruntime` 的多语言句向量分类头或外部 `llama-server` `/v1/embeddings` 客户端。

## 开发校验

```bash
ruff check src tests
ruff format --check src tests
ty check
uv run pytest
```
