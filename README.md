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

# 查看评估报告与典型误判样本
uv run nina eval --task spam
uv run nina errors --task spam --limit 15

# 预测单条 / 邮件 / 文件 / 标准输入
uv run nina predict --text "恭喜您中奖5000元，点击 https://win.example.com 领取" --json
uv run nina predict --subject "Meeting tomorrow" --text "Please review the attached notes."
uv run nina predict --file messages.jsonl --json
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
