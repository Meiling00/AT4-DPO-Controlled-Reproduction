# AT4 大语言模型直接偏好优化的控制实验与复现分析

王美玲（D26092100304）｜澳门城市大学数据科学博士课程｜2026-11-28

## 研究任务与主要结果

在固定的 SmolLM2-135M 基础模型、416 组 HH-RLHF helpful-base 配对（训练 256、验证 64、测试 96）和 9,216 个输出适配器参数下，对照 Base、SFT 和 DPO（beta=0.1、0.3、0.5）。训练设置保持一致，每个训练条件执行 3 个随机种子。以验证严格准确率选定 beta，同分优先较小的 beta。选定 beta=0.1 的严格测试准确率为 44.79%，基础模型为 45.83%，SFT 为 44.10%；词元平均准确率分别为 70.83%、62.50%、64.24%。这是小规模核心目标复现，不是原论文全部实验或标准 LoRA，也不是生成质量评测。

额外探索从相同 SFT 检查点出发继续 SFT 或转入 DPO，各再训练 3 轮。主实验完整从头重跑一次，metrics、history 和 per_pair 文件字节一致（results/replay_check.json）。离线规则式 Agent 的步骤预算对比另存于 results/agent，不属于模型性能评测。

## 文件结构

```
src/
  download_inputs.py     # 公开输入下载、文件校验
  prepare_data.py        # 确定性主题筛选、划分、分词检查
  run_experiment.py      # 冻结主体、适配器、主实验与逐对结果
  two_stage.py           # 同 SFT 初始化的探索性比较
  analyze.py             # 汇总、bootstrap、分组、失误及图表
  check_replay.py        # 检查完整主实验重跑是否一致
  agent/                 # 离线规则任务源码与固定来源卡
data/
  manifest.json          # 原始文件 SHA-256、划分数量、子集 SHA-256
  selected_ids.csv       # 原始官方 split + 0-based 行索引，可追溯
results/
  metrics.csv / history.csv / per_pair.csv
  summary.csv / paired_bootstrap.csv / length_slices.csv / cases.csv
  two_stage.csv / two_stage_per_pair.csv / two_stage_config.json
  provenance.json / replay_check.json / run.log
  *.png                  # 真实运行结果绘制
  adapter_*.pt           # 小型输出适配器状态，不含基础模型
  agent/                 # 实际调用及验证结果
  at3_pilot/             # 上阶段历史结果，仅供背景对照
paper.pdf
```

## 运行环境

实测 Python 3.12.14、PyTorch 2.8.0+cpu、transformers 4.57.1、NumPy 2.5.5、8 CPU 线程。主体计算使用 BF16，适配器及归一化使用 FP32。推荐具有 BF16 指令支持的 x86 CPU，至少 4GB RAM、2GB 可用磁盘空间（安装依赖另计）。首次获取公开模型及数据需联网，之后实验不依赖 API；数据和基础权重不随仓库再分发。

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -r requirements.txt
python src/download_inputs.py
python src/prepare_data.py --model-dir cache/model --data-dir cache/data --output generated_data
python src/run_experiment.py --model-dir cache/model --data generated_data --output rerun --cache cache/features.pt --threads 8
python src/two_stage.py --cache cache/features.pt --data generated_data --results rerun --threads 8
python src/analyze.py --results rerun
python src/check_replay.py results rerun rerun/replay_check.json
python src/agent/run.py rerun/agent
```

跨 CPU / 软件版本可能有浮点差异，同环境实测一致。若 check_replay 提示不同，检查版本、输入哈希和逐对结果，而不是修改记录。两个实验条件的训练损失不同尺度；跨方法比较使用验证集统一 beta=0.1 的 DPO loss。报告的 95% 区间是固定已训练种子下按配对提示重采样的描述性区间。

## 来源与边界

- DPO 原论文：https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html
- 模型（固定提交）：https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2
- 数据：https://huggingface.co/datasets/Anthropic/hh-rlhf （helpful-base）。原始数据由 Anthropic 发布；遵循其许可。仓库只提供行索引与哈希，下载脚本不会将数据上传到其它服务。
- 主题过滤与词数限制降低样本覆盖；过滤不是完整安全分类，不用于安全能力测试。对新回答的事实性、流畅性或真实用户偏好均未作评测。
- 输出适配器仅对训练中 512 个高频词元施加秩 8 增量；softmax 分母始终覆盖全词表。缓存与直接计算的误差见 provenance。固定参考策略、不截断回答、剔除提示重叠。
- Agent 为确定性规则式流程、自建来源卡及验证器；未调用 LLM，不能解释为模型推理能力。
