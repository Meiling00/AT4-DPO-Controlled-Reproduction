# AT3 DPO 预训练模型缩小版复现

安装 Python 3.12、CPU PyTorch 和 transformers==4.57.1。具体实测版本见 pretrained_results.json。

从 Hugging Face 模型 HuggingFaceTB/SmolLM2-135M 的提交 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 下载 config.json、tokenizer.json、tokenizer_config.json 和 model.safetensors，放入 MODEL_DIR。
从 Anthropic/hh-rlhf 的 helpful-base 目录下载 train.jsonl.gz 和 test.jsonl.gz，放入 DATA_DIR；结果文件记录了输入文件的 SHA-256。

运行：`python pretrained_dpo.py MODEL_DIR DATA_DIR`。

固定随机种子，对官方训练集与测试集分别采样，剔除完全相同的规范化提示。只选共同上下文、回答非空且序列不超过 128 tokens 的配对。使用回答 token 的对数概率之和，不计提示和 padding。以未更新的模型对每对回答的分差作为冻结参考，更新最后一个 Transformer 层，比较训练前后在同一测试子集上的分差与严格偏好正确率。源码也记录了训练轮次、beta 和学习率。

论文：Rafailov et al., Direct Preference Optimization, NeurIPS 2023。复现的是 DPO 损失和固定参考策略，不复现论文的模型、完整数据规模、SFT 初始化或生成评测；长度不归一化，且小样本单种子，不应直接与原文胜率比较。偏好正确率衡量已有候选的相对概率，不等同于生成回答的质量。
