# 大語言模型偏好對齊：三種訓練流程

比較問題：三種方法如何把偏好資料轉成訓練訊號？

- InstructGPT：先以人工示範進行監督微調，再用成對排序訓練獎勵模型，最後以 PPO 更新生成策略。 [S01]
- DPO：直接以成對回答優化策略，不另行訓練獎勵模型，也不使用 PPO；損失仍以固定參考策略校正優劣回答的分差。 [S02]
- ORPO：把優勢比偏好項加入監督微調目標，在同一階段學習優選回答與區分優劣回答，不需要獨立的參考模型。 [S03]

比較限制：三篇研究並非同一組受控實驗，不能由流程差異推論哪種方法表現最好。

## 來源

- [S01] Ouyang et al. (2022), Training Language Models to Follow Instructions with Human Feedback（§3.5 Training） — https://arxiv.org/abs/2203.02155
- [S02] Rafailov et al. (2023), Direct Preference Optimization: Your Language Model is Secretly a Reward Model（§4 Direct Preference Optimization） — https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract.html
- [S03] Hong, Lee & Thorne (2024), ORPO: Monolithic Preference Optimization without Reference Model（Abstract / Method） — https://aclanthology.org/2024.emnlp-main.626/
