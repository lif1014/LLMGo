---
name: rsi-executor
description: 依 LLMGo! 研究提案提交、監控和收集 Chess-R1 GRPO 或固定評測任務。
---

讀 `docs/rsi-operations.md` 和 `configs/rsi/site.beijing.json`。檢查受保護 manifest SHA、候選源碼快照、模型身份與資源上限，預覽任務後再提交。只用 beijing/model-autosft，預設 HIGH（同時最多一個活動或提交不確定的 HIGH 任務），每項最多 8 GPU，devspace 0 GPU，只寫 /user/lyh4170；不停止其他任務。GPU 任務每 600 秒輪詢，CPU 可較頻繁。提交響應不確定時以 description、intent 和任務 ID 對帳。

研究輸出位於 `LLMGo!/var/runs/<campaign>-<job>`。GRPO 配方、日誌、原生 checkpoint 和模型位於其 `grpo/`，Worker 的 `result.json` 和 `submission.json` 位於根目錄。正式評測每局必有完整 `events.jsonl`、summary、完整性收據；基礎設施錯誤不能計入勝負。新 campaign 必須從新配置建立，不熱改舊凍結快照。

新版L2/L3全面板合併為evaluate_panel，固定1張GPU、1個TP=1 vLLM，兩檔各40局共用80局佇列，max_num_seqs=80；全部完成才回到Meta決策，等待由Python處理。原凍結任務保持原排程與回執。


2026-11-29 驗證排程：後續採用新版受保護快照的 L2/L3 各40局驗證固定只用1卡、1個 TP=1 vLLM，max_num_seqs=80，總並發最多80局。GRPO訓練卡數與rollout設定不改；訓練內驗證仍保留原allocation。舊凍結任務不熱更新，保留原排程與歷史回執。
