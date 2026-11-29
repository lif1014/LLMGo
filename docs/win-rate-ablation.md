# DeepSeek · 勝率回饋消融研究

這是現有 Phase 1 Controller／Executor／Worker 的研究層級選項，不改變既有設定的預設行為。
`configs/rsi/site.deepseek-win-rates.json` 使用 DeepSeek-v4.1-flash API thinking，沿用原 DeepSeek
provider 設定與 `high` reasoning effort。Meta 不申請 GPU；學生訓練預設8 H800、NORMAL，
獨立評測 NORMAL。原 Qwen 研究與其 HIGH 訓練可並行，資源不足由平台排隊。

| 設定 | 未指定時 | 本研究 |
| --- | --- | --- |
| `feedback_mode` | `full`，現有完整研究輸入 | `win_rates_only` |
| `dataset_access` | 完整訓練池，無預選子集 | `full_and_preselected` |
| `priority` | 沿用原 site 設定 | `NORMAL` |

本研究從未訓練 Qwen3.5-4B 開始，不帶入舊 Memory、Codex session、提案或研究結論。
完整池 `assets/datasets/lichess/20261103/boxed-nonthinking-v2` 與預篩集
`assets/datasets/chess-r1/boxed-nonthinking-v2/train.parquet` 均可用；後者43,147題、99,571局面。
預篩資料只開放 train，不提供其 dev/test 或舊研究選樣。Meta 自主決定直接用、再篩或改選完整池。
預設配方仍是 `train_file=null`，Agent 在實驗副本明確選擇資料。已有資料／模型不搬移、不覆寫。

## 回饋範圍

Agent 的 `context.json` 與 `validation-feedback.json` 只提供 checkpoint、累積步數、
每檔驗證局數、L2/L3勝率與相對上次的絕對百分點變化。勝率是 wins/games；不提供含和棋半分的得分率。
初始變化為 null，下降保持負值，重新驗證同一權重也保留實測值。

不提供逐局勝負、棋長、FEN、模型回答、fallback、終局原因、敗局分析、原始 metrics／curve
引用或正常訓練指標。原始 Memory 不轉交；標準 CLI 的 status/memory 在此模式也返回投影。
Meta 可閱讀本研究的選樣、資料內容與自己撰寫的方案／筆記。RL reward 計算照舊。
必要執行狀態仍可見；程式錯誤修復不能藉機讀取詳細評測或正常訓練日誌。

初始與每5 GRPO step的L2/L3各40局、300半步、五次重複判和、Student prompt／non-thinking、
checkpoint與審查決策流程均不變。原始 request/checkpoint/metrics 的 SHA 校驗與 decision commit
仍由現有程式執行；Agent 只收到 request_id、步數及可選步數，不能打開原始審查請求。
每輪仍交付選樣查詢／程式或資料沿用記錄、ID清單、分類統計與基於勝率變化的假設。

這是正常輸入接口與 prompt/skills 的行為限制，沒有新增檔案權限沙箱。
同帳號共享盤仍可讀，不能宣稱為 OS 層防讀；Meta 合約禁止透過路徑、Web/API、job logs、
另行學生診斷推論或其他研究繞過回饋範圍。完整棋譜、指標、Memory 與訓練日誌仍保存給操作員，
網頁照常查看。DeepSeek 最終測試不回流 Meta。

## 審查工具與相容性

精簡審查保留原 request_id，但移除 checkpoint／評測引用，因此不可拿精簡 payload
重算完整 request 的 digest。只在 feedback_mode=win_rates_only 的本地提案檢查中驗證
決策欄位；正式 Controller／Worker commit 仍核對原始 request、checkpoint 與 metrics SHA。
其他研究的完整 request 校驗維持原樣。

每個新研究／審查 context 提供 proposal_check_command，指向目前 Controller 的正式校驗工具。
舊候選副本可保持原封不動，也能用此接口完成交接。Meta 不應為修舊校驗器而修改審查副本的程式；
continue 仍必須保留全部訓練程式與配方。框架維護不會自動改動已凍結的候選或 GPU Worker。

若已有明確 ready/continue 交接因框架修補被拒絕，操作員需先核對原交接綁定、保留原結果與修補備份，
僅還原已確認的框架修補，然後用原決策走正常 Controller commit；不能放寬 continue 或偽造新 Agent 決策。
GPU Worker 仍活著時不用重啟或重提，正常 decision/ack 即可接續；已退出的 Controller 需恢復監控。

## 準備與啟動

在遠端自己的0GPU devspace執行；準備僅做一次，已有目錄不覆寫。

```bash
cd '/user/lyh4170/LLMGo!'
CONTROL_PY='/user/lyh4170/venvs/llmgo-rsi-control-20261022/bin/python'
CLEAN='/user/lyh4170/LLMGo!/var/clean-starts/deepseek-win-rates-20261128'
"$CONTROL_PY" scripts/prepare_research.py \
  --site configs/rsi/site.deepseek-win-rates.json --target "$CLEAN"
```

準備會建立新的私人 `var/meta-homes/deepseek-win-rates-20261128`，只從既有
`/user/lyh4170/.codex-rsi/config.toml` 複製 provider 設定（0600），不複製 sessions、AGENTS 或歷史。
provider 設定可能含密鑰，不可輸出或提交 Git。新研究請使用另一份 site，並改用唯一的
codex_home、runtime_root、clean target 與 campaign 名稱；不要重用其他研究的 session home。

若操作員已完成準備，直接從以下啟動；不需要再 prepare：

```bash
CLEAN='/user/lyh4170/LLMGo!/var/clean-starts/deepseek-win-rates-20261128'
bash "$CLEAN/scripts/start_rsi.sh" \
  --site "$CLEAN/configs/rsi/site.research.json" \
  --campaign chess-grpo-deepseek-win-rates-20261128
```

沿用現有網頁 https://cybertron.modelbest.co/beijing/job/1440760/expose/rsi ，在研究選單切換 campaign。
研究記錄在 `var/campaigns/chess-grpo-deepseek-win-rates-20261128`，訓練在對應 `var/runs`，
每輪輸入快照在自己的 workspace/reviews 中。只發布 live 並不熱改現有 Controller 或凍結任務。


2026-11-29 驗證排程：後續採用新版受保護快照的 L2/L3 各40局驗證固定只用1卡、1個 TP=1 vLLM，max_num_seqs=80，總並發最多80局。GRPO訓練卡數與rollout設定不改；訓練內驗證仍保留原allocation。舊凍結任務不熱更新，保留原排程與歷史回執。
