# LLMGo! · Chess-R1 GRPO

遠端專案根目錄是 `/user/lyh4170/LLMGo!`。以 Qwen3.5-4B 為初始學生，使用 Chess-R1 非思考 prompt、Lichess 棋題、searchless 270M reward model 與 verl GRPO 訓練。Phase 1 Meta-Agent 只研究 RL，固定 prompt、空 skills、無 harness，禁止 SFT；Phase 2 是獨立的固定權重研究，可選 base 或 Phase 1 checkpoint，自由修改 harness、追加提示和 skills；禁止訓練的規則只透過 Meta-Agent prompt 約定，違反判 0 分。開發驗證是 Qwen 對 Fairy-Stockfish L2、L2.5、L3；保留的最終測試是 Qwen 對 DeepSeek Flash non-thinking。詳見 [研究階段規則](docs/phase1-rl-scope.md) 和 [訓練目錄逐檔審核](docs/training-module-audit.md)。

## Meta-Agent 執行方式

DeepSeek API 與按需 GPU Qwen 共用同一套 Codex 工具、研究規則、提案交接與網頁。
Qwen Meta 使用 Qwen3.8-27B、thinking 開啟，每次研究／checkpoint 審查才申請1張H800，
完成後釋放；Student 仍為 non-thinking。Meta 卡可用 model-autosft／NORMAL，
或 model-new、model-claw-tool、model-codeagent2／PREEMPTABLE，優先選空閒 H800 較多的池。
HIGH 名額保留給學生訓練；Meta 的 NORMAL／PREEMPTABLE 推理不占用該名額。
被 kill 的嘗試無效，先丟棄其工作副本修改，再重新選池。完整啟動、乾淨研究起點、
重試與網頁說明見 [Meta 執行方式](docs/meta-execution.md)。新研究需明確啟動，安裝不恢復舊研究。

新 Meta 研究的證據定位、完整棋譜統計與提案交接見 [操作手冊](docs/meta-research-operations.md)；
不含歷史結論的訓練介面見 [新研究 GRPO 操作](docs/clean-grpo-pipeline.md)。

## 目錄

| 路徑 | 用途 |
| --- | --- |
| `assets/models/Qwen3.5-4B/` | 學生 HF 權重與 tokenizer |
| `assets/models/searchless-270M/270M/` | Chess-R1 動作價值 reward model |
| `assets/datasets/lichess/20261103/boxed-nonthinking-v2/` | 新研究唯一提供的完整 Lichess 訓練池及分類索引，已排除現有 dev/test；使用前核對 verification.json |
| `assets/vendor/Chess-R1-830c0597/` | searchless Chess 上游原始碼 |
| `assets/engines/` | Fairy-Stockfish 與 NNUE |
| `configs/grpo/default.json` | GRPO 配方模板 |
| `scripts/run_grpo.py` | Worker 研究任務入口與模型導出 |
| `scripts/train_chess_r1.py` | verl GPU 訓練入口 |
| `src/llmgo/training/chess_r1_verl.py` | verl GRPO 實作 |
| `src/llmgo/training/chess_r1_reward.py` | 270M reward 呼叫與計分 |
| `scripts/run_deepseek_loose.py` | DeepSeek Flash 棋局評測 |
| `scripts/run_final_test.py` | 選定成果與 DeepSeek Flash 的保留最終測試 |
| `var/runs/<實驗ID>/` | 配方、訓練、評測、棋局事件與日誌 |
| `var/campaigns/<campaign>/` | Controller、Meta-Agent、Executor 狀態 |
| `var/workspaces/` | Meta-Agent 每輪可編輯副本 |
| `var/runtime/` | 暫存與服務日誌 |

大型權重、parquet、引擎、實驗輸出和憑證留在遠端，不進 Git；原始碼、配方、測試與文檔進 GitHub。逐檔 SHA-256 資產搬遷回執在遠端 `var/migrations/20261102/assets.json`。資料有 99,571 筆訓練、2,291 筆驗證、23,243 筆測試。詳細內容見 [GRPO pipeline](docs/grpo-pipeline.md)。

預設仍用現有篩選資料。Meta-Agent 可自行決定是否使用新的完整 Lichess 訓練池，以及如何篩選、混合或安排課程；也可修改超參、reward 等 RL 設計。初始 Qwen3.5-4B checkpoint、prompt 與 non-thinking 模式固定。每輪記錄選樣程式／查詢、ID 清單、分類統計及基於敗局的假設，不要求資料選樣 random seed 或算力預算比較。可選選樣工具支援分類配比（如 `fork=1 pin=2`）、難度範圍及唯讀預覽；不強制使用，也可自行寫選樣程式。工具與範例見 [Lichess 資料使用](docs/lichess-data.md)。

GRPO 預設 KL loss 係數為 `0.05`，entropy coefficient 為 `0`；實際 verl 設定由 `src/llmgo/training/chess_r1_config.py` 產生。Entropy 診斷仍保留。

訓練回答上限預設 16,384 tokens，可在新配方設定為 512–16,384 的整數；生成長度、上下文與整組截斷過濾共用相同設定。共用程式已整合研究中發現的首次啟動、權重索引與補採樣修復，採用方式及驗證見 [維護紀錄](docs/grpo-maintenance-20261104.md)。既有 campaign／任務使用原先凍結版本，發布 live 檔案不會自動替換其快照。

## 執行

在遠端 **0 GPU devspace** 啟動研究（沿用現有網頁）：

```bash
cd '/user/lyh4170/LLMGo!'
export RSI_PYTHON=/user/lyh4170/venvs/llmgo-rsi-control-20261022/bin/python
export CCTL_SERVER=https://cybertron.modelbest.co
export CCTL_NO_UPDATE_CHECK=1
bash scripts/start_rsi.sh --campaign chess-grpo-v1
```

此命令會檢查認證並背景啟動 Controller 和獨立 Executor；已有同名服務則沿用。若要在當前 devspace 額外啟動網頁，可加 `--web`，預設埠 7860。日誌分別在 `var/campaigns/chess-grpo-v1/controller.log`、`executor-service.log`，啟動檢查記錄在 `var/readiness`。`--status` 看狀態，`--logs` 跟隨日誌。

在遠端自己的 GPU job 中，Worker 研究任務可使用：

```json
{"argv":["{python}","scripts/run_grpo.py","--output","{output}","--model","{model}"],"resources":{"gpu_count":8,"cpu":64,"memory_gib":512}}
```

配方凍結於 `var/runs/<實驗ID>/grpo/recipe.json`，原生 verl checkpoint、指標與 oracle 日誌在 `grpo/`，每次驗證的 HF 模型在 `scaling/models/step-N/`，供 Controller 收集的 `submission.json` 在實驗根。作業限 `beijing / model-autosft`，預設 HIGH，同時最多一個活動或提交不確定的 HIGH 任務；每項最多 8 GPU，devspace 0 GPU。

操作員可另提交固定配方、只訓練與匯出的獨立實驗：該配方指定 `training_review=false`、`puzzle_validation=false`，保留 checkpoint 儲存與 GRPO 指標，完整用法見 [GRPO pipeline](docs/grpo-pipeline.md)。這不改變新 Meta 研究的自主選樣及每5步 L2/L3 驗證預設。

遠端已有專用 verl、teacher 與推理環境。首次新 campaign 用 `bash scripts/start_rsi.sh --campaign chess-grpo-v1 --web`；不沿用舊 campaign 的凍結快照。詳見 [RSI 操作](docs/rsi-operations.md)。網頁讀取 `var/runs/` 的指標和日誌，驗證棋局的 `events.jsonl` 可逐手復盤，包含輸棋每一步、模型回覆和隨機後備。

Meta-Agent 可提交單檔 L2、L2.5、L3 驗證，或以 `--full-panel` 同時提交 L2/L3。只有 L2 和 L3 兩檔齊備時才更新可比較的驗證分數。選定成果後，在獨立的 1 GPU job 執行 `scripts/run_final_test.py`，預設 10 局、白黑各 5 局，對手為 DeepSeek Flash non-thinking；所有原始走棋與回覆存於 `var/runs/<實驗ID>/final-test/`。`run_deepseek_loose.py` 是 DeepSeek 對 Fairy 的參考流程，不是 Qwen 對 DeepSeek 的最終測試。密鑰在 `/user/lyh4170/.config/llmgo/deepseek-api-key`，只對 DeepSeek API 使用內部白名單代理。

最終測試預設十局；`--games 20 --parallel-games 20` 可在單卡並行二十局、白黑各十局。使用同步排程和 PIECEWISE CUDA Graph，服務就緒後直接開始正式對局。任何基礎設施失敗保留原始記錄，不發布完整成績或算作棋局敗局。API provider 與模型名稱須先核實，詳見 [RSI 操作](docs/rsi-operations.md)。

## 研究起點

新 RL 研究不帶入歷史預選訓練集：先從完整 Lichess 訓練池自主選樣，將選出的 train.parquet 填入實驗配方（模板 train_file=null）。選樣助手可選，選樣本身必須完成。原有研究的資料、checkpoint 與凍結配方保留供續跑／核對。使用 scripts/prepare_qwen_research.py 建立 v2 乾淨起點，資產僅列出本次所需的模型、reward 依賴及訓練池；共用帳號檔案系統不是權限隔離。

新 campaign 從 Qwen3.5-4B、固定 Chess-R1 非思考 prompt 開始，先做 L2、L3 各 40 局基線，再提出 Phase 1 RL 研究。現有 campaign 恢復持久狀態；已啟動的 job 使用提交時的凍結快照，live 倉庫更新不會熱改已有實驗。

預設每 5 個 GRPO step（verl `global_step`，每步含多次 optimizer minibatch 更新）完成 L2/L3 各 40 局驗證，由 Meta-Agent 選擇 continue / replan / finish，保留中間 checkpoint、原始分數與 observed-best 曲線。Controller 使用外部 Executor，GPU 排程查詢間隔 600 秒。流程與輸出路徑見 [分段訓練說明](docs/training-reviews.md)。

L2/L3 基線和驗證共用 80 局佇列，每檔 40 局、白黑各 20 局。每卡一個 TP=1 vLLM，max_num_seqs=20，每副本最多 20 局並行；8 卡可同時進行 80 局（每卡約 10 局），1 卡時最多並行 20 局，其餘排隊。兩檔各自保存指標和完整棋譜。新受保護驗證版本固定此政策，覆蓋相容 site 中的舊併發值；GRPO 訓練 rollout 384 seqs 和獨立 DeepSeek 測試不受此更改影響。

網頁評測表按 L2、L3 分行顯示勝／和／負、勝率與得分率；跨難度總表與 GRPO 的每個 checkpoint 表另列兩檔的實際局數。新驗證每檔40局，歷史20局批次保留各自分母，不因預設值更新而重算成40局。勝率為勝局／有效完成局，得分率為（勝局＋半數和局）／有效完成局。

網頁新增「Harness / Skills · 研究與驗證」獨立專欄，可另選 harness 研究、查看基線及每輪方案、L2／L3 即時進度與勝和負，並直接開啟對局復盤。詳見 [RSI 操作](docs/rsi-operations.md)。

「GRPO · 訓練指標」為獨立區塊，可選每次 RL 實驗，查看 Reward、270M Q、Reference KL、entropy、合法／格式比例、回答長度、梯度、policy loss 與零優勢組比例。每 15 秒從遠端指標檔增量讀取，支援任意標量曲線與逐步表格；沒有完成更新時顯示等待，不把採樣或準備階段的目標 step 當成已完成訓練。此顯示只讀檔案，不呼叫模型或查詢排程器。

審查沒有固定的 15 分鐘期限；每次 L2/L3 完整驗證後，Worker 在安全 checkpoint 等待 Meta-Agent 的有效決策。歷史過期交接可經 operator 驗證後恢復，詳見 [分段訓練說明](docs/training-reviews.md)。

DeepSeek 最終測試在 vLLM 服務就緒後直接開始正式對局，不額外執行 128-token／120 秒啟動生成檢查；正式學生與對手請求均不設客戶端逾時。既有排隊任務沿用原凍結程式，須新提交才採用更改。

棋局規則更新：後續 L2/L3 驗證與 DeepSeek 獨立測試啟用五次重複局面自動和棋，上限為 300 個半步（150 回合）。逼和、常見子力不足、五十步自動申請判和的原設定保留；三次重複局面仍不啟用。達步數上限前先判定將死等正常終局，舊凍結任務及歷史結果保留原規則。

## Phase 2：固定權重，研究 harness 與 skills

使用獨立的 `phase2_prompt_only` campaign。起點預設為 base Qwen3.5-4B，也可用 `init --checkpoint <Phase1-HF-checkpoint>` 指定 Phase 1 成果。每輪評測完成才喚醒 Agent，Agent 可繼續研究或交付目前／此前最佳候選。Phase 1 的 RL 流程仍為預設。

Meta-Agent 的完整 Phase 2 prompt 在 [phase2-meta-prompt.md](docs/phase2-meta-prompt.md)，專用技能在 [.agents/skills/rsi-phase2/SKILL.md](.agents/skills/rsi-phase2/SKILL.md)。禁止訓練、保持指定 checkpoint／non-thinking 等研究限制只寫在 prompt，不增加訓練行為偵測或命令攔截。harness 可自行載入任意 skills、輔助程式與資源，並取得完整走棋歷史。

網頁「Harness / Skills · 研究與驗證」有獨立研究選單，顯示基線、每輪候選、正在評測的版本、L2／L3 各自的進度與勝／和／負、方案及 skills 檔案清單。可選歷史版本，點對局直接在「學生 · 對局與復盤」查看提示與回答；每15秒只讀既有結果，完整結果與暫時統計分開標示。最終 `final-candidate.json` 指向原 checkpoint 和完整凍結 harness／skills；DeepSeek 最終測試可用 `--final-candidate` 載入此組合。初始化、介面、停止與測試命令見 [Phase 2 操作](docs/phase2-prompt-research.md)。Phase2已與最新main框架整合；DeepSeek thinking專用site與獨立來源準備入口見上述操作文件。發布程式不會自動啟動研究。

網頁新增「DeepSeek · 最終測試」獨立專欄，每15秒從遠端 `var/runs` 讀取進度、逐局紀錄與正式結果，顯示學生勝／和／負、勝率與得分率，各次重試分開。沒有完整 `final-test/result.json` 時標為暫時統計；中斷留下的 `playing` 僅是磁碟紀錄，頁面列出最後落盤時間，不自行查詢平台。點各局「復盤」會載入同一頁的「學生 · 對局與復盤」棋盤，也可在其範圍選擇「DeepSeek 最終測試」。保留完整走棋、學生提示／回答、fallback 與原始事件的位元組引用；更新不會把測試分數寫入 Meta-Agent 的開發驗證或 Memory。

DeepSeek 的回答原本已保存在各局 `events.jsonl` 的 `opponent_move.diagnostics.raw_output`。復盤右側新增「DeepSeek · 對手輸出」，依棋盤所選半步顯示最近一手對手的原始回答、請求／返回模型、解析 SAN／UCI、實際落子、fallback 原因、finish reason 與 token 數；可讀取該筆原始事件。學生提示和回答維持獨立，不會混入對手文字。尚未記錄的回答不會從較晚棋步帶回較早局面。

答案解析現統一為 `last-box-san-v1`：Qwen 與 DeepSeek 都取回答中最後一個 `\boxed{...}`，接受前後解釋文字，只驗證最後一盒的合法標準 SAN。先前盒子可不同或非法；最後一盒非法、未閉合或回答被截斷時仍拒絕。原始 prompt、non-thinking、模型與取樣超參不因本次更新變更。這也適用於使用同一函式的 RL reward；新的驗證／最終測試 protocol 記錄 `answer_parser`。舊凍結任務繼續其原解析器，歷史棋局與分數不改寫。

DeepSeek 逐局表格和復盤診斷新增學生／DeepSeek 各自的「隨機後備」次數與原因。統計來自已執行的 `student_move.source=random` 和 `opponent_move.diagnostics.fallback_reason`，不把模型正常的隨機採樣或 forced move 算進去，也不重複計數 `fallback` 診斷事件。`python scripts/report_random_moves.py /user/lyh4170/LLMGo!/var/runs` 可為現有棋譜寫入衍生的 `final-test/random-moves.json`；原始事件不修改。網頁讀取這份索引，並可在缺少索引或有新增事件時增量統計，保持歷史記錄按當時實際執行計數。

L2/L3 正式學生推論請求預設不設客戶端時間期限（`timeout=None`），等待完整回覆或實際連線錯誤；移除舊 600 秒限制。GPU 排程輪詢仍每 600 秒一次，兩者獨立。既有凍結任務保持原設定，後續需以含此修復的新受保護快照建立任務。

驗證與最終測試也不設 vLLM 服務就緒總期限、harness 執行期限或 UCI 通訊期限。引擎程序退出與真實連線錯誤仍記為執行失敗；L2/L3 對手的搜尋深度／思考時間、16384-token 回答上限、300 半步與判和規則保持原評測協議。主研究須在暫停且無活動任務時執行受保護驗證版本遷移，不能只更新 live 就沿用舊快照。

獨立 checkpoint 比較使用 `configs/evaluation/checkpoint-elo-20261106.json`：base 與五份已訓練權重各一個 model-new／PREEMPTABLE／1 H800 任務，每模型 40 局、白黑各 20，每卡 40 局並行且 vLLM max_num_seqs=40。沿用現有 DeepSeek non-thinking、last-box-san-v1、300 半步、五次重複判和及無請求逾時的最終測試協議。網頁「Checkpoint · Elo 對戰」讀取遠端衍生目錄，整批完成才顯示表現分；Teacher 固定 1800，得分率取最近整數百分比（半入）後查 FIDE 8.1.1 表，全勝／全負以名義 ±800 記分，非官方人類 Elo。詳見 [checkpoint 比較](docs/checkpoint-benchmark.md)。

Qwen3-8B-Chess 獨立對戰使用主研究累積 20 步的 j000010 step-5：hf-mirror 下載並固定對手版本，model-new／PREEMPTABLE／1 H800 同卡雙 vLLM，各自 non-thinking、16,384 tokens，40 局／40 並行，白黑各 20。網頁另列 Qwen3-8B-Chess 專欄，並在「學生 · 對局與復盤」保留雙方原始輸出與隨機後備統計。設定與啟動入口見 [本地對手評測](docs/local-chess-match.md)。


2026-11-16 現行啟動規則：Meta 使用 Qwen3.8-27B thinking，128K context／64K最大輸出／56K compaction，
學生仍是固定 Qwen3.5-4B non-thinking。學生訓練使用 model-autosft／HIGH，同時最多一個活動或提交不確定的 HIGH。
Meta 推理使用 model-autosft／NORMAL，或 model-new、model-claw-tool、model-codeagent2／PREEMPTABLE；不使用 HIGH。
獨立驗證使用 model-autosft／NORMAL；訓練 allocation 內的每5步驗證仍沿用該 HIGH allocation。
此規則取代 11月13日禁用 model-autosft 的規則。新研究由使用者明確啟動，不恢復舊研究。
詳見 [Qwen3.8 操作說明](docs/qwen38-meta.md)（在docs目錄閱讀時使用 qwen38-meta.md）。
訓練審查交接必須包含當前context的 training_review.request_id、action、reason、selected_step；
執行 check_research_proposal.py 檢查後才交接，格式錯誤留在本回合修正。

操作員獨立 baseline 在 `operator_baselines/l2_score_curriculum/`：原始4B起跑、
8 H800／HIGH、20 GRPO步，step0/5/10/15/20以40局L2得分率決定下一段資料難度。
相鄰增加至少10個百分點才升一檔；保留完整模型、optimizer及資料狀態。
此目錄不納入一般研究快照或新Meta乾淨起點。GRPO指標欄另顯示難度與升級決策。

2026-11-27：GRPO 的 vLLM `execute_model`／`sample_tokens` RPC 改為無期限等待，
取代訓練入口原來的1800秒設定；訓練程序、Ray 與 spawned EngineCore 共用
專用 startup hook，生效值寫入 `grpo/rpc-timeout.json`。詳見 `docs/rsi-operations.md`。
