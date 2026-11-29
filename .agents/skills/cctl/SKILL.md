---
name: cctl
description: 为本项目在 Cybertron 查询自己的资源和任务，按用户指定的 beijing、model-autosft、HIGH 约束提交计算 job。
---

本项目操作摘要依据用户提供的 `/home/lif/.local/bin/.cursor/skills/cctl/SKILL.md`（v0.0.22）与已成功任务整理；原机器路径不要求在 devspace 存在。

完整原文见 [references/cctl-full.md](references/cctl-full.md)，按源文件逐字保留。登录、profile、任务参数、镜像、文件系统等操作细节可按需查阅对应章节；原文中的通用示例仍须遵守下面的本项目资源与目录约束。

**固定约束：** cluster `beijing`、资源池 `model-autosft`、priority 預設 `HIGH`，同時最多一個活動或提交不確定的 HIGH 任務；新建 devspace 必须 GPU=0。GPU 通过 job/pytorchjob，每项任务最多8 GPU；GPU任务默认8卡，Meta-Agent可按需选择1–8卡，纯CPU任务使用0卡。不得停止、删除、抢占他人任务。
2026-10-30用户更新：自有GPU任务并发上限为5个（含排队、启动和运行），每任务最多8GPU；提交前按--own与intent对账，不为腾资源停止其他实验。
只写 `/user/lyh4170`；现有模型和已获许可的来源配置只读。不改 `$HOME`，也不打印认证材料。

主線評測固定1張GPU、1個TP=1 Qwen vLLM副本，L2/L3各40局、共用80局佇列，max_num_seqs=80，最多同時80局。單檔仍為40局。GRPO訓練卡數與rollout設定不改，獎勵仍用同任務CPU的270M oracle；訓練內驗證只用allocation中的1卡。GPU排程由Executor每600秒查詢。

2026-11-03 使用者明確更新授權：預設 HIGH，同時最多一個活動或提交不確定的 HIGH 任務；這取代參考原文中的歷史 NORMAL 限制，官方原文仍原樣保留。提交不確定先對帳，不搶占或停止其他任務。

先 `CCTL_NO_UPDATE_CHECK=1 cctl pool list --own --no-input -o json`。
训练/评测优先交给 `scripts/rsi.py` 的冻结 manifest 与防重机制；一般不手写第二套提交。
需要独立诊断 CPU job 或部署自有依赖时，使用 `docs/rsi-submission-and-files.md` 的已验证参数模板和唯一 description。

- 常规查询和创建用参数数组传 `--no-input -o json`，不要拼接包含未转义代码的 shell。
- `--entry` 是远端 shell 文本，使用 `shlex.join` 包裹每个参数。不要将 JSON 编码当 shell 转义。
- 新格式先用 `cctl job create ... --dry-run` 核对实际request。通过 `-f` 提交时，环境变量写入JSON的 `envVars: [{"name":"KEY","value":"VALUE"}]`，不要写未识别的 `envs`，也不要假定 `--env` 会覆盖文件主体；纯flags提交可用 `--env KEY=VALUE`。平台最多64个环境变量，每个value最多4096字符；不要把大资产塞进单个变量。
- 提交后保存 ID、description、资源、manifest SHA 和产物目录；断线先查已存在的任务。
- 本机已验证的日志格式为 `cctl job logs ID --pod job-rsi-ID-main-0 --page-size 200`，不附加 `-o json` 或 `--no-input`；先用 get 核对任务身份。
- `cctl file-task` 是远端文件间操作，不是本机上传命令；当前 CLI 没有已验证的 devspace exec。用户负责首次上传本机代码和模型。

来源示例与任务 ID、共享盘和使用命令见 `docs/rsi-submission-and-files.md`。配置复制已完成，不重复复制或覆盖来源。


2026-11-29 驗證排程：後續採用新版受保護快照的 L2/L3 各40局驗證固定只用1卡、1個 TP=1 vLLM，max_num_seqs=80，總並發最多80局。GRPO訓練卡數與rollout設定不改；訓練內驗證仍保留原allocation。舊凍結任務不熱更新，保留原排程與歷史回執。
