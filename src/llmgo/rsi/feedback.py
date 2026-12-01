"""Campaign-local views of validation feedback; original artifacts stay unchanged."""
from pathlib import Path

from .contracts import atomic_json, file_hash, read_json

POOL = 'assets/datasets/lichess/20261103/boxed-nonthinking-v2'
PRESELECTED = 'assets/datasets/chess-r1/boxed-nonthinking-v2'


def win_rates_only(site):
    return site.get('feedback_mode', 'full') == 'win_rates_only'


def levels_view(rows):
    result = {}
    for row in rows:
        ref = row['ref']
        if file_hash(ref['path']) != ref['sha256']:
            raise ValueError('Validation feedback evidence changed')
        metrics = read_json(ref['path'])
        level = row.get('level', metrics.get('protocol', {}).get('opponent', {}).get('level'))
        if level not in (2, 3):
            continue
        stats = metrics['statistics']
        result[f'L{level}'] = {'games': stats['games'], 'win_rate': stats['wins'] / stats['games']}
    return result


def validation_history(memory, state, review=None):
    """Read pinned metrics and curves, never games, timelines or training metrics."""
    points = []
    seen = set()

    def add(rows, **identity):
        refs = tuple(sorted(row['ref']['path'] for row in rows))
        if not refs or refs in seen:
            return
        seen.add(refs)
        levels = levels_view(rows)
        if levels:
            points.append({**identity, 'levels': levels})

    add(state.get('baseline', []), step=0, cumulative_rl_steps=0,
        checkpoint=state['initial']['model_path'], kind='baseline')
    for job in state.get('jobs', {}).values():
        if job.get('kind') != 'research':
            continue
        payload = read_json(job['manifest'])['payload']
        curve = Path(payload['output']) / 'scaling/curve.json'
        if not curve.is_file():
            continue
        for point in read_json(curve)['points']:
            add(point['levels'], job_id=job['id'], step=point['step'],
                cumulative_rl_steps=point['lineage_step'], checkpoint=point['model_path'],
                model_sha256=point['model_identity']['sha256'], kind='training_validation')
    # Standalone validation has no training curve. Retain only its scalar results.
    with memory.connect() as db:
        import json
        events = [json.loads(row[0])['body'] for row in db.execute(
            "SELECT body FROM events WHERE kind='evaluation' ORDER BY rowid")]
    for event in events:
        ref = event['ref']
        if any(ref['path'] in refs for refs in seen):
            continue
        add([event], candidate_id=event.get('candidate_id'), kind='standalone_validation')
    previous = {}
    for point in points:
        for level, stats in point['levels'].items():
            before = previous.get(level)
            stats['change_percentage_points'] = None if before is None else round(
                100 * (stats['win_rate'] - before), 10)
            previous[level] = stats['win_rate']
    return points


def agent_context(memory, state, review=None):
    """Build an allowlisted input rather than pruning the operator's full Memory."""
    summary = {key: state.get(key) for key in ('campaign_id', 'phase', 'round')}
    for key in ('working', 'incumbent'):
        item = state.get(key) or {}
        summary[key] = {k: item.get(k) for k in ('id', 'model_path', 'model_sha256', 'lineage_steps')}
    active = state.get('jobs', {}).get(state.get('active_job')) or {}
    summary['active_job'] = {k: active.get(k) for k in ('id', 'kind', 'status', 'task_id')}
    data = {'full_pool': POOL, 'selection_required': True}
    if state['site'].get('dataset_access') == 'full_and_preselected':
        data['preselected'] = PRESELECTED
        data['selection_required'] = False
    return {'feedback_mode': 'win_rates_only', 'state': summary, 'datasets': data,
        'validation_feedback': {'definition': 'win_rate=wins/games; changes are absolute percentage points',
            'history': validation_history(memory, state, review)},
        'operating_policy': 'Use only this projected context and your own research notes. Do not read raw campaign Memory, evaluation artifacts, training metrics/logs, games, Web APIs or other studies. Do not run student diagnostic inference or request extra detailed feedback. Dataset positions and RL reward computation remain allowed.'}


def review_view(review):
    p = review['payload']
    return {'request_id': review['request_id'], 'payload': {k: p[k] for k in (
        'job_id', 'campaign_id', 'step', 'max_steps', 'available_steps', 'model_path')}}


def publish_context(workspace, context, *, site=None):
    """Save exactly the scalar input delivered for this research/review boundary."""
    if site is not None:
        from .contracts import REPO
        context['proposal_check_command'] = [site.get('control_python', '/user/lyh4170/venvs/llmgo-rsi-control-20261022/bin/python'),
            str(REPO/'scripts/check_research_proposal.py'), '--proposal', str(Path(workspace)/'proposal.json')]
    path = Path(workspace) / 'validation-feedback.json'
    atomic_json(path, context['validation_feedback'])
    return context


def research_instructions(site):
    data = f'完整訓練池為 {POOL}；先檢查 verification.json，再自行選樣並填入實驗 train_file。'
    if site.get('dataset_access') == 'full_and_preselected':
        data += (f'本研究也允許使用 {PRESELECTED}/train.parquet（43,147題／99,571局面）；'
                 '可以直接沿用、再篩選或改從完整池選樣，不強制使用任何一份。')
    return (
        '你是 Phase 1 國際象棋 RL Meta-Agent。這是 win_rates_only 回饋消融研究。'
        '先讀 context.json、validation-feedback.json 與本研究的筆記。評測回饋只有 L2/L3 勝率及變化；'
        '勝率=wins/games，百分點變化不是相對增長或含和棋半分的得分率。不要推測具體敗因。'
        '不可讀取原始 campaign Memory、metrics、curve、棋譜、逐局結果、FEN、學生回答、敗局分析、'
        '訓練指標／正常日誌、網頁 API 或其他研究；也不可自行執行學生診斷推論來取得額外回饋。'
        '資料集中的題目、標籤和答案，以及正常 RL reward 計算仍然允許。'
        + data +
        f"初始 Student 固定為 {site.get('base_model','assets/models/Qwen3.5-4B')}，可從本研究派生 checkpoint 繼續。"
        '僅允許 RL；可改資料、reward、超參及 RL 策略。禁止 SFT、行為克隆與監督蒸餾，違反則零分。'
        'Student 使用原 Chess-R1 prompt、non-thinking 與最後一個 boxed SAN 答案協議；不可改 prompt、'
        '新增 harness.py 或 skills，skills.json 保持空陣列。'
        '首次提交 L2 導向訓練。每輪交付選樣程式／查詢（或沿用資料的記錄）、ID清單、分類統計及基於勝率變化的假設。'
        '沒有詳細敗局證據，不得聲稱看過走法或已定位戰術錯誤。無需 random seed 或算力預算比較。'
        '訓練入口 scripts/run_grpo.py，使用 configs/grpo/default.json 的實驗副本。'
        '初始與每5 GRPO step 驗證 L2/L3各40局、各白黑20局、300半步、五次重複判和；驗證僅用1卡1個vLLM副本、max_num_seqs=80，共80局並發；評測協議固定不可修改。'
        '每次完整驗證後選 continue/replan/finish；continue 保留配方及原生 optimizer/RNG/dataloader，'
        '修改方案用 replan；finish 選一個已評測 checkpoint。審查無固定截止時間。'
        '提案檢查請執行 context.proposal_check_command（Controller 提供的正式工具），不要為了修舊副本校驗器修改研究程式。'
        'continue 時不需修改任何程式或配方；交接問題先用正式工具核對，不能把框架修補混入 continue。'
        'DeepSeek non-thinking 對戰是使用者的最終測試，不作調參依據。'
        f"學生任務使用 beijing/{site['resource_pool']}/{site['priority']}，最多8GPU；獨立評測 NORMAL。"
        'DeepSeek Meta 使用 API，不申請推理 GPU。由 Controller/Executor 提交與監控，GPU排程600秒查詢。'
        '只寫 /user/lyh4170，不停止其他任務或改其他環境。登記 proposal.json 後使用本次 finish_research.py 交接。'
        '只有缺少使用者獨有資訊／權限時才 needs_input；可讀檔、編程與選樣時直接完成工作。'
    )


def turn_prompt(site, *, review=False):
    opening = '讀取 context.json、validation-feedback.json 和本研究筆記。'
    if review:
        return opening + ('訓練已在安全 checkpoint 等待。只根據提供的 L2/L3 勝率歷史決定 continue/replan/finish；'
            '在 proposal.json.training_review 填 request_id、action、reason、selected_step。'
            '不得打開原始審查 request、曲線或棋譜。continue 不改配方；改方案用 replan。'
            '使用 context.proposal_check_command 檢查，再用本次 finish_research.py 交接 ready；不要修改副本校驗器。')
    return opening + ('根據 L2/L3 勝率變化選資料、reward 與 RL 超參，提出可執行訓練方案。'
        '禁止讀取詳細對戰回饋或其他研究。完成 proposal.json 與必要檢查後，使用本次 finish_research.py 交接 ready。')
