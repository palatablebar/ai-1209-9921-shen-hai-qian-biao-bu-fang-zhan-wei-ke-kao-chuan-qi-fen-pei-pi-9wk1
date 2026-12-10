# Functional & Technical Specification

## 1. Data Contracts & Invariants

### 1.1 Candidate Record (`StationSlotCandidate`)

每个潜标布放站位与科考船期候选记录包含：
- `station_id: str` — 深海潜标站位编号（例如 `STA-WNP-01`）。
- `vessel_id: str` — 科考船编号（例如 `VES-HAIYANG-04`）。
- `slot_id: str` — 航段窗口编号（例如 `SLOT-2026Q3-01`）。
- `sector_id: str` — 所属海域桶标识（例如 `SEC-MARIANA`）。
- `event_ts: int` — 观测/排期事件时间戳（Unix 秒）。
- `seq_no: int` — 站位内单调序号。
- `bathymetry_m: float` — 水深特征值（可含高基线偏移，如 `1e7 + delta`）。
- `current_drag: float` — 底层海流阻力特征值。
- `transit_hours: float` — 船只航渡耗时（小时）。
- `swell_height_m: float` — 窗口期有效波高（米）。
- `priority_label: float` — 站位任务优先级标签（0.0 ~ 1.0）。
- `zone_status: str` — 区域状态：`OPEN`、`NO_GO_ZONE`、`MAINTENANCE_IDLE`、`PADDING_SLOT`。

### 1.2 Causal Watermark & Masking Rules

- 若 `event_ts > watermark_ts`，该候选记录被拦截并记入 `future_blocked_count`，严禁参与当前窗口的特征统计、归约与梯度更新。
- 若 `zone_status != "OPEN"` 或任意核心数值为缺失哨兵值（如 `NaN`/`Inf` 或负航渡时长），记录被标记为 `mask_active = False` 并附带 `mask_reason`，下游所有模块保证其零权重、零计数、零梯度贡献。
- 所有通过接入校验的记录按 `(station_id, vessel_id, slot_id, event_ts, seq_no)` 规范键确定性排序。

### 1.3 Five-Mode Numerical Equivalence Contract

对于同一批经过接入过滤的有效候选集合，以下 5 种执行模式必须输出完全一致（归约统计差异 `<= 1e-12`，精排梯度与归一化权重差异 `<= 1e-12`）的结果：
1. **Single-record**：逐条送入归约器与梯度累加器。
2. **Micro-batch**：按微批大小（如 3 或 4）切分执行。
3. **Full-batch**：整批一次性处理。
4. **Shuffled**：输入顺序经确定性随机打乱后处理。
5. **Multi-shard**：按海域或哈希划分为多个独立分片分别归约，再执行分片合并。

此外，向有效批次中任意混入 `PADDING_SLOT` / `NO_GO_ZONE` 掩码记录，输出统计量、梯度向量和有效槽位归一权重必须保持严格不变。

### 1.4 Persistence, Optimistic Locking & Rollback Contract

- `voyage_ver_db` 启用 `PRAGMA journal_mode=WAL` 与 `BEGIN IMMEDIATE` 写锁事务。
- 相同 `batch_key` 重复提交必须触发幂等命中（`idempotent_replay=True`），不得重复累加状态或重复更新精排权重。
- 迟到站位撤回（`retract_ids`）必须从已提交定点数状态中精确扣减对应整数贡献并记录撤回账本，重复撤回同一提交键保持幂等无副作用。
- 规则版本切换与回滚必须校验 `expected_version`；若并发修改导致版本不匹配，抛出冲突错误（HTTP `409 Conflict`）。成功回滚后，下游梯度暂存缓冲与分片归约状态同步重置到目标版本检查点。

## 2. CLI & HTTP Interfaces

### 2.1 CLI Subcommands

- `demo`：在临时 SQLite 数据库上运行完整端到端潜标船期分配流水线，输出包含五态对拍最大误差、当前规则版本、掩码/隔离计数、因果水位与检查点摘要的 JSON。
- `bench --items <N> --batches <B>`：运行流式吞吐、P95 延迟（ms）与 `tracemalloc` 峰值内存（KiB）基准，输出内存随规模线性增长校验结果。
- `fault-replay`（别名 `fuzz`）：执行五态等价验证、掩码填充不变性验证、并发换版乐观锁冲突验证及迟到站位撤回/回滚隔离验证。
- `serve --host <H> --port <P> [--db <PATH>]`：启动标准库 `ThreadingHTTPServer`。

### 2.2 HTTP API Contract

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/healthz` | 返回服务状态 `ok`、当前规则版本号与检查点摘要 |
| `GET` | `/routes` | 返回已注册 API 路径清单 |
| `POST` | `/api/v1/mooring/allocations` | 提交候选批与可选 `retract_ids`，返回对齐统计、归一权重与提交状态 |
| `GET` | `/api/v1/mooring/state` | 返回当前生效规则、精排权重、归约聚合状态与水位 |
| `GET` | `/api/v1/mooring/audit` | 返回近期提交账本、涌浪隔离统计与撤回审计列表 |
| `POST` | `/api/v1/mooring/rollback` | 执行带 `expected_version` 校验的规则版本切换或回滚 |

## 3. Non-Functional Requirements

- 运行环境：Python 3.11+ 纯标准库，零第三方包依赖。
- 测试性能：全量单元测试在本地单进程执行总耗时 `<= 1.0s`，禁止人为休眠等待。
- 内存约束：流式批处理不保留全量历史候选记录列表，滚动围栏状态保持固定有界容量。

## 4. Phase-2 Extension Specifications

- **动态微批打包对齐（已落地）**：`IntakePolicy.pack_alignment_width` 支持将不规则航段批填充至目标宽度并标记为 `PADDING_SLOT`；`BuoyStationIntakeService.ingest` 在 `pack_alignment_width>1` 时自动插入确定性填充记录，`pack_to_alignment` / `pack_normalized_to_alignment` / `pack_microbatches` 提供显式打包。填充位全部 `mask_active=False`，统计/归约/梯度/归一零贡献。
- **双版本影子回滚**：`VoyageRuleVersion.shadow_parent_version` 记录影子对照版本，二期支持在单次提交内异步评估影子规则指标。
- **离群分片降权**：`SlotShardAggregate.drift_attenuation_q` 预留定点数衰减因子，二期可根据 `FenceReport.drift_score` 调整异常海域分片权重。

## 5. Phase-2 Multi-Sector, Split-Resume & Cross-Sector Mix Contracts

### 5.1 Sector calibration continuity & ranking invariance

- `BathymetryScalerService.update_sector_profiles(candidates, declared_sectors=())` 对每个海区维护可合并的 Decimal 移位充分统计量（`count/anchor/sum_shift/sum_sq_shift`），并按 `commit_id` 去重；未出现在本批的海区保留既有 `SectorProfile` 对象。`fit_sector_profiles` 仍为全量替换语义（五态对拍使用）。
- 对同一老海区有效候选集合，以下扰动不得改变其 ELIGIBLE 槽位按 `(-normalized_weight, commit_id)` 确定的有效排位：(a) 并入仅含新海区记录的批次；(b) 追加任意数量 `NO_GO_ZONE`/`MAINTENANCE_IDLE`/`PADDING_SLOT` 掩码记录；(c) 对全部水深值加同一有限常数（z-score 平移不变）。
- `SplitBatchCoordinator.rank_only` 与 `POST /api/v1/mooring/rank` 在固定权重、单次拟合、单次联合围栏归一的条件下提供该不变性的核对入口；`MooringAllocationPipeline.rank_candidates` 为其编排封装。

### 5.2 Split / concurrent / resume equivalence

- 一个逻辑批可按 `num_shards` 做规范序连续分区（`ShardPlan`），分片可用 `concurrency` 线程并发执行；所有分片共享在规范去重并集上一次性拟合的 `SectorProfile`。
- 每个分片产出 `ShardArtifact`（`SlotShardAggregate` + `GradientShardBuffer` + `ScaledStationFeature` 元组）；合并使用 `merge_shard_aggregates` / `merge_gradient_buffers`，最终只应用一次 pooled step（种子权重与 `initial_step_count` 所有拓扑一致），并对全部卡片执行一次 `SwellWindowFenceService.evaluate_score_cards`。
- 等价判据：整批与拆批/并发的 `ranked_station_ids`、`aggregate.digest`、`step.weights` 完全一致，ELIGIBLE 槽位 `normalized_weight` 最大差为 `0.0`。
- 续跑账本：`ShardLedger` 协议 + `InMemoryShardLedger`；SQLite 侧由 `VoyageVersionStore` 的 `batch_shard_progress(batch_key, shard_id, ..., artifact_json)` 与 `batch_run_ledger(batch_key, ..., merged_digest, status)` 支撑（`StoreShardLedger`）。`run_split(interrupt_after=k)` 处理 k 个新分片后抛 `BatchInterruptedError`（已落盘）；`resume_split` 重载已完成分片并只处理缺失分片，`ReconciliationReport.accounts_match` 校验分片账户计数合计等于合并聚合且分片数齐全。
- 流水线入口 `MooringAllocationPipeline.submit_split_batch`（HTTP `POST /api/v1/mooring/split-allocations`，或 `/allocations` 请求体带 `split` 对象）在终态把合并特征折叠进累计 `CruiseSlotAccumulator`、把合并梯度经 `import_buffer` 应用同一步，并写 `station_commits` + `slot_checkpoints`；中断返回 `status=INTERRUPTED`（HTTP 202）与 `resume_request`；同 `batch_key` 终态后重放返回 `IDEMPOTENT_REPLAY`。

### 5.3 Cross-sector same-vessel mix decision

- `CrossSectorMixPolicy`（可 JSON 化）含 `min_saved_deadhead_hours`、`min_window_slack_hours`、`deployment_service_hours`、`default_cross_sector_hours`、`default_home_leg_hours`、`cross_sector_hours` 对称键矩阵、`home_sector_hours`、`block_on_swell`。
- `CrossSectorMixPlanner.evaluate(candidates, now_ts=, max_swell_m=)` 按 `vessel_id` 分组、按 `(event_ts, seq_no, slot_id)` 排序；对相邻跨海区连接计算 `window_gap_hours`、`reposition_hours`、`required_gap_hours = service + reposition + min_slack`、`feasible` 与 `saved_deadhead_hours = home_leg(a)+home_leg(b)-reposition`。
- 逐船结论码：`MIX_RECOMMENDED` / `KEEP_SEPARATE_WINDOW_RISK` / `KEEP_SEPARATE_LOW_SAVING` / `SINGLE_SECTOR` / `MIX_DISABLED`；批级结论：`MIX`（全部跨区船可行且收益达标）、`SEPARATE`（存在风险/低收益船舶，安全子集仍在 `mixable_vessel_ids` 与 `vessel_plans` 中给出）、`NO_CROSS_SECTOR`、`DISABLED`。每个结论附带中文 `reasons` 与稳定 `reason_codes`，响应 `basis` 回显全部策略参数。
- 接口：`POST /api/v1/mooring/mix-decision`（别名 `/mix`、`/mix-plan`、`/cross-sector-mix`）、`pipeline.evaluate_mix_decision`、`cli mix-decide [--input file.json]`；`/allocations` 与拆批响应自动附带 `cross_sector_mix`（别名 `mix_decision`）。
