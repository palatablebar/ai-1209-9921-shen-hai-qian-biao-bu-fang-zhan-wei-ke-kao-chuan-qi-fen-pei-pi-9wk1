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

- **动态微批打包对齐**：`IntakePolicy.pack_alignment_width` 支持将不规则航段批填充至目标宽度并标记为 `PADDING_SLOT`。
- **双版本影子回滚**：`VoyageRuleVersion.shadow_parent_version` 记录影子对照版本，二期支持在单次提交内异步评估影子规则指标。
- **离群分片降权**：`SlotShardAggregate.drift_attenuation_q` 预留定点数衰减因子，二期可根据 `FenceReport.drift_score` 调整异常海域分片权重。
