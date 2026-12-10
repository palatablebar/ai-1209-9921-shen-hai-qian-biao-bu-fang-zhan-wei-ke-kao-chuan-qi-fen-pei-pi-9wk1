> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 深海潜标布放站位科考船期分配批处理梯度累积与数值对齐 (`mooring_slot_accum`)

面向深海潜标布放站位与科考船期匹配排序任务的纯 Python 3.11 标准库后端服务。系统解决多航段微批处理、乱序分片归约、高基线水深特征缩放、禁航空档掩码隔离、极端排序得分归一化以及航次规则换版回滚过程中的数值一致性与状态一致性问题。

## Quick Start (Pure Python 3.11)

项目零第三方依赖，直接在 Python 3.11+ 环境运行测试与命令行工具：

```bash
# 1. 运行全量单元测试（纯标准库 unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 2. 若本机装有 pytest，亦可直接运行
pytest -q

# 3. 运行端到端深海潜标船期分配演示（输出 JSON 诊断摘要）
PYTHONPATH=src python3 -m mooring_slot_accum.cli demo

# 4. 运行流式吞吐与内存基准测试
PYTHONPATH=src python3 -m mooring_slot_accum.cli bench --items 400 --batches 8

# 5. 运行五态等价与并发换版/迟到撤回故障回放验证
PYTHONPATH=src python3 -m mooring_slot_accum.cli fault-replay

# 6. 启动标准库 HTTP API 服务
PYTHONPATH=src python3 -m mooring_slot_accum.cli serve --host 127.0.0.1 --port 8000

# 7. Phase-2 多海区战役验收（老海区排位不变性、打包对齐、并发拆批/中断续跑对拍、
#    跨区混排决策依据、时延/内存基准守卫），输出 JSON 诊断摘要
PYTHONPATH=src python3 -m mooring_slot_accum.cli run

# 8. 同一船期跨区混排决策（内置双海区示例，或用 --input 传入 {"candidates": [...]}）
PYTHONPATH=src python3 -m mooring_slot_accum.cli mix-decide
```

## Architecture & Domain Modules

系统由 7 个物理隔离、单向无环依赖（DAG）的业务子包及顶层编排服务构成，跨模块调用严格限定在各模块的公开门面（`contracts.py`、`service.py`、`__init__.py`）：

| 子包 | 职责 | 关键不变量 |
| --- | --- | --- |
| `buoy_station_intake` | 潜标站位与科考船期候选批接入、因果水位过滤、禁航区/空档期掩码与规范排序 | `event_ts > watermark_ts` 未来泄漏拦截；规范键排序；掩码显式标记 |
| `bathymetry_scaler` | 高基线水深与海流阻力特征中心化缩放、零方差与空海域桶保护 | 锚点平移抗大基线抵消；零方差与空桶零 `NaN`/`Inf` 兜底；掩码项零贡献 |
| `cruise_slot_sum` | 多科考航段候选分配特征分片归约与迟到站位撤回 | `10**9` 缩放定点数精确归约；逐条/微批/合批/乱序/分片五态等价；精确可逆撤回 |
| `vessel_rank_accum` | 船期适配精排权重微批梯度累积、范数限幅、衰减调度与换版隔离 | 缩放定点梯度累加等价；全局 L2 限幅；规则换版清空陈旧暂存梯度 |
| `swell_window_fence` | 涌浪超限与海况漂移监测、极端排序得分防上下溢归一权重与离群窗口隔离 | 最大值平移指数归一防 `Inf`/`NaN`；涌浪超限隔离；固定容量滚动统计 |
| `voyage_ver_db` | SQLite WAL 航次分配规则库（`voyage_rules`、`station_commits`、`slot_checkpoints`） | `BEGIN IMMEDIATE` 乐观锁；`batch_key` 幂等去重；安全版本回滚 |
| `mooring_replay_bench` | 五态等价船期分配对拍验证器与 `tracemalloc` 线型内存/时延基准 | 自动化五态与填充掩码对拍、换版冲突回放、O(N) 内存基线验证 |

顶层编排层位于 `src/mooring_slot_accum/`：`pipeline.py` 负责串联 6 个业务子包并将当前生效的航次规则版本传播至缩放器、归约器、梯度累加器与涌浪围栏；`cli.py` 与 `http_api.py` 分别提供 CLI 与标准库 HTTP 接口。

## HTTP Service Endpoints

服务默认监听 `8000` 端口，业务接口统一采用 `/api/v1/mooring/` 前缀：

- `GET /healthz`：健康检查与当前激活航次规则版本摘要。
- `GET /routes`：列出所有已注册路由及请求方法。
- `POST /api/v1/mooring/allocations`：提交潜标站位与船期候选批（支持 `batch_key` 幂等重放与 `retract_ids` 迟到站位撤回）；响应内嵌 `cross_sector_mix`（别名 `mix_decision`）跨区混排决策与量化依据，请求体可带 `mix_policy`，或带 `split` 选项走拆批协调器。
- `POST /api/v1/mooring/split-allocations`：以逻辑批方式提交并发/可续跑拆批（`num_shards`、`concurrency`、`pack_alignment_width`、`resume`、`interrupt_after`），返回与整批一致的排位及分片对账报告；中断返回 `202 INTERRUPTED`，同 `batch_key` 带 `resume=true` 续跑。
- `POST /api/v1/mooring/mix-decision`：仅做同一船期跨区混排决策（不写状态），返回 `MIX`/`SEPARATE`/`NO_CROSS_SECTOR`/`DISABLED`、逐船窗口余量、节省空驶小时与中文依据；兼容路径 `/mix`、`/mix-plan`、`/cross-sector-mix`。
- `POST /api/v1/mooring/rank`：用当前精排权重做只读确定性排位，返回总体/分海区有效排位与混排依据，用于多海区排位不变性核对。
- `GET /api/v1/mooring/state`：查询当前规则版本、精排权重向量、定点数归约快照、因果水位、校验摘要与分海区水深校准状态。
- `GET /api/v1/mooring/audit`：查询最近提交账本、涌浪围栏隔离记录与撤回审计记录。
- `POST /api/v1/mooring/rollback`：带 `expected_version` 乐观锁的航次规则版本切换/回滚，并隔离陈旧梯度累积状态。

## Phase-2 多海区接入与拆批一致性

本次接入新海区后，围绕“老海区有效排位不被扰动、拆批与整批同排位、中断可对账、性能不回退、跨区混排有依据”落地了以下能力（新增顶层模块 `cross_sector_mix.py`、`batch_coordinator.py`、`campaign.py`，并扩展 `buoy_station_intake`、`bathymetry_scaler`、`voyage_ver_db` 与 `pipeline`；验收测试见 `tests/test_phase2_multi_sector.py`，CLI 自检见 `mooring_slot_accum.cli run`）：

1. **分海区校准连续沿用**：`BathymetryScalerService.update_sector_profiles` 以任意精度 Decimal 移位充分统计量（计数/锚点/一阶/二阶矩）按海区增量合并并按 `commit_id` 去重；新海区只新增桶，老海区未在本批出现时其 `SectorProfile` 原样保留。`pipeline.submit_batch` 不再用当前批整体替换 profile。由此：新增海区、追加 `NO_GO_ZONE`/禁航空位、对全部水深整体加常数，都不改变老海区 ELIGIBLE 槽位的有效排位（战役自检中水深整体抬高 2.5e6 m 时归一权重最大差为 `0.0`）。
2. **动态微批打包对齐**：`IntakePolicy.pack_alignment_width>1` 时 `ingest` 自动把不规则长短航段批补齐到目标宽度，插入确定性 `PADDING_SLOT` 记录（`pack_to_alignment` / `pack_normalized_to_alignment` / `pack_microbatches`）；填充位经既有掩码链路零计数、零归约、零梯度、零归一贡献。
3. **并发拆批 = 整批**：`SplitBatchCoordinator` 先在规范去重并集上一次性拟合分海区 profile 并共享给各分片；分片并行产出精确整数 `SlotShardAggregate` 与 `GradientShardBuffer`，经结合律合并后只做一次 pooled 梯度步，再对全部卡片做一次联合涌浪归一。整批/顺序拆批/线程并发/打包对齐的排位、摘要 digest、权重逐位一致（`verify_equivalence` 输出 `passed`）。
4. **中断续跑对账**：分片产物（含特征、聚合、梯度）持久化到 `batch_shard_progress` 与 `batch_run_ledger` 表（`StoreShardLedger`，另有进程内 `InMemoryShardLedger`）。`interrupt_after` 触发 `BatchInterruptedError` 并落盘已完成分片；`resume_split` / `submit_split_batch(resume=True)` 重载已完成分片、只跑缺失分片，`ReconciliationReport` 核对分片账户合计与合并 digest；文件型 SQLite 跨进程重启续跑与整批一致。
5. **性能基准不回退**：流式 `bench` 路径未改变，战役自带 400 项/8 批守卫（P95 ≤ 250ms、峰值 ≤ 8192 KiB）；本机基线约 P95 5–9ms、峰值约 246 KiB。全量 77 个单测约 0.17s（要求 ≤ 1.0s）。
6. **跨区混排决策与依据**：`CrossSectorMixPlanner` 按船分组跨海区槽位，按事件时间排序串联相邻跨区窗口，用可配置的海区对转场矩阵、作业时长、最小窗口余量比较 `window_gap_hours` 与 `required_gap_hours`，并用“两端 Home 定位之和 − 直达转场”估计节省空驶小时；窗口可行且节省达标才 `MIX_RECOMMENDED`，否则给出 `KEEP_SEPARATE_WINDOW_RISK` / `KEEP_SEPARATE_LOW_SAVING` 与中文依据码。整批响应在存在风险船舶时保守返回 `SEPARATE`，但 `vessel_plans` 给出每船可安全混排的子集依据。

## Phase-2 Evolution Hooks

文档 `docs/DESIGN.md` 与 `docs/SPEC.md` 预留的三个二期扩展位中，第 1 项（动态微批打包对齐）已由上述打包链路落地；第 2 项（双版本灰度影子回滚，`VoyageRuleVersion.shadow_parent_version` 字段与回滚隔离已在）与第 3 项（离群分片降权因子 `SlotShardAggregate.drift_attenuation_q`、`FenceReport.recommended_attenuation` 已预留）保持接口稳定，可供后续扩展。

## Optional Container Deployment

如需通过容器方式运行 HTTP 服务（宿主机端口 `18470` 映射到容器 `8000`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18470/healthz
```
