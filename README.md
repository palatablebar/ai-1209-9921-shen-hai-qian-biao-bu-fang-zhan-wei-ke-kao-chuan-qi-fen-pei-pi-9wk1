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
- `POST /api/v1/mooring/allocations`：提交潜标站位与船期候选批（支持 `batch_key` 幂等重放与 `retract_ids` 迟到站位撤回）。
- `GET /api/v1/mooring/state`：查询当前规则版本、精排权重向量、定点数归约快照、因果水位与校验摘要。
- `GET /api/v1/mooring/audit`：查询最近提交账本、涌浪围栏隔离记录与撤回审计记录。
- `POST /api/v1/mooring/rollback`：带 `expected_version` 乐观锁的航次规则版本切换/回滚，并隔离陈旧梯度累积状态。

## Phase-2 Evolution Hooks

文档 `docs/DESIGN.md` 与 `docs/SPEC.md` 预留了三个面向二期演进的清晰扩展位：

1. **动态微批打包对齐（Mixed Dynamic Micro-Batch Packing）**：在 `buoy_station_intake` 与 `vessel_rank_accum` 间扩展可变长航段切片打包，保证不同长度航段拼批时的填充位零贡献不变性。
2. **双版本灰度影子回滚隔离（Canary Dual-Version Shadow Rollback）**：基于 `voyage_ver_db` 规则版本表支持主备双版本并行影子打分与独立检查点隔离。
3. **离群分片自适应降权与增量对账快照（Adaptive Outlier Shard Downweighting）**：结合 `swell_window_fence` 漂移评分与 `cruise_slot_sum` 增量校验摘要，对异常海况分片执行可逆权重衰减。

## Optional Container Deployment

如需通过容器方式运行 HTTP 服务（宿主机端口 `18470` 映射到容器 `8000`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18470/healthz
```
