# Architecture & Design Document

## 1. Domain Context

深海潜标（Deep-Sea Mooring）布放作业需综合考虑目标站位水深地形、底层海流阻力、科考船航段窗口期、涌浪海况阈值以及禁航区约束。在线排序与离线批处理共用同一套精排模型与归约逻辑时，若直接采用普通浮点顺序累加或无防护的批归一化，会产生以下典型工程故障：

1. 逐条打分、微批更新、全批归约、网络乱序到达与多航段分片合并的结果出现不可接受的浮点偏移。
2. 深海测深高基线值（如 `10_000_000.0 + delta` 级别绝对坐标或基准水深）直接计算均值方差时发生有效位抵消。
3. 禁航区、休航维护期或补齐空槽位被错误计入样本分母或排序归一分母，污染有效站位特征与梯度。
4. 极端海况或高优先级站位产生超大/超小原始排序得分，指数归一时出现 `Inf` 或 `0/0 = NaN`。
5. 未来气象预报窗口事件提前混入当前水位批处理，导致因果泄漏。
6. 航次规则换版或回滚期间，未清空的微批梯度缓存与旧版本分片继续叠加，导致跨版本状态污染。

## 2. Layered DAG Architecture

所有模块遵循严格单向无环依赖（DAG），任何跨子包调用仅允许导入对方公开的 `contracts.py`、`service.py` 或 `__init__.py`：

```text
Layer 0: buoy_station_intake           voyage_ver_db
               \                           /   |   \
Layer 1:        +---> bathymetry_scaler <--+   |    \
                        /       |              |     \
Layer 2:   cruise_slot_sum <----+--------------+      \
                  |             |                      |
Layer 3:   vessel_rank_accum <--+----------------------+
                  |             |                      |
           swell_window_fence <-+----------------------+
                  |
Layer 4:   mooring_replay_bench (端到端对拍与内存/时延基准)
                  |
Top-Level: pipeline.py -> cli.py / http_api.py
```

## 3. Numerical Alignment Strategy

### 3.1 Exact Scaled-Integer Accumulation (`10**9`)

`cruise_slot_sum` 与 `vessel_rank_accum` 对所有参与归约的连续特征与单样本梯度分量执行统一的 `SCALE = 10**9` 缩放量化，转换为 Python 任意精度整数 `int` 后执行求和与平方和累积：

- **结合律与交换律严格成立**：任意精度整数加法与平方和计算满足 `(a + b) + c == c + (b + a)`，从根本上消除逐条/微批/合批/乱序/分片五态之间的浮点舍入差异。
- **高基线方差零抵消**：在任意精度整数域内计算 `n * sum(q^2) - (sum(q))^2`，即便特征基准偏移达 `10**7` 以上仍无有效位损失。
- **迟到站位精确可逆撤回**：已提交站位的整数贡献元组可按提交键原样扣减，不残留浮点撤回误差。

### 3.2 Shifted-Anchor Bathymetry Scaling & Mask Isolation

`bathymetry_scaler` 先过滤 `mask_active == False` 的禁航区、维护空档与补齐槽位，确保它们不参与计数、均值或方差统计。对每个海域桶（sector），以规范序中首个有效样本作为参考锚点 `anchor`，在平移量 `x - anchor` 上完成均值与中心二阶矩计算；当有效样本数为 0（`EMPTY_SECTOR`）或方差低于容差（`ZERO_VARIANCE`）时，输出确定性的零标准化值并记录状态标签。

### 3.3 Overflow-Safe Ranking Normalization & Rolling Fence

`swell_window_fence` 对有效槽位排序得分先减去有效集合内的最大得分 `max_s`，再计算 `exp(s_i - max_s)` 并按有效分母归一化；所有掩码位及涌浪超限被隔离槽位强制权重为 `0.0`。海况漂移监控使用固定上界的环形窗口队列，确保长期流式运行保持 `O(1)` 额外状态空间。

### 3.4 SQLite WAL State & Rule Version Propagation

`voyage_ver_db` 使用 SQLite WAL 模式及 `BEGIN IMMEDIATE` 事务管理三张核心表：
- `voyage_rules`：航次规则版本表（水深裁剪上限、梯度限幅阈值、涌浪警戒线、学习率、衰减系数及激活标记）。
- `station_commits`：按 `batch_key` 唯一约束的幂等提交与迟到撤回账本。
- `slot_checkpoints`：与规则版本号绑定的归约快照、精排权重和校验摘要。

当规则发生升级或回滚时，`pipeline.py` 通过乐观锁校验 `expected_version`，并将新激活的 `VoyageRuleVersion` 同步传播至 `bathymetry_scaler`、`cruise_slot_sum`、`vessel_rank_accum` 与 `swell_window_fence`，同时清空未落盘的陈旧微批累积缓存。

## 4. Phase-2 Evolution Hooks

1. **动态微批打包对齐（Mixed Dynamic Micro-Batch Packing）**：在 `buoy_station_intake.contracts.IntakePolicy` 预留 `pack_alignment_width` 扩展参数，后续可按异构航段长度自动插补 `PADDING_SLOT` 掩码记录，复用现有零贡献掩码隔离链路。
2. **双版本灰度影子回滚隔离（Canary Dual-Version Shadow Rollback）**：在 `voyage_ver_db` 规则表预留 `shadow_parent_version` 字段，二期可扩展双路影子流水线并对比主备检查点差异。
3. **离群分片自适应降权与增量对账快照（Adaptive Outlier Shard Downweighting）**：在 `swell_window_fence.contracts.FenceReport` 与 `cruise_slot_sum.contracts.SlotShardAggregate` 中保留分片级漂移率与摘要字段，便于二期按海况漂移度执行可逆分片降权。
