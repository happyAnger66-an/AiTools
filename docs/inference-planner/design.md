# 推理部署配置规划器（inference-planner）设计

给定 **模型 + 负载 SLA + 推理引擎 + GPU 型号**，输出满足 SLA 的部署配置：
副本数、总卡数、每个 worker 的 TP / PP / EP / attention-DP、P/D 分离时的 xPyD 比例。

纯前端工具（博客静态页），核心算法是无依赖的纯函数，浏览器与 Node 测试共用。

## 1. 参考的业界工具与算法

| 工具 | 方法 | 借鉴点 |
|---|---|---|
| NVIDIA AIConfigurator (Dynamo) | 实测算子数据库 + 枚举 xPyD 与并行度，按 TTFT/TPOT 过滤，输出 Pareto | 搜索空间定义：`tp*dp == moe_tp*moe_ep`；replica = 最小 xPyD 单元 |
| llm-inference-calculator | 双阶段 Roofline：prefill 算力瓶颈→TTFT，decode 带宽瓶颈→TPOT；MoE 专家覆盖率随 batch 变化 | 专家覆盖率公式、通信 `T = msg/BW + α` |
| GenZ / ECHELON | `T_op = max(FLOP/(F·Eff_C), Bytes/(BW·Eff_mem))` + 互联维度建模 | 用效率系数校准 roofline |
| Vidur | 离散事件仿真 + 少量 profiling | 不采用（需要 profiling 数据），只借鉴 QPS 驱动的容量规划思路 |
| DistServe / Splitwise | P/D 分离，按 prefill/decode 各自吞吐配比 | xPyD 按吞吐比例配比 |

## 2. 架构图

```mermaid
flowchart LR
  subgraph UI["tools/inference-planner/index.html（博客页面）"]
    Form["表单：模型 / SLA / 引擎 / GPU / 精度"]
    Table["结果：推荐配置 + 候选 Pareto 表 + 瓶颈说明"]
  end

  subgraph Core["tools/inference-planner/planner.js（纯函数，UMD）"]
    Presets["预置库<br/>MODELS / GPUS / ENGINES"]
    Derive["modelDerived<br/>权重字节 / 激活参数 / KV 每 token / 线性注意力状态"]
    Mem["workerMemory<br/>每卡权重 + KV 预算"]
    Perf["prefillLatency / decodeStep<br/>roofline × 引擎效率 + 通信"]
    Batch["maxDecodeBatch<br/>TPOT 与显存双约束"]
    Search["plan<br/>枚举 worker 并行度 × agg / disagg<br/>按 QPS 求 worker 数 → 最少卡数"]
  end

  Form --> Search
  Presets --> Derive --> Mem --> Batch
  Derive --> Perf --> Batch --> Search
  Search --> Table
```

## 3. 类图（公开数据结构与函数）

```mermaid
classDiagram
  class ModelSpec {
    name
    totalParams
    activeParams
    numLayers
    hiddenSize
    numExperts
    expertsPerToken
    expertParams
    attention: AttentionSpec
    defaultWeightBits
  }
  class AttentionSpec {
    kind: "gqa" | "mla" | "hybrid"
    kvLayers
    kvElemsPerTokenPerLayer
    linearLayers
    stateElemsPerSeqPerLayer
    sparseTopK
  }
  class GpuSpec {
    name
    memGB
    hbmTBps
    tflops: bf16 / fp8 / fp4
    scaleUpGBps
    scaleUpDomain
    scaleOutGBps
  }
  class EngineSpec {
    name
    prefillMfu
    decodeMbu
    stepOverheadMs
    memUtil
    supportsDisagg
    supportsAttnDp
  }
  class Workload {
    isl
    osl
    qps
    ttftMs
    tpotMs
  }
  class WorkerConfig {
    tp
    pp
    dp
    ep
    gpus
  }
  class PlanResult {
    feasible
    reason
    best: Candidate
    candidates: Candidate[]
    warnings
  }
  class Candidate {
    mode: "agg" | "disagg"
    replicas
    prefill: PoolConfig
    decode: PoolConfig
    totalGpus
    predicted: ttftMs / tpotMs / qpsCapacity
    bottleneck
  }
  class PoolConfig {
    worker: WorkerConfig
    workersPerReplica
    batch
  }
  ModelSpec *-- AttentionSpec
  Candidate *-- PoolConfig
  PoolConfig *-- WorkerConfig
  PlanResult *-- Candidate
  class planner {
    +modelDerived(model, quant)
    +workerMemory(model, gpu, engine, worker, quant)
    +prefillLatency(model, gpu, engine, worker, isl, quant)
    +decodeStep(model, gpu, engine, worker, batch, ctx, quant)
    +maxDecodeBatch(model, gpu, engine, worker, workload, quant)
    +plan(request) PlanResult
  }
```

## 4. 算法

记号：`G` = worker 卡数，`F` = 单卡峰值算力（按权重/激活精度取 fp4/fp8/bf16），`BW` = 单卡 HBM 带宽，
`mfu / mbu` 为引擎效率系数，`A` = 每 token 激活参数。

1. **模型派生量**：权重字节 = `totalParams × weightBits/8`；KV 每 token = `kvLayers × kvElemsPerTokenPerLayer × kvBits/8`；
   线性注意力（如 Kimi KDA）每条序列一份定长状态，与长度无关。
2. **显存**：每卡权重 = 权重字节 / G；KV 预算 = `memGB × memUtil − 每卡权重 − 激活预留`。放不下即剪枝。
3. **Prefill（算力瓶颈）**：`t = max(2·A·ISL + 注意力 FLOPs, 权重字节) / (G·F·mfu | G·BW·mbu) + 通信`。
4. **Decode 单步（带宽瓶颈）**：读字节 = 稠密权重 + `被触达专家比例 × 专家权重` + `B × ctx × KV 每 token` + 线性注意力状态；
   被触达专家比例 = `1 − (1 − k/E)^B`；`t = max(读字节/(G·BW·mbu), 2·A·B/(G·F·mfu)) + 通信 + stepOverhead`。
5. **通信**：TP all-reduce / EP all-to-all 按 `msg/BW + α` 累加到每层；G 超出 `scaleUpDomain` 的部分走 `scaleOutGBps`。
6. **Decode 最大 batch**：二分找满足 `decodeStep(B) ≤ TPOT` 且 KV 放得下的最大 B。
7. **容量**：
   - disagg：prefill 每 worker 吞吐 `μp = 1 / t_prefill`，取利用率 ρ 使 `t_prefill + M/D/1 排队 ≤ TTFT`；
     decode 每 worker 吞吐 `B / (t_step × OSL)` 请求/秒；按 QPS 求 x、y，replica = 最小 xPyD 单元。
   - agg：同一 worker 兼做 prefill（chunked）；prefill 占用时间片 `f = QPS_w × t_prefill`，有效 TPOT = `t_step / (1 − f)`。
8. **搜索**：枚举 `G ∈ {1,2,4,…,maxGpusPerWorker}`、`tp × dp × pp = G`、MoE 时 `ep = tp × dp`；
   对每个组合算两种模式所需总卡数，取最少卡数为 best，次序按 (总卡数, 单卡吞吐) 排序给出候选表。
9. **经验规则**（写进 warnings / 剪枝 / 页面建议）：TP 不跨 scale-up 域且 ≤ 16；MoE decode 偏好大 EP + attention DP；
   worker 跨 scale-up 域时告警；单 worker 卡数默认上限 = max(scaleUpDomain, 32)。

## 5. 已知限制

- Roofline + 效率系数是估算，误差取决于引擎系数是否校准；结果用作起点，需实测验证。
- 真武 M890P 的 TFLOPS 按官方「性能提升 3 倍」口径估算：BF16 ≈ 375，FP8 750，FP4 1500；HBM 带宽未公开，暂按 4.0 TB/s。
  预置里用 `estimated` 字段标记，规划结果会带「估算值」告警；页面可直接改规格。自定义 GPU 缺 `hbmTBps` / `tflops` 时拒绝计算。
- 不建模投机解码、prefix cache 命中、请求长度分布（只用均值 ISL/OSL）。
