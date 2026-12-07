# AiTools

AI Infra 估算工具集合。每个工具是一个静态页面 + 无依赖的纯 JS 核心，浏览器与 Node 测试共用同一份代码。

| 工具 | 目录 | 说明 |
|---|---|---|
| 推理部署配置规划器 | `tools/inference-planner/` | 选模型、SLA（QPS / TTFT / TPOT）、推理引擎、GPU，输出副本数、总卡数、TP/PP/DP/EP 与 P/D 分离 xPyD 配比 |

## 使用

```bash
# 本地打开页面
cd tools/inference-planner && python3 -m http.server 8765
# 浏览器访问 http://127.0.0.1:8765/

# 运行测试（Node ≥ 20）
npm test
```

核心 API（`tools/inference-planner/planner.js`，UMD，浏览器下挂在 `window.InferencePlanner`）：

```js
const P = require('./tools/inference-planner/planner.js');
const r = P.plan({
  model: P.MODELS.kimi_k31_pro,
  gpu: P.GPUS.h200,              // 或 P.GPUS.m890p，或自定义规格
  engine: P.ENGINES.sglang,      // vllm / sglang / trtllm
  quant: { weightBits: 4, kvBits: 8, stateBits: 32 },
  workload: { isl: 4096, osl: 1024, qps: 16, ttftMs: 2000, tpotMs: 50 },
  mode: 'auto',                  // auto / agg / disagg
});
// r.best: { mode, replicas, prefill, decode, totalGpus, predicted }
```

## 目录

- `tools/<name>/`：页面与核心实现
- `tests/<name>/`：`node:test` 用例
- `docs/<name>/design.md`：架构图、类图与算法说明

设计与算法见 [docs/inference-planner/design.md](docs/inference-planner/design.md)。
