/**
 * 被测模块：ai-infra-tools/inference-planner/planner.js
 *
 * 覆盖功能：
 * - modelDerived：权重字节、激活参数、KV 每 token、线性注意力定长状态
 * - workerMemory：每卡权重与 KV 预算、放不下时 fits=false
 * - prefillLatency / decodeStep：roofline 方向性（算力/带宽敏感度、batch 单调、跨 scale-up 域惩罚）
 * - maxDecodeBatch：同时满足 TPOT 与显存约束
 * - plan：SLA 搜索、xPyD 卡数自洽、MoE 并行度约束、QPS 单调、引擎效率影响、缺规格报错
 *
 * 运行：npm test（即 node --test tests/）
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const P = require('../../tools/inference-planner/planner.js');

const KIMI = P.MODELS.kimi_k31_pro;
const LLAMA70B = P.MODELS.llama31_70b;
const H200 = P.GPUS.h200;
const M890P = P.GPUS.m890p;

// 理想引擎：效率 1、无固定开销，便于验证 roofline 的比例关系
const IDEAL = { ...P.ENGINES.sglang, prefillMfu: 1, decodeMbu: 1, stepOverheadMs: 0 };

const FP4 = { weightBits: 4, kvBits: 8, stateBits: 32 };
const BF16 = { weightBits: 16, kvBits: 16, stateBits: 32 };

const near = (actual, expected, relTol, msg) =>
  assert.ok(Math.abs(actual - expected) <= relTol * Math.abs(expected),
    `${msg}: actual=${actual}, expected≈${expected} (±${relTol * 100}%)`);

// ---------- modelDerived ----------

// Kimi K3.1 Pro 在 4bit 权重下的权重字节与激活参数应对齐官方 2.78T / 104B
test('modelDerived: Kimi K3.1 Pro 权重字节与激活参数', () => {
  const d = P.modelDerived(KIMI, FP4);
  near(d.weightBytes, 2.78e12 * 0.5, 0.05, 'weightBytes');
  near(d.activeParams, 104e9, 0.05, 'activeParams');
});

// Kimi 只有 24 层 Gated DSA 有 KV：(kv_lora 512 + rope 64 + indexer key 128) × 1 byte(fp8) × 24
test('modelDerived: Kimi KV 每 token 只算 DSA 层', () => {
  const d = P.modelDerived(KIMI, FP4);
  assert.equal(d.kvBytesPerToken, 24 * (512 + 64 + 128) * 1);
});

// Kimi 69 层 KDA 的递归状态每序列定长：69 × 96 heads × 128 × 128 × 4 byte(fp32)
test('modelDerived: Kimi KDA 定长状态与序列长度无关', () => {
  const d = P.modelDerived(KIMI, FP4);
  assert.equal(d.stateBytesPerSeq, 69 * 96 * 128 * 128 * 4);
});

// 稠密 GQA 对照：Llama-3.1-70B bf16 KV = 80 层 × 2(K,V) × 8 kv heads × 128 × 2 byte
test('modelDerived: Llama-3.1-70B GQA KV 每 token', () => {
  const d = P.modelDerived(LLAMA70B, BF16);
  assert.equal(d.kvBytesPerToken, 80 * 2 * 8 * 128 * 2);
  assert.equal(d.stateBytesPerSeq, 0);
  near(d.activeParams, 70.6e9, 0.03, 'dense activeParams == totalParams');
});

// ---------- workerMemory ----------

// 8×H200(1128GB) 放不下 ~1.39TB 的 FP4 Kimi；16×H200 放得下且 KV 预算为正
test('workerMemory: Kimi FP4 在 8 卡 H200 放不下、16 卡放得下', () => {
  const w8 = { tp: 1, pp: 1, dp: 8, ep: 8, gpus: 8 };
  const w16 = { tp: 1, pp: 1, dp: 16, ep: 16, gpus: 16 };
  assert.equal(P.workerMemory(KIMI, H200, IDEAL, w8, FP4).fits, false);
  const m16 = P.workerMemory(KIMI, H200, IDEAL, w16, FP4);
  assert.equal(m16.fits, true);
  assert.ok(m16.kvBudgetPerGpu > 0);
});

// ---------- prefillLatency / decodeStep ----------

// 长 prefill 是算力瓶颈：算力翻倍，延迟约减半（理想引擎、单卡无通信）
test('prefillLatency: 长输入对 TFLOPS 近似反比', () => {
  const w = { tp: 1, pp: 1, dp: 1, ep: 1, gpus: 1 };
  const fast = { ...H200, tflops: { ...H200.tflops, bf16: H200.tflops.bf16 * 2, fp8: H200.tflops.fp8 * 2 } };
  const t1 = P.prefillLatency(LLAMA70B, H200, IDEAL, w, 32768, BF16);
  const t2 = P.prefillLatency(LLAMA70B, fast, IDEAL, w, 32768, BF16);
  near(t1 / t2, 2, 0.15, 'prefill speedup');
});

// batch=1 decode 是带宽瓶颈：HBM 带宽翻倍，单步时间约减半（单卡无通信）
test('decodeStep: 小 batch 对 HBM 带宽近似反比', () => {
  const w = { tp: 1, pp: 1, dp: 1, ep: 1, gpus: 1 };
  const fast = { ...H200, hbmTBps: H200.hbmTBps * 2 };
  const t1 = P.decodeStep(LLAMA70B, H200, IDEAL, w, 1, 4096, BF16);
  const t2 = P.decodeStep(LLAMA70B, fast, IDEAL, w, 1, 4096, BF16);
  near(t1 / t2, 2, 0.15, 'decode speedup');
});

// decode 单步时间随 batch 单调不减（MoE 专家覆盖率与 KV 读取都随 batch 增长）
test('decodeStep: 随 batch 单调不减', () => {
  const w = { tp: 1, pp: 1, dp: 16, ep: 16, gpus: 16 };
  let prev = 0;
  for (const b of [1, 8, 32, 128, 512]) {
    const t = P.decodeStep(KIMI, H200, IDEAL, w, b, 8192, FP4);
    assert.ok(t >= prev, `batch ${b}: ${t} < ${prev}`);
    prev = t;
  }
});

// 同一 16 卡 EP worker：H200（NVLink 域 8）跨节点，通信应比 64 卡域的同规格 GPU 慢
test('decodeStep: worker 超出 scale-up 域有通信惩罚', () => {
  const w = { tp: 1, pp: 1, dp: 16, ep: 16, gpus: 16 };
  const bigDomain = { ...H200, scaleUpDomain: 64 };
  const tCross = P.decodeStep(KIMI, H200, IDEAL, w, 64, 8192, FP4);
  const tLocal = P.decodeStep(KIMI, bigDomain, IDEAL, w, 64, 8192, FP4);
  assert.ok(tCross > tLocal);
});

// ---------- maxDecodeBatch ----------

// 返回的 batch 满足 TPOT；若不是显存受限，则 batch+1 必然超 TPOT
test('maxDecodeBatch: TPOT 与显存双约束', () => {
  const w = { tp: 8, pp: 1, dp: 1, ep: 1, gpus: 8 };
  const wl = { isl: 2048, osl: 512, qps: 1, ttftMs: 2000, tpotMs: 30 };
  const r = P.maxDecodeBatch(LLAMA70B, H200, IDEAL, w, wl, BF16);
  assert.ok(r.batch >= 1);
  const ctx = wl.isl + wl.osl;
  assert.ok(P.decodeStep(LLAMA70B, H200, IDEAL, w, r.batch, ctx, BF16) * 1000 <= wl.tpotMs);
  if (r.limitedBy === 'tpot') {
    assert.ok(P.decodeStep(LLAMA70B, H200, IDEAL, w, r.batch + 1, ctx, BF16) * 1000 > wl.tpotMs);
  } else {
    assert.equal(r.limitedBy, 'memory');
  }
});

// ---------- plan ----------

const kimiReq = (overrides = {}) => ({
  model: KIMI,
  gpu: H200,
  engine: P.ENGINES.sglang,
  quant: FP4,
  workload: { isl: 4096, osl: 1024, qps: 4, ttftMs: 3000, tpotMs: 50 },
  mode: 'auto',
  ...overrides,
});

// best 的总卡数与 xPyD 结构自洽，且预测值满足 SLA
test('plan: 输出卡数自洽且满足 SLA', () => {
  const r = P.plan(kimiReq());
  assert.equal(r.feasible, true, r.reason);
  const b = r.best;
  const perReplica = b.prefill.workersPerReplica * b.prefill.worker.gpus
    + (b.mode === 'disagg' ? b.decode.workersPerReplica * b.decode.worker.gpus : 0);
  assert.equal(b.totalGpus, b.replicas * perReplica);
  assert.ok(b.predicted.ttftMs <= 3000);
  assert.ok(b.predicted.tpotMs <= 50);
  assert.ok(b.predicted.qpsCapacity >= 4);
});

// MoE worker 满足 AIConfigurator 约束：attention 卡数 tp×dp 等于 MoE 卡数 ep，且 tp×dp×pp = gpus
test('plan: MoE 并行度约束', () => {
  const r = P.plan(kimiReq({ mode: 'disagg' }));
  assert.equal(r.feasible, true, r.reason);
  for (const pool of [r.best.prefill, r.best.decode]) {
    const w = pool.worker;
    assert.equal(w.tp * w.dp, w.ep);
    assert.equal(w.tp * w.dp * w.pp, w.gpus);
    assert.ok(w.tp <= H200.scaleUpDomain, 'TP 不跨 scale-up 域');
  }
});

// QPS 增大，所需总卡数不减
test('plan: 总卡数随 QPS 单调不减', () => {
  let prev = 0;
  for (const qps of [1, 4, 16, 64]) {
    const r = P.plan(kimiReq({ workload: { isl: 4096, osl: 1024, qps, ttftMs: 3000, tpotMs: 50 } }));
    assert.equal(r.feasible, true, r.reason);
    assert.ok(r.best.totalGpus >= prev, `qps ${qps}`);
    prev = r.best.totalGpus;
  }
});

// 不可能的 TPOT（1ms）返回 feasible=false 并给出原因
test('plan: 不可达 SLA 返回原因', () => {
  const r = P.plan(kimiReq({ workload: { isl: 4096, osl: 1024, qps: 4, ttftMs: 3000, tpotMs: 1 } }));
  assert.equal(r.feasible, false);
  assert.match(r.reason, /TPOT/);
});

// 引擎效率更高（TRT-LLM 系数 > vLLM），所需卡数不多于低效引擎
test('plan: 引擎效率影响卡数', () => {
  const wl = { isl: 4096, osl: 1024, qps: 32, ttftMs: 3000, tpotMs: 50 };
  const trt = P.plan(kimiReq({ engine: P.ENGINES.trtllm, workload: wl }));
  const vllm = P.plan(kimiReq({ engine: P.ENGINES.vllm, workload: wl }));
  assert.ok(trt.best.totalGpus <= vllm.best.totalGpus);
});

// 用户自定义 GPU 缺带宽时拒绝规划并提示缺哪个字段
test('plan: GPU 规格缺失时报错', () => {
  const r = P.plan(kimiReq({ gpu: { ...M890P, hbmTBps: null } }));
  assert.equal(r.feasible, false);
  assert.match(r.reason, /hbmTBps/);
});

// M890P 预置按官方「3 倍」口径估算（BF16≈375 TFLOPS，FP8/FP4 逐级翻倍），可规划但要提示是估算值；
// 64 卡 ICN 域内的 worker 不应触发跨域告警
test('plan: M890P 估算规格可规划并告警', () => {
  assert.equal(M890P.memGB, 144);
  near(M890P.tflops.bf16, 375, 0.07, 'M890P bf16');
  assert.equal(M890P.tflops.fp8, 2 * M890P.tflops.bf16);
  assert.equal(M890P.tflops.fp4, 2 * M890P.tflops.fp8);
  const r = P.plan(kimiReq({ gpu: M890P }));
  assert.equal(r.feasible, true, r.reason);
  assert.ok(r.best.prefill.worker.gpus <= 64);
  assert.ok(r.warnings.some((w) => /估算/.test(w)));
  assert.ok(!r.warnings.some((w) => /跨 scale-up/.test(w)));
});

// 候选列表按总卡数升序，best 即第一项
test('plan: 候选按总卡数排序', () => {
  const r = P.plan(kimiReq());
  const gpus = r.candidates.map((c) => c.totalGpus);
  assert.deepEqual(gpus, [...gpus].sort((a, b) => a - b));
  assert.equal(r.best, r.candidates[0]);
});
