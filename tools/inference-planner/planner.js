/*
 * Inference deployment planner: roofline × engine efficiency estimator that searches
 * worker parallelism (TP/PP/attention-DP/EP) and aggregated vs. P/D-disaggregated
 * layouts to meet TTFT / TPOT / QPS targets. Pure functions, usable in browser and Node.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.InferencePlanner = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const ACT_BYTES = 2;
  const DISPATCH_BYTES = 1.5; // fp8 dispatch + bf16 combine, averaged
  const ACT_RESERVE_GB = 4;
  const DECODE_UTIL = 0.9;
  const MAX_AGG_PREFILL_FRAC = 0.9;

  // expertParams: params of one routed expert (GLU: 3 × in × intermediate).
  const MODELS = {
    kimi_k31_pro: {
      name: 'Kimi K3.1 Pro (2.8T / A104B)',
      totalParams: 2.7797e12,
      numLayers: 93,
      hiddenSize: 7168,
      moeLayers: 92,
      numExperts: 896,
      expertsPerToken: 16,
      expertParams: 3 * 3584 * 3072,
      defaultWeightBits: 4,
      attention: {
        kind: 'hybrid',
        kvLayers: 24, // Gated DSA (MLA latent)
        kvElemsPerTokenPerLayer: 512 + 64 + 128, // kv_lora + rope + indexer key
        kvShardByTp: false,
        heads: 96, qkDim: 192, vDim: 128,
        sparseTopK: 2048, indexerHeads: 32, indexerDim: 128,
        linearLayers: 69, // KDA
        stateElemsPerSeqPerLayer: 96 * 128 * 128,
      },
    },
    deepseek_v3: {
      name: 'DeepSeek-V3 / R1 (671B / A37B)',
      totalParams: 671e9,
      numLayers: 61,
      hiddenSize: 7168,
      moeLayers: 58,
      numExperts: 256,
      expertsPerToken: 8,
      expertParams: 3 * 7168 * 2048,
      defaultWeightBits: 8,
      attention: {
        kind: 'mla', kvLayers: 61, kvElemsPerTokenPerLayer: 512 + 64, kvShardByTp: false,
        heads: 128, qkDim: 192, vDim: 128,
      },
    },
    qwen3_235b: {
      name: 'Qwen3-235B-A22B',
      totalParams: 235e9,
      numLayers: 94,
      hiddenSize: 4096,
      moeLayers: 94,
      numExperts: 128,
      expertsPerToken: 8,
      expertParams: 3 * 4096 * 1536,
      defaultWeightBits: 8,
      attention: {
        kind: 'gqa', kvLayers: 94, kvElemsPerTokenPerLayer: 2 * 4 * 128, kvShardByTp: true,
        heads: 64, qkDim: 128, vDim: 128,
      },
    },
    llama31_70b: {
      name: 'Llama-3.1-70B (dense)',
      totalParams: 70.6e9,
      numLayers: 80,
      hiddenSize: 8192,
      moeLayers: 0,
      numExperts: 0,
      expertsPerToken: 0,
      expertParams: 0,
      defaultWeightBits: 16,
      attention: {
        kind: 'gqa', kvLayers: 80, kvElemsPerTokenPerLayer: 2 * 8 * 128, kvShardByTp: true,
        heads: 64, qkDim: 128, vDim: 128,
      },
    },
  };

  // Dense TFLOPS (no sparsity). scaleUpGBps / scaleOutGBps are per-GPU unidirectional.
  const GPUS = {
    h200: {
      name: 'NVIDIA H200 SXM 141GB',
      memGB: 141,
      hbmTBps: 4.8,
      tflops: { bf16: 989, fp8: 1979, fp4: null },
      scaleUpGBps: 450,
      scaleUpDomain: 8,
      scaleOutGBps: 50,
      estimated: [],
    },
    m890p: {
      name: '平头哥 真武 M890P 144GB',
      memGB: 144,
      hbmTBps: 4.0,
      tflops: { bf16: 375, fp8: 750, fp4: 1500 },
      scaleUpGBps: 400,
      scaleUpDomain: 64,
      scaleOutGBps: 25,
      estimated: ['hbmTBps', 'tflops'],
    },
  };

  const ENGINES = {
    vllm: { name: 'vLLM', prefillMfu: 0.40, decodeMbu: 0.55, stepOverheadMs: 6, memUtil: 0.90, commOverlap: 0.3 },
    sglang: { name: 'SGLang', prefillMfu: 0.45, decodeMbu: 0.62, stepOverheadMs: 4, memUtil: 0.90, commOverlap: 0.5 },
    trtllm: { name: 'TensorRT-LLM', prefillMfu: 0.50, decodeMbu: 0.68, stepOverheadMs: 3, memUtil: 0.92, commOverlap: 0.5 },
  };

  function modelDerived(model, quant) {
    const a = model.attention;
    const routedParams = model.numExperts * model.moeLayers * model.expertParams;
    const denseParams = model.totalParams - routedParams;
    const activeExpertParams = model.expertsPerToken * model.moeLayers * model.expertParams;
    return {
      denseParams,
      routedParams,
      activeExpertParams,
      activeParams: denseParams + activeExpertParams,
      weightBytes: model.totalParams * quant.weightBits / 8,
      kvBytesPerToken: a.kvLayers * a.kvElemsPerTokenPerLayer * quant.kvBits / 8,
      stateBytesPerSeq: (a.linearLayers || 0) * (a.stateElemsPerSeqPerLayer || 0) * quant.stateBits / 8,
    };
  }

  function peakTflops(gpu, quant) {
    const t = gpu.tflops;
    if (quant.weightBits <= 4 && t.fp4) return t.fp4;
    if (quant.weightBits <= 8 && t.fp8) return t.fp8;
    return t.bf16;
  }

  function kvShard(model, worker) {
    return model.attention.kvShardByTp ? worker.tp : 1;
  }

  function workerMemory(model, gpu, engine, worker, quant) {
    const d = modelDerived(model, quant);
    const bytesPerParam = quant.weightBits / 8;
    const ep = model.numExperts ? worker.ep : 1;
    const weightsPerGpu = (d.denseParams / (worker.tp * worker.pp) + d.routedParams / (ep * worker.pp)) * bytesPerParam;
    const kvBudgetPerGpu = gpu.memGB * 1e9 * engine.memUtil - weightsPerGpu - ACT_RESERVE_GB * 1e9;
    return { weightsPerGpu, kvBudgetPerGpu, fits: kvBudgetPerGpu > 0 };
  }

  function seqCapacity(model, gpu, engine, worker, ctx, quant) {
    const d = modelDerived(model, quant);
    const mem = workerMemory(model, gpu, engine, worker, quant);
    if (!mem.fits) return 0;
    const perSeqPerGpu = (d.kvBytesPerToken * ctx + d.stateBytesPerSeq) / (worker.pp * kvShard(model, worker));
    return worker.dp * Math.floor(mem.kvBudgetPerGpu / perSeqPerGpu);
  }

  // Attended tokens summed over a causal prefill of length L.
  function attendedSum(L, topK) {
    if (!topK || L <= topK) return L * L / 2;
    return topK * topK / 2 + (L - topK) * topK;
  }

  function prefillAttnFlops(model, L) {
    const a = model.attention;
    let f = a.kvLayers * 2 * a.heads * (a.qkDim + a.vDim) * attendedSum(L, a.sparseTopK);
    if (a.indexerHeads) f += a.kvLayers * 2 * a.indexerHeads * a.indexerDim * L * L / 2;
    if (a.linearLayers) f += a.linearLayers * 4 * a.stateElemsPerSeqPerLayer * L;
    return f;
  }

  function decodeAttnFlops(model, ctx) {
    const a = model.attention;
    const attended = a.sparseTopK ? Math.min(ctx, a.sparseTopK) : ctx;
    let f = a.kvLayers * 2 * a.heads * (a.qkDim + a.vDim) * attended;
    if (a.indexerHeads) f += a.kvLayers * 2 * a.indexerHeads * a.indexerDim * ctx;
    if (a.linearLayers) f += a.linearLayers * 4 * a.stateElemsPerSeqPerLayer;
    return f;
  }

  function kvReadBytesPerSeq(model, ctx, quant) {
    const a = model.attention;
    const bytes = quant.kvBits / 8;
    if (!a.sparseTopK) return a.kvLayers * ctx * a.kvElemsPerTokenPerLayer * bytes;
    const idx = a.indexerDim || 0;
    return a.kvLayers * bytes * (Math.min(ctx, a.sparseTopK) * (a.kvElemsPerTokenPerLayer - idx) + ctx * idx);
  }

  function link(gpu, groupSize) {
    return groupSize <= gpu.scaleUpDomain
      ? { bw: gpu.scaleUpGBps * 1e9, alpha: 5e-6 }
      : { bw: gpu.scaleOutGBps * 1e9, alpha: 15e-6 };
  }

  function commTime(model, gpu, worker, tokensPerRank, totalTokens) {
    let t = 0;
    if (worker.tp > 1) {
      const l = link(gpu, worker.tp);
      const msg = tokensPerRank * model.hiddenSize * ACT_BYTES;
      t += 2 * model.numLayers * (2 * (worker.tp - 1) / worker.tp * msg / l.bw + l.alpha);
    }
    if (model.numExperts && worker.ep > 1) {
      const l = link(gpu, worker.ep);
      const bytes = totalTokens / worker.ep * model.expertsPerToken * (worker.ep - 1) / worker.ep
        * model.hiddenSize * DISPATCH_BYTES;
      t += 2 * model.moeLayers * (bytes / l.bw + l.alpha);
    }
    if (worker.pp > 1) {
      const l = link(gpu, worker.gpus);
      t += (worker.pp - 1) * (totalTokens * model.hiddenSize * ACT_BYTES / l.bw + l.alpha);
    }
    return t;
  }

  // One forward pass over all pipeline stages; returns latency in seconds.
  function forwardTime(model, gpu, engine, worker, quant, step) {
    const d = modelDerived(model, quant);
    const bytesPerParam = quant.weightBits / 8;
    const ep = model.numExperts ? worker.ep : 1;
    const shard = kvShard(model, worker);
    const T = step.totalTokens;
    const expertFrac = model.numExperts
      ? 1 - Math.pow(1 - model.expertsPerToken / model.numExperts, T) : 0;
    const bytes = d.denseParams * bytesPerParam / worker.tp
      + d.routedParams * bytesPerParam / ep * expertFrac
      + (step.kvBytesPerRank + step.stateBytesPerRank) / shard;
    const memT = bytes / (gpu.hbmTBps * 1e12 * engine.decodeMbu);
    const flops = step.tokensPerRank * 2 * d.denseParams / worker.tp
      + T * 2 * d.activeExpertParams / ep
      + step.attnFlopsPerRank / worker.tp;
    const compT = flops / (peakTflops(gpu, quant) * 1e12 * engine.prefillMfu);
    const comm = commTime(model, gpu, worker, step.tokensPerRank, T) * (1 - engine.commOverlap);
    return Math.max(memT, compT) + comm;
  }

  function prefillBatchLatency(model, gpu, engine, worker, isl, quant, ranks) {
    return forwardTime(model, gpu, engine, worker, quant, {
      tokensPerRank: isl,
      totalTokens: isl * ranks,
      attnFlopsPerRank: prefillAttnFlops(model, isl),
      kvBytesPerRank: 0,
      stateBytesPerRank: 0,
    });
  }

  function prefillLatency(model, gpu, engine, worker, isl, quant) {
    return prefillBatchLatency(model, gpu, engine, worker, isl, quant, 1);
  }

  function decodeStep(model, gpu, engine, worker, batch, ctx, quant) {
    const d = modelDerived(model, quant);
    const perRank = Math.ceil(batch / worker.dp);
    return forwardTime(model, gpu, engine, worker, quant, {
      tokensPerRank: perRank,
      totalTokens: batch,
      attnFlopsPerRank: perRank * decodeAttnFlops(model, ctx),
      kvBytesPerRank: perRank * kvReadBytesPerSeq(model, ctx, quant),
      stateBytesPerRank: perRank * d.stateBytesPerSeq * 2,
    }) + engine.stepOverheadMs / 1000;
  }

  function maxDecodeBatch(model, gpu, engine, worker, workload, quant) {
    const ctx = workload.isl + workload.osl;
    const cap = seqCapacity(model, gpu, engine, worker, ctx, quant);
    const ok = (b) => decodeStep(model, gpu, engine, worker, b, ctx, quant) * 1000 <= workload.tpotMs;
    if (cap < 1) return { batch: 0, limitedBy: 'memory', stepS: NaN };
    if (!ok(1)) return { batch: 0, limitedBy: 'tpot', stepS: decodeStep(model, gpu, engine, worker, 1, ctx, quant) };
    if (ok(cap)) return { batch: cap, limitedBy: 'memory', stepS: decodeStep(model, gpu, engine, worker, cap, ctx, quant) };
    let lo = 1, hi = cap;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (ok(mid)) lo = mid; else hi = mid;
    }
    return { batch: lo, limitedBy: 'tpot', stepS: decodeStep(model, gpu, engine, worker, lo, ctx, quant) };
  }

  function pow2Upto(n) {
    const out = [];
    for (let v = 1; v <= n; v *= 2) out.push(v);
    return out;
  }

  function enumerateWorkers(model, gpu, maxGpus) {
    const out = [];
    for (const gpus of pow2Upto(maxGpus)) {
      for (const pp of [1, 2, 4]) {
        if (gpus % pp) continue;
        const stage = gpus / pp;
        for (const tp of pow2Upto(Math.min(stage, gpu.scaleUpDomain, 16))) {
          const dp = stage / tp;
          if (!model.numExperts && dp !== 1) continue;
          const ep = model.numExperts ? tp * dp : 1;
          if (model.numExperts && ep > model.numExperts) continue;
          out.push({ tp, pp, dp, ep, gpus });
        }
      }
    }
    return out;
  }

  // Largest ρ such that t·(1 + ρ/(2(1−ρ))) ≤ budget (M/D/1 queueing wait).
  function maxUtil(serviceS, budgetS) {
    const r = budgetS / serviceS - 1;
    if (r <= 0) return 0;
    return Math.min(2 * r / (1 + 2 * r), 0.95);
  }

  function md1Ttft(serviceS, rho) {
    return serviceS * (1 + rho / (2 * (1 - rho)));
  }

  function evalPrefill(ctx, worker, kvTransferS) {
    const { model, gpu, engine, quant, workload } = ctx;
    const tB = prefillBatchLatency(model, gpu, engine, worker, workload.isl, quant, worker.dp);
    const mu = worker.dp / tB;
    const rho = maxUtil(tB, workload.ttftMs / 1000 - kvTransferS);
    if (rho <= 0) return null;
    const workers = Math.ceil(workload.qps / (mu * rho));
    const usedRho = workload.qps / workers / mu;
    return {
      worker, workers, tB, lambdaMax: mu * rho,
      ttftS: md1Ttft(tB, usedRho) + kvTransferS,
    };
  }

  function evalDecode(ctx, worker) {
    const { model, gpu, engine, quant, workload } = ctx;
    const r = maxDecodeBatch(model, gpu, engine, worker, workload, quant);
    if (r.batch < 1) return null;
    const lambdaMax = DECODE_UTIL * r.batch / (r.stepS * workload.osl);
    return { worker, workers: Math.ceil(workload.qps / lambdaMax), batch: r.batch, stepS: r.stepS, lambdaMax, limitedBy: r.limitedBy };
  }

  // Aggregated worker with chunked prefill: prefill time fraction f slows decode steps by 1/(1−f).
  function aggAt(ctx, worker, lambda, tB, cap) {
    const { model, gpu, engine, quant, workload } = ctx;
    const f = lambda * tB / worker.dp;
    if (f >= MAX_AGG_PREFILL_FRAC) return null;
    const seqCtx = workload.isl + workload.osl;
    let batch = 1, stepEff = 0;
    for (let i = 0; i < 40; i++) {
      stepEff = decodeStep(model, gpu, engine, worker, batch, seqCtx, quant) / (1 - f);
      const next = Math.max(1, Math.ceil(lambda * workload.osl * stepEff));
      if (next > cap) return null;
      if (next <= batch) break;
      batch = next;
    }
    const ttftS = md1Ttft(tB, f) + stepEff;
    if (stepEff * 1000 > workload.tpotMs || ttftS * 1000 > workload.ttftMs) return null;
    return { batch, tpotS: stepEff, ttftS };
  }

  function evalAgg(ctx, worker) {
    const { model, gpu, engine, quant, workload } = ctx;
    const tB = prefillBatchLatency(model, gpu, engine, worker, workload.isl, quant, worker.dp);
    const cap = seqCapacity(model, gpu, engine, worker, workload.isl + workload.osl, quant);
    if (cap < 1) return null;
    let lo = 0, hi = worker.dp / tB;
    if (!aggAt(ctx, worker, hi * 1e-3, tB, cap)) return null;
    for (let i = 0; i < 40; i++) {
      const mid = (lo + hi) / 2;
      if (aggAt(ctx, worker, mid, tB, cap)) lo = mid; else hi = mid;
    }
    const lambdaMax = lo;
    const workers = Math.ceil(workload.qps / lambdaMax);
    const at = aggAt(ctx, worker, workload.qps / workers, tB, cap);
    return { worker, workers, lambdaMax, ...at };
  }

  function gcd(a, b) { return b ? gcd(b, a % b) : a; }

  function validateGpu(gpu) {
    const missing = [];
    if (!(gpu.hbmTBps > 0)) missing.push('hbmTBps');
    if (!gpu.tflops || !(gpu.tflops.bf16 > 0)) missing.push('tflops');
    if (!(gpu.memGB > 0)) missing.push('memGB');
    return missing;
  }

  function plan(req) {
    const { model, gpu, engine, workload } = req;
    const quant = req.quant || { weightBits: model.defaultWeightBits, kvBits: 8, stateBits: 32 };
    const mode = req.mode || 'auto';
    const warnings = [];
    const missing = validateGpu(gpu);
    if (missing.length) {
      return { feasible: false, reason: `GPU 规格缺失：${missing.join(', ')}，请填写后再规划`, best: null, candidates: [], warnings };
    }
    if (gpu.estimated && gpu.estimated.length) {
      warnings.push(`${gpu.name} 的 ${gpu.estimated.join(' / ')} 为估算值，结果仅供参考`);
    }
    const ctx = { model, gpu, engine, quant, workload };
    const maxGpus = req.maxGpusPerWorker || Math.max(gpu.scaleUpDomain, 32);
    const workers = enumerateWorkers(model, gpu, maxGpus)
      .filter((w) => workerMemory(model, gpu, engine, w, quant).fits);
    if (!workers.length) {
      const d = modelDerived(model, quant);
      return {
        feasible: false,
        reason: `显存不足：权重 ${(d.weightBytes / 1e9).toFixed(0)} GB，单 worker 最多 ${maxGpus} 卡仍放不下`,
        best: null, candidates: [], warnings,
      };
    }

    const candidates = [];
    if (mode !== 'disagg') {
      for (const w of workers) {
        const a = evalAgg(ctx, w);
        if (!a) continue;
        const pool = { worker: w, workersPerReplica: 1, batch: a.batch };
        candidates.push({
          mode: 'agg', replicas: a.workers, prefill: pool, decode: pool,
          totalGpus: a.workers * w.gpus,
          predicted: { ttftMs: a.ttftS * 1000, tpotMs: a.tpotS * 1000, qpsCapacity: a.workers * a.lambdaMax },
        });
      }
    }
    if (mode !== 'agg') {
      const d = modelDerived(model, quant);
      const kvTransferS = (d.kvBytesPerToken * workload.isl + d.stateBytesPerSeq) / (gpu.scaleOutGBps * 1e9);
      const top = (arr) => arr.filter(Boolean)
        .sort((x, y) => x.workers * x.worker.gpus - y.workers * y.worker.gpus || x.worker.gpus - y.worker.gpus)
        .slice(0, 6);
      const pre = top(workers.map((w) => evalPrefill(ctx, w, kvTransferS)));
      const dec = top(workers.map((w) => evalDecode(ctx, w)));
      for (const p of pre) {
        for (const q of dec) {
          const g = gcd(p.workers, q.workers);
          candidates.push({
            mode: 'disagg',
            replicas: g,
            prefill: { worker: p.worker, workersPerReplica: p.workers / g, batch: p.worker.dp },
            decode: { worker: q.worker, workersPerReplica: q.workers / g, batch: q.batch },
            totalGpus: p.workers * p.worker.gpus + q.workers * q.worker.gpus,
            predicted: {
              ttftMs: p.ttftS * 1000,
              tpotMs: q.stepS * 1000,
              qpsCapacity: Math.min(p.workers * p.lambdaMax, q.workers * q.lambdaMax),
            },
          });
        }
      }
    }

    if (!candidates.length) {
      return { feasible: false, reason: diagnose(ctx, workers), best: null, candidates: [], warnings };
    }
    candidates.sort((x, y) => x.totalGpus - y.totalGpus
      || y.predicted.qpsCapacity / y.totalGpus - x.predicted.qpsCapacity / x.totalGpus);
    const list = candidates.slice(0, 20);
    const best = list[0];
    const pools = best.mode === 'agg' ? [['agg', best.prefill]] : [['prefill', best.prefill], ['decode', best.decode]];
    for (const [role, pool] of pools) {
      if (pool.worker.gpus > gpu.scaleUpDomain) {
        warnings.push(`${role} worker ${pool.worker.gpus} 卡跨 scale-up 域（${gpu.scaleUpDomain} 卡），EP/PP 通信走 scale-out 网络`);
      }
    }
    return { feasible: true, reason: '', best, candidates: list, warnings };
  }

  function diagnose(ctx, workers) {
    const { model, gpu, engine, quant, workload } = ctx;
    const seqCtx = workload.isl + workload.osl;
    const minStepMs = Math.min(...workers.map((w) => decodeStep(model, gpu, engine, w, 1, seqCtx, quant))) * 1000;
    if (minStepMs > workload.tpotMs) {
      return `TPOT ≤ ${workload.tpotMs} ms 无法满足：最快配置 batch=1 单步也要 ${minStepMs.toFixed(1)} ms`;
    }
    const minPrefillMs = Math.min(...workers.map((w) => prefillLatency(model, gpu, engine, w, workload.isl, quant))) * 1000;
    if (minPrefillMs > workload.ttftMs) {
      return `TTFT ≤ ${workload.ttftMs} ms 无法满足：最快配置单请求 prefill 也要 ${minPrefillMs.toFixed(0)} ms`;
    }
    return 'TTFT 与 TPOT 无法同时满足，请放宽 SLA 或增加单 worker 卡数上限';
  }

  return {
    MODELS, GPUS, ENGINES,
    modelDerived, workerMemory, prefillLatency, decodeStep, maxDecodeBatch, plan,
  };
});
