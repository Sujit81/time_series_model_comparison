# Benchmark Report — Timestral-209M vs Chronos-3-large

> Report builder spec: fill every `{{...}}` from `benchmark/results/**/*.json` merged with
> `plan.json` (test names/categories/flags). Drop sections whose tests were skipped, but
> keep a "Skipped" row. Mark every perf table `CPU-only` — no GPU was present.
>
> Run ID: `{{run_id}}` | Date: `{{date}}` | Branch: `timestral_vs_chronos3` | Commit: `{{git_sha}}`

## 1. Executive summary

- One paragraph: what was tested (27 feature areas, accuracy on N datasets × 3 horizons ×
  3 windows, perf sweeps), headline winner per category.
- **Scorecard** (0–5 per cell, weighted):

| Category | Timestral-209M | chronos-3-large | Notes |
|---|---|---|---|
| Overall accuracy (WQL) | {{s}} | {{s}} | |
| Point accuracy (MASE) | {{s}} | {{s}} | |
| Interval calibration (PICP) | {{s}} | {{s}} | |
| Feature completeness | {{s}} | {{s}} | text excluded |
| Latency | {{s}} | {{s}} | CPU-only |
| Throughput | {{s}} | {{s}} | |
| Memory footprint | {{s}} | {{s}} | |
| Robustness/edge cases | {{s}} | {{s}} | |
| Deployment effort | {{s}} | {{s}} | |
| **Total** | {{s}} | {{s}} | |

## 2. Environment & hardware

| Item | Value |
|---|---|
| CPU | {{model}} ({{cores}} cores) |
| RAM | {{gb}} GB total, peak used {{gb}} |
| GPU | NONE — all tests CPU |
| OS / kernel | {{uname}} |
| Python | {{ver}} (.venv) |
| torch | {{ver}} (CPU build) |
| timestral | {{ver}} | chronos-forecasting | {{ver}} |
| transformers / einops / pandas | {{vers}} |
| Load dtype | timestral fp32; chronos fp16→fp32 on CPU |
| Power/thermal notes | {{opt}} |

## 3. Model inventory

| | Timestral-209M | chronos-3-large |
|---|---|---|
| Hub id | mistralai/Timestral-209M | amazon/chronos-3-large |
| Params / file | 209M / 837MB | 1.5B / 3.02GB (fp16) |
| Arch | 24L×768, patch32, DHF dec-tokens | 36L×1536, patch16, enc-only + group attn |
| Context / pass horizon | 32768 / 1024 | 32768 / 1024 |
| Quantiles | 21 (0.01–0.99) | 103 (0.001–0.999) |
| License weights | Modified MIT | Apache-2.0 |

## 4. Load & cold start

| Metric | Timestral | Chronos-3 |
|---|---|---|
| Weight download (MB, first time) | {{}} | {{}} |
| `from_pretrained` cached load (s) | {{}} | {{}} |
| First forecast latency (cold, s) | {{}} | {{}} |
| Warm forecast latency (same shape, s) | {{}} | {{}} |
| RSS after load (MB) | {{}} | {{}} |

## 5. Feature matrix

Status: ✅ pass | ⚠ pass w/ caveat | ❌ fail | ➖ n/a | ⊘ skipped.
One row per plan.json test id, columns = models.

| Test | Feature | Timestral | Chronos-3 | Notes |
|---|---|---|---|---|
| F01 | load | {{}} | {{}} | |
| F02 | univariate | {{}} | {{}} | |
| ... | (all 27 ids from plan.json) | | | |

Then per failed/⚠ test: the error excerpt + repro snippet.

## 6. Accuracy evaluation

Protocol: rolling origin, 3 windows, horizons {24,96,360}; seasonal period for MASE =
{{per dataset}}. Table per dataset; aggregate row = geometric mean over series.

| Dataset | Model | H | MASE↓ | sMAPE↓ | RMSE↓ | CRPS↓ | WQL↓ | PICP@80 | PICP@95 | MPIW@80 |
|---|---|---|---|---|---|---|---|---|---|---|
| syn_trend_seasonal | timestral | 24 | | | | | | | | |
| ... | | | | | | | | | | |

Also:
- Per-horizon summary chart data (accuracy vs horizon per model).
- Quantile pinball table per level {0.1,0.5,0.9,0.99} (chronos 0.001/0.999 extra).
- Calibration plot data: nominal vs empirical coverage.
- Aggregate-forecast accuracy table (chronos only): |truth−pred| for sum/max/min + coverage.

## 7. Performance (CPU-only, 8 cores)

Latency over 5 repeats + 1 warmup; report p50 / p95 / p99 (p99 with ≥5 runs is max).

### 7.1 Latency vs context (H=96, B=8)

| Model | ctx=512 | ctx=4096 | ctx=32768 |
|---|---|---|---|
| timestral | | | |
| chronos-3-large | | | (note CPU caveat; use ctx≤4096 if too slow) |

### 7.2 Latency vs horizon (ctx=4096)

| Model | H=24 | H=96 | H=360 | H=1024 | H=2048 |
|---|---|---|---|---|---|

### 7.3 Throughput vs batch (ctx=4096, H=96)

| Model | B=1 | B=8 | B=32 | series/s | steps/s |
|---|---|---|---|---|---|

### 7.4 Flag cost table

| Flag | Model | time delta vs off | accuracy delta |
|---|---|---|---|
| symmetric_averaging | both | | |
| trend_differencing | chronos | | |
| context_upsampling | chronos | | |
| cross_learning | chronos | | |

## 8. Hardware utilization

| Metric | Timestral | Chronos-3 |
|---|---|---|
| Peak RSS during forecast (MB) | | |
| RSS after idle load (MB) | | |
| Peak VRAM (MB) | n/a (no GPU) | n/a |
| Avg CPU % during run | | |
| Time-series profile | attach mem/time curve data points | |

## 9. Feature-flag ablations

For each flag: config A (off) vs B (on) — WQL + latency delta, verdict "worth it".

## 10. Robustness & edge cases

| Case | Timestral | Chronos-3 | Expected vs actual |
|---|---|---|---|
| 15% missing + gap block | | | |
| Constant series | | | |
| All-NaN context | | | chronos->0 per fallback |
| Single observation | | | |
| 1e±20 outliers | | | |
| Negative / mixed sign | | | |
| Integer counts | | | snap_integers check |
| ctx>32768 truncation | | | most-recent kept |

## 11. Exact configuration used

JSON dump per model: all flags/context/batch/dtype actually used per test phase
(verbatim from run scripts — enables reproduction).

## 12. Failures, caveats, limitations

- Enumerated failure list w/ tracebacks (from progress.json failed entries).
- CPU-only caveat quantified (chronos-3-large expected GPU speedup unknown here).
- Zero-shot only; no fine-tuning evaluated. Chronos text excluded.

## 13. Appendix

- File map: results/{test}/{model}/metrics.json + raw.jsonl schema
  `{ts,test_id,model,metric,value,unit,tags{dataset,horizon,window,ctx,batch}}`
- Reproduction commands per phase.
- Progress dump: final progress.json snapshot.
