# Does it only work at 3 bit? Measuring CDCL-GPTQ from 2 to 8 bit

Measurements of 2026-11-13 (2/3/4 bit, already in `RESULTS-tinyllama.md`) and 2026-11-15 (5/6/8 bit, added here),
same machine and same binary: Intel Core Ultra 9 285K (24 cores), the RTX 5070 Ti only for the Hessians and the
evaluation, Rust 1.100 + MSVC Build Tools, `RUSTFLAGS="-C target-cpu=native"`, WikiText-2 **test** split.

**The question.** Is the repair interesting only at 3 bit, or does it hold as the bit-width grows? And can the
whole curve be written as a function of the bit count?

**The answer, up front.** Both the damage GPTQ leaves behind and the repair CDCL buys fall as a clean
exponential in the bit count, with half-lives of **0.38** and **0.28 bit**. At 3 bit CDCL still moves perplexity
by 9.0% (16.6% with the mse grid); at 4 bit by 0.42%; at 5 bit by 0.065%; at 6 bit it is *worse* by 0.009% and
at 8 bit better by 0.003%, i.e. noise. The zone where it pays is **2–4 bit, with 3 bit the best trade**. Beyond
8 bit the engine refuses to run (widths outside `2..=8` are rejected), and past ~11 bit there is nothing left
to repair: the source weights are fp16, so a "32-bit" model *is* the fp16 model and the gain is exactly zero.

## Figure

Public copy (album): <https://imgur.com/a/m9Lq3Gb>

Same figure on disk: `runs/bit-gain-vs-bits.png` (264 KB) and `runs/bit-gain-vs-bits.svg` (204 KB, vector).
Git tracks `runs/*.md` only, so the images live on this machine. Left panel: perplexity change in % on a log
scale, dots = measured at 2–8 bit, solid line = the fitted law, dashed = extrapolation to 32 bit, with the
0.5% threshold and the crossover at ~4.1 bit. Right panel: the proxy-loss gain of the very same runs against
the synthetic layers of `cdclq bench` — that is the warning in section "What the proxy gain cannot do".

## Protocol

| | |
|---|---|
| model | `TinyLlama/TinyLlama_v1.1`, 1,100 M parameters, 22 layers, fp16 source weights 2200 MB; 154 quantized 2-D tensors = 969 M parameters |
| what is new here | `b5-gptq`/`b5-cdcl`, `b6-*`, `b8-*`: group 128, act-order, damp 0.01, no mse-grid, plain codes (the same settings as the 3/4-bit plain rows) |
| bit-widths | 2 (g128 and g64+mse), 3 (g128 and g128+mse), 4, 5, 6, 8 |
| Hessians | `hess-128x2048.safetensors`, WikiText-2 train, 128 sequences × 2048 tokens (the same file for every row) |
| evaluation | WikiText-2 **test**, 334,521 tokens, non-overlapping chunks of 1024, fake-quant weights from `dequant/` |
| disk cost of the sweep | `--no-packed` plus deletion of `runs/<config>/dequant` right after each evaluation: **0.1 MB per configuration**, 6 new configurations ≈ 0.6 MB total |
| memory | ~7 GB peak for the 5/6/8-bit evaluations, no extra GPU memory; the synthetic sweep stays under 400 MB and writes nothing |
| second model | Gemma-2-2b-it at 3 bit mse (see `RESULTS-gemma.md`), used only as a second data point for the damage law |
| synthetic control | `cdclq bench`, 3 layer shapes × 2–3 seeds, bits 2..8, 8 threads |

## Results — TinyLlama-1.1B, WikiText-2 test

fp16 reference: perplexity **8.719040**, top-1 **54.185%**.

| bit | variant | bpw | ppl GPTQ | damage vs fp16 | ppl CDCL | **CDCL gain** | damage recovered | proxy gain | top-1 GPTQ / CDCL | weight error ε | quant time GPTQ → CDCL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | g128 | 2.19 | 29056.41 | +333152% | 1671.27 | **+94.25%** | 0.03% | 37.8% | 0.35 / 7.66 | 0.664 | 69 → 250 s (3.6×) |
| 2 | g64 + mse | 2.38 | 197.92 | +2170% | 47.22 | **+76.14%** | 3.5% | 10.4% | 22.32 / 33.49 | 0.536 | 92 → 257 s (2.8×) |
| 3 | g128 | 3.19 | 13.6662 | +56.74% | 12.4355 | **+9.01%** | 15.9% | 13.9% | 47.94 / 49.04 | 0.268 | 55 → 234 s (4.3×) |
| 3 | g128 + mse | 3.19 | 12.8844 | +47.77% | 10.7503 | **+16.56%** | 34.7% | 8.2% | 49.08 / 50.84 | 0.288 | 109 → 260 s (2.4×) |
| 4 | g128 | 4.19 | 9.1018 | +4.39% | 9.0640 | +0.415% | 9.5% | 8.3% | 53.55 / 53.62 | 0.124 | 78 → 235 s (3.0×) |
| 5 | g128 | 5.19 | 8.7959 | +0.88% | 8.7902 | +0.065% | 7.3% | 7.2% | 54.04 / 54.04 | 0.060 | 53 → 271 s (5.1×) |
| 6 | g128 | 6.19 | 8.7383 | +0.22% | 8.7391 | **−0.009%** | — | 6.9% | 54.15 / 54.15 | 0.029 | 53 → 315 s (5.9×) |
| 8 | g128 | 8.19 | 8.7190 | −0.001% | 8.7187 | +0.003% | — | 6.9% | 54.19 / 54.18 | 0.0073 | 117 → 317 s (2.7×) |

**damage** = 100·(ppl_GPTQ/ppl_fp16 − 1) is what the bit-width costs; **CDCL gain** =
100·(ppl_GPTQ − ppl_CDCL)/ppl_GPTQ is what the repair buys; **damage recovered** = gain/damage is the fraction of
that damage the repair actually undoes. ε is `rel_l2_weights` from the evaluation (fake-quant against the
original fp16 weights).
`bpw` is the area-weighted `bits_total` from `report.json`: code bits plus the per-group f16 scale and 8-bit
zero point, so g128 costs 0.19 bits on top of the code width.

Second model, same protocol, group 128 with mse grid, 291,555 tokens (fp16 ppl 17.8747, top-1 45.44):

| bit | bpw | ppl GPTQ | damage vs fp16 | ppl CDCL | CDCL gain | damage recovered | proxy gain | top-1 GPTQ / CDCL | quant time GPTQ → CDCL |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 3.19 | 20.0526 | +12.19% | 19.9262 | +0.63% | 5.2% | 6.8% | 43.95 / 43.94 | 173 → 640 s (3.7×) |

Caveat on this row, already recorded in `RESULTS-gemma.md`: the GPTQ baseline was quantized with the Hessians
captured in bf16, the CDCL run with the ones captured after the split fix, so +0.63% is an **upper bound** on
the real Gemma gain. Gemma at 4 bit (mse, CDCL) gives 18.1548 ppl = +1.57% over fp16, but there is no 4-bit
GPTQ partner on disk, so no repair gain can be computed for it.

## The three laws

Regressing log y on the bit count b, by least squares over the measured points:

```
damage(b)    = 9749%  x 0.1611^b     R2 = 0.978   n = 4   (b3..b6, g128)   ->  /6.2 per bit,  half-life 0.38 bit
gain(b)      = 12090% x 0.0847^b     R2 = 0.980   n = 3   (b3..b5)         ->  /11.8 per bit, half-life 0.28 bit
recovered(b) = 48.3%  x 0.6799^b     R2 = 0.963   n = 3                    ->  x0.68 per bit, half-life 1.80 bit
```

In base 2 the slopes are 2^(−2.63 b), 2^(−3.56 b), 2^(−0.56 b). The identity `gain = recovered x damage` is exact
by definition, and the two fitted slopes add up as they should. The same damage law written against the weight
error ε instead of the bit count:

```
damage(eps)  = 1078 x eps^2.47       R2 = 0.988   n = 5   (b3..b6 plus the 3-bit mse variant)
```

ε halves at every bit (0.268 → 0.124 → 0.060 → 0.0295), so this is the same law seen from the other side; the
exponent 2.47 is above the naive quadratic expectation, i.e. perplexity punishes the outlier weights harder than
the mean squared error would. It stops holding below 3 bit: at 2 bit g128 the measured damage is +333152% while
the law predicts 392%, because past a certain point perplexity is exploding, not degrading.

Residual size, so the laws are used honestly (fit prediction versus measured):

| bit | damage fit | damage measured | gain fit | gain measured |
|---|---|---|---|---|
| 3 | 40.8% | 56.7% | 7.34% | 9.01% |
| 4 | 6.57% | 4.39% | 0.622% | 0.415% |
| 5 | 1.058% | 0.881% | 0.0527% | 0.0646% |
| 6 | 0.171% | 0.221% | 0.0045% | (not resolvable) |
| 8 | 0.0044% | ~0 (−0.001%) | 3.2e-05% | (not resolvable) |

So the fits are good to a factor 1.3–1.4 at the near end and are a **ranking and crossover tool**, not a source
of third decimals. Crossover from the gain law: it drops below 0.5% at **b = 4.09**, below 0.1% at b = 4.74,
below 0.01% at b = 5.67. Note that the real curve hits the fp16 floor *earlier* than the fit suggests: at 8 bit
the measured damage is already −0.001%, indistinguishable from zero, while the fit still says 4.4e-03%.

The laws describe one model and one settings family. **The constants do not travel far.** With TinyLlama's
recovered fraction (15.9% at 3 bit) the predicted Gemma gain at 3 bit would be 1.94%, against a measured ≤0.63%:
wrong by a factor 3. And inside TinyLlama itself, adding `--mse-grid` lifts recovered damage from 15.9% to 34.7%
at the same bits and group. What transfers across models is the *shape* (both damage and gain collapse
exponentially with the bit count, and the repair is worth a fraction of the damage, not a fixed amount); what
does not transfer is the constant. Two models are not enough to fit that constant, and one of the two pairs has
the Hessian caveat above.

## What the proxy gain cannot do

The layer-local objective is what the repair optimizes, and it keeps reporting a healthy improvement exactly
where perplexity has stopped moving:

| bit | 2 | 2 (g64+mse) | 3 | 3 (mse) | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|---|---|
| proxy gain, real TinyLlama | 37.8% | 10.4% | 13.9% | 8.2% | 8.3% | 7.2% | 6.9% | 6.9% |
| proxy gain, synthetic `attn2048` | 18.6% | — | 10.3% | — | 6.9% | 5.0% | 5.4% | 2.6% |

On the real model, restricting to b ≥ 4, the proxy gain is `9.245% x 0.960^b` — a half-life of 17 bit with
R² = 0.628, which is not a decay: it is a **plateau at ~7%**. It says "7% better objective" at 6 and 8 bit,
where the perplexity difference is −0.009% and +0.003%. The synthetic control behaves the other way and keeps
decaying (attn2048 half-life 2.44 bit, R² = 0.923; `gateup5632x2048` 2.45 bit, R² = 0.932; `down2048x5632`
1.77 bit, R² = 0.953): the proxy loss of an isolated layer does not transfer to a real model, so it must not be
used as the acceptance test for the method. This is the same warning the README makes about `cargo bench`
numbers, now with data behind it.

## Beyond 8 bit

`src/engine.rs:241-242` rejects any `bits` or `skeleton_bits` outside `2..=8` ("bits and skeleton_bits must be
in 2..=8"), so 9..32 is not measurable with this engine:
everything past 8 bit in the figure is the fitted law, drawn dashed and labelled as such in the shaded band.

| b | damage, extrapolated | gain, extrapolated |
|---|---|---|
| 6 | 1.706e-01% | 4.472e-03% |
| 8 | 4.430e-03% | 3.210e-05% |
| 9 | 7.138e-04% | 2.720e-06% |
| 11 | 1.853e-05% | 1.952e-08% |
| 16 | 2.013e-09% | 8.523e-14% |
| 24 | 9.147e-16% | 2.263e-22% |
| 32 | 4.157e-22% | 6.009e-31% |

The number is not the point, the floor is: the source weights are **fp16**, an 11-bit mantissa, so from about
11 bit on the fake-quant weights *are* the original weights — the damage is not small, it is exactly zero, and
so is the gain. With bf16 source weights (Gemma, 8-bit mantissa) the floor arrives even earlier. A 32-bit run
would therefore be a slower way of copying the fp16 model: ppl 8.719040, gain 0 by construction. Extending the
engine past 8 bit would need fp32/fp64 source weights, and nothing in LLM serving asks for that.

## Verdict: where it performs

| bit | verdict |
|---|---|
| 2 | CDCL rescues the quantization from being useless (+94% / +76% of perplexity back) but the model is still far from fp16: the best 2-bit result here is 47.2 ppl, +442%. Worth it only when 2 bit is a hard constraint. |
| 3 | **The best trade.** −9.0% ppl (plain) or −16.6% with `--mse-grid`, top-1 +1.10 / +1.75 points, for 2.4–4.3× the quantization time. The strongest absolute result on disk is 10.75 ppl at 3.19 bpw. |
| 4 | Marginal: +0.415%, already under the 0.5% level that pays for 3× CPU. |
| 5 | No: 0.065% for 5.1× the time. |
| 6, 8 | No: −0.009% and +0.003%. GPTQ alone is +0.22% off fp16 at 6 bit and identical to it at 8 bit (8.7190 vs 8.7190, top-1 54.19 vs 54.19): there is nothing left to repair. |

Cheaper decision rule than running the repair: quantize with plain GPTQ at the target width (one pass, 2–6×
faster than the repair), read the damage, and expect the repair to undo roughly
`48% x 0.68^b` of it. Under a few percent of damage the repair is not worth starting.

## Limits of this sweep

- The gain law rests on 3 points and the damage law on 4; they are fits over the measured range, not validated
  predictions. The crossover at ~4.1 bit inherits that uncertainty (the residual table above is ±30–40%).
- Only two models, and the Gemma pair carries the Hessian-precision caveat.
- There is no repeated run, so there is no measured run-to-run floor. The pipeline is deterministic for fixed
  weights, but that does not say how much of a 0.01% difference is signal; both the 6-bit sign and the 8-bit
  damage are quoted as "not resolvable" for that reason.
- Times are for this machine (24-core CPU, no GPU in the quantization path) and scale with core count.

## Where the numbers live

`runs/<config>/report.json` (bpw, `loss_gptq`/`loss_final`, `bits_total`, `total_secs`) and
`runs/<config>.eval.json` (ppl, top-1, `rel_l2_weights`) for `fp16`, `b2*`, `b3*`, `b4*`, `b5-*`, `b6-*`,
`b8-*`; `runs/sweep_bits.progress.txt` has the raw sweep lines; the figure is
`runs/bit-gain-vs-bits.{png,svg}`, public copy at the imgur link above.
The `dequant/` weights of the 5/6/8-bit runs were deleted after evaluation, so the perplexities cannot be
re-derived from disk without re-running the quantization.

## How to reproduce the new rows

```powershell
# Hessians once (GPU, ~3 min)
.venv\Scripts\python.exe scripts\capture_hessians.py --model models\TinyLlama-1.1B --text data\calib.txt `
       --out hess-128x2048.safetensors --nsamples 128 --seqlen 2048 --batch 2

# per bit width and method, 0.1 MB of disk each (--no-packed + delete the fake-quant weights after the eval)
foreach ($bits in 5, 6, 8) {
  foreach ($m in 'gptq', 'cdcl') {
    .\target\release\cdclq.exe quantize --weights models\TinyLlama-1.1B\model.safetensors `
        --hessians hess-128x2048.safetensors --out-dir "runs\b$bits-$m" --bits $bits --method $m --group 128 --no-packed
    .\.venv\Scripts\python.exe scripts\eval_ppl.py --model models\TinyLlama-1.1B --text data\wikitext2-test.txt `
        --seqlen 1024 --dequant "runs\b$bits-$m\dequant\model.safetensors" --json "runs\b$bits-$m.eval.json"
    Remove-Item -Recurse -Force "runs\b$bits-$m\dequant"
  }
}
```
