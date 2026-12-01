# TileLang Kernel Foundry — FUTURE (deferred, decided)

Status: APPROVED DIRECTION, explicitly NOT STARTED. Scheduled after the
test series (E1/M1/M2/v4/lensing/valve/Granite) and the 30k landing.
Rationale: swapping kernel substrate mid-campaign would invalidate every
in-flight pre-registration (PR-8 ladder, PR-10 cross-family, PR-12 dose
forks, E1 chunk sweep). Science first on frozen silicon; foundry second.

## What it is
Adopt TileLang (tile-ai/tilelang, TVM-based kernel DSL) as our kernel
foundry where it runs (AMD/HIP, CPU/LLVM; NOT Intel XPU — the B70
torch-xpu path is untouched by this entire plan): TileLang verbs folded
into OUR function shapes, multi-backend from one source, autotuned per
device, pinned by commit hash in third_party/.

## Why (in priority order)
1. Epistemics: auditable emitted source (C/CUDA/HIP) replaces opaque
   fused kernels (foreach wedges), hipblasLt env lotteries, and Triton
   version roulette. For a measurement-first program, inspectable beats
   fast. Keystone-confounds doctrine demands owned compute eventually.
2. Cross-substrate science: same data + algorithm on VulkanVM-tiled vs
   TileLang-FlashAttention vs torch-SDPA tests whether kernel numerics
   move bands/behaviors (pre-registered standalone study, not infra).
3. Performance: autotuned per-device kernels where hand-rolled paths
   hurt (AdamW elementwise, RMSNorm, dequant GEMM). Nice-to-have, not
   the reason.

## How (phased, reversible, no flag day)
- Phase 0: kernel registry + ONE op (RMSNorm: pure elementwise, cheapest
  parity proof) + `VVM_KERNEL_SOURCE=tilelang|native|torch` env (global +
  per-op overrides) + startup log line per op (manifest states which
  silicon ran which math). torch-native fallback always present.
- Phase 1: attention three-way (hand Vulkan vs TileLang-FA vs SDPA)
  under the existing parity harness (forward-match + grad-cos gates).
- Phase 2: fused optimizer step, then dequant paths.
- Compile-once, cache artifacts next to unsloth_compiled_cache precedent.
- Autograd: forward-only first (inference/scoring), backward per op as
  needed; custom-Function bridging documented per op.

## Gates (each phase)
Parity + perf + reversibility-by-flag, or it does not land. B70 path
never touched. 30k run never at risk (scheduled after landing).
