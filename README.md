# MetalForge

[![CI](https://github.com/yassinsolim/metal-llm-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/yassinsolim/metal-llm-lab/actions/workflows/ci.yml)

Metal 3 compute kernels for LLM inference on Apple silicon, each with a CPU reference it is tested
against. Includes a Swift library, a command-line profiler and a macOS/iOS benchmark app.
Pure Swift and Metal Shading Language, no dependencies, no model weights.

## Kernels

| Kernel | What it does |
|---|---|
| `q4_0_gemv_f16`, `q8_0_gemv_f16` | Matrix-vector multiply that dequantizes GGUF `Q4_0` / `Q8_0` blocks on the fly |
| `fp16_gemv_f16` | Unquantized baseline with the same work distribution |
| `fp16_gemm_simdgroup` | Matrix multiply on `simdgroup_half8x8`, in 32×32 threadgroup tiles of 8×8 hardware tiles |
| `rmsnorm_f32`, `rmsnorm_residual_add` | RMSNorm, optionally fused with the residual add |
| `rope_neox_f32` | In-place rotary embedding, NeoX pairing, with YaRN frequency scaling |
| `swiglu_fused_f32` | `silu(gate) * up` in one pass |
| `kv_cache_quant_int8`, `kv_cache_dequant_int8` | Symmetric INT8 KV cache with one scale per head |
| `flash_attn_tiled_f32` | Tiled attention with an online softmax, causal mask and grouped-query heads. Never stores the score matrix |

## Use

Needs an Apple silicon Mac with Xcode 16 (macOS 14+), or an iPhone or iPad on iOS 17+.

```sh
swift run metal-forge-cli verify                      # CPU and Metal parity for every kernel
swift run -c release metal-forge-cli bench --preset 7b   # or 14b, 35b-moe; --json for JSON
swift run metal-forge-cli quant-check                 # quantization error; needs no GPU
swift test
```

As a library:

```swift
import MetalForgeCore

let metal = try MetalExecutor()
let weights = try QuantizedMatrix<BlockQ4_0>(quantizing: values, rows: 512, columns: 2048)
let y = try metal.floats(metal.gemv(weights, x))  // x: [Float16]
```

`MetalExecutor` loads a metallib you pass it, else the app's `default.metallib`, else it compiles
the bundled sources. `scripts/build-metallibs.sh` builds metallibs for macOS and iOS.

The app:

```sh
brew install xcodegen
xcodegen generate
open MetalForge.xcodeproj
```

Build it for Apple silicon only: `Float16` does not exist on Intel Macs, so a generic macOS build
needs `ARCHS=arm64`. Running on a device needs your own signing team.

## How results are checked

`verify` and the tests compare twice: the FP32 CPU reference against an independent FP64
computation, then the Metal kernel against the reference. Shapes are chosen to end inside tiles.

Largest absolute error, Metal against CPU, on the CI runner's GPU:

| Kernel | Error | Limit |
|---|---:|---:|
| `q4_0_gemv_f16` | 1.5e-5 | 1e-4 |
| `q8_0_gemv_f16` | 2.1e-5 | 1e-4 |
| `fp16_gemv_f16` | 3.2e-5 | 1e-4 |
| `fp16_gemm_simdgroup` | 0 | 1e-5 |
| `rmsnorm_f32`, `rmsnorm_residual_add` | 1.2e-6 | 1e-5 |
| `rope_neox_f32` | 1.8e-7 | 1e-5 |
| `swiglu_fused_f32` | 9.5e-7 | 1e-5 |
| `kv_cache_quant_int8` | 0 | 1 step |
| `kv_cache_dequant_int8` | 0 | 1e-6 |
| `flash_attn_tiled_f32` | 4.3e-7 | 1e-5 |

CI runs on GitHub's `macos-15` machines, whose GPU is Apple's paravirtualized device. It compiles
all shaders for macOS and iOS with warnings as errors, runs every kernel on that GPU, and builds
both apps. Not covered:

- **Speed.** CI only proves the benchmark runs. No figures are published here because none have been
  measured on a physical device yet.
- **iPhone and iPad hardware.** The iOS shaders and app are compiled, not run on a device.

On a machine without a Metal device, GPU tests skip, `verify` says that it checked the CPU half only
(`--require-gpu` makes that an error) and `bench` exits with status 69.

## Benchmark method

`bench` times layer shapes from three model classes: 7B (4096 → 14336), 14B (5120 → 17408) and one
expert of a 35B-A3B mixture of experts (2048 → 512). Attention runs a 64-query chunk at the end of
4K to 32K contexts. Cases are interleaved, and the starting case rotates each round so that clock and
thermal drift does not favour one of them.

Times are GPU timestamps. GB/s counts the bytes a kernel reads and writes, and TFLOP/s its
multiplies and adds, both over the median time. The weights are random, and small matrices can fit in
the GPU's caches, so GB/s is effective throughput rather than a memory bandwidth measurement.

## Limits

- GEMV needs a column count divisible by 32, as GGUF does.
- `fp16_gemm_simdgroup` needs 32-wide simdgroups.
- Attention keeps its tiles in threadgroup memory. With the usual 32 KB, heads up to 450 wide fit;
  wider ones are rejected with an error. The iOS Simulator has less, so the 35B-A3B benchmark
  (256-wide heads) stops with that error there.

## License

MIT
