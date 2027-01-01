# fssimu2

Fast [SSIMULACRA2](https://github.com/cloudinary/ssimulacra2) implementation in Zig 0.17 with a CLI, Zig package, and C ABI. Scores sRGB still images (PNG, PNM/PAM, QOI, JPEG, WebP, AVIF, JXL) and 4:2:0 BT.709 Y4M video, and optionally outputs per-pixel Turbo error maps.

> **Fork Notice:** Modified fork of [gianni-rosato/fssimu2](https://github.com/gianni-rosato/fssimu2) (Apache 2.0), updated to Zig 0.17 with JPEG XL input, system `zlib`, and a rewritten multi-threaded SIMD core.

## Performance & Memory

Tested on Linux (**AMD Ryzen 5 5600G**, 6C/12T, Zen 3, boost off), median of 7 runs after 1 warmup (3–5 runs for slow cases), peak RSS via `wait4`:

- **Reference `ssimulacra2`**: [cloudinary/ssimulacra2](https://github.com/cloudinary/ssimulacra2) (`Release`, GCC 16.2.1)
- **Upstream `fssimu2 0.2.0`**: [gianni-rosato/fssimu2](https://github.com/gianni-rosato/fssimu2) (`9883fc8`, Zig 0.16.0, `--release=fast`)
- **This fork**: `tmp-buf/fssimu2` (Zig 0.17.1, `--release=fast`)

PAM inputs are raw RGB, isolating metric and memory cost from image codec decoding.

### Still Images

| Workload | Reference `ssimulacra2` | Upstream `fssimu2 0.2.0` | This Fork (`-t 1`) | This Fork (default) | Speedup vs Ref / Upstream |
|---|---:|---:|---:|---:|---:|
| **4K PAM** (`3840×2160`) | 1422.0 ms · 1209 MiB | 958.5 ms · 709 MiB | 114.9 ms · 79 MiB | **44.4 ms · 89 MiB** | **32.0× / 21.6×** |
| **4K PAM `--err-map`** (`.tga`) | — | 1444.0 ms · 804 MiB | — | **133.6 ms**¹ · **129 MiB** | — / **10.8×** |
| **1080p PAM** (`1920×1080`) | 357.0 ms · 314 MiB | 237.3 ms · 182 MiB | 33.2 ms · 25 MiB | **17.8 ms · 31 MiB** | **20.0× / 13.3×** |
| **1080p PNG** (`1920×1080`) | 439.8 ms · 329 MiB | 300.4 ms · 176 MiB | — | **59.7 ms · 31 MiB** | **7.4× / 5.0×** |

¹ Minimum wall time `101.2 ms` (`14.3×` vs upstream); median includes occasional 33 MiB TGA disk writeback. On a single thread (`-t 1`), 4K PAM is `12.4×` faster than reference (`15.4×` lower peak RSS) and `8.3×` faster than upstream (`9.0×` lower peak RSS).

### Video (1080p Y4M, 60 frames)

| Workload | Upstream `fssimu2 0.2.0` | This Fork | Speedup | Peak RSS |
|---|---:|---:|---:|---:|
| **1080p Y4M 60f (`-t 1`)** | 9699.1 ms · 182 MiB | **1257.4 ms · 19 MiB** | **7.7×** | **9.4× lower** |
| **1080p Y4M 60f (`-t 12`)** | 2127.0 ms · 2315 MiB | **263.6 ms** (~228 FPS) · **168 MiB** | **8.1×** | **13.8× lower** |

## Conformance

Evaluated on [gb82-image-set](https://github.com/gianni-rosato/gb82-image-set) (25 photographic PNGs × `cjxl -d {1.0, 2.0, 4.0}` decoded via `djxl` = **75 pairs**, matching `scripts/validate.py`):

| Comparison (75 pairs) | Mean Diff | Mean Abs Diff | Diff Stddev | Max Abs Diff | PCC | SRCC | KRCC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Upstream `0.2.0` vs Reference | -0.6400 (-0.821%) | 0.6777 | 0.5420 | 1.8037 | 0.999513 | 0.998464 | 0.979099 |
| **This fork vs Reference** | **-0.6311 (-0.810%)** | **0.6706** | **0.5407** | **1.8092** | **0.999498** | **0.998378** | **0.977658** |
| **This fork vs Upstream `0.2.0`** | **+0.0089 (+0.011%)** | **0.0242** | **0.0385** | **0.1405** | **0.999991** | **0.999886** | **0.997117** |

Identical inputs score an exact **`100.00000000`**. Single-threaded (`-t 1`) and multi-threaded runs are deterministic. Run conformance locally with [`uv`](https://docs.astral.sh/uv/) and [`libjxl`](https://github.com/libjxl/libjxl):

```sh
scripts/validate.py --custom ./zig-out/bin/fssimu2 /path/to/gb82-image-set/png/*
```

## Optimizations

- **Dead-weight pruning**: Skips inactive scales, planes, and sub-norms at comptime (scale 5, `X`/`B` at scale 0, and `B` at scales 1–2).
- **4-channel SSIM blur collapse**: Replaces separate `blur(a²)` and `blur(b²)` passes with `blur(0.5·(a² + b²))` and `C2/2`, cutting Gaussian blur channels from 5 to 4 with zero accuracy loss and exact `100.0` identity.
- **L1d-resident tiled pipeline**: Fuses horizontal blur, 9-row ring buffer, vertical blur, SSIM, and edge-map scoring inside a ~27.8 KiB `TileState` with a zero-copy `raw_ring` and 256-row outer banding to avoid 4K DTLB thrashing.
- **SIMD math**: Single-`cbrt` scale-0 luminance (`Y`), AVX2 `vpermps` exponent-table `cbrtVec` with a degree-4 Estrin minimax polynomial (max rel err `9.4e-6`, portable fallback on non-AVX2), piecewise degree-4 Estrin sRGB linearization, and AVX `vrcpps` + Newton-Raphson division.
- **`f16` pyramid storage**: Stores scales 1–4 linear-RGB pyramids in `f16` on targets with hardware F16C or AArch64 FP16 (`f32` fallback otherwise), halving pyramid memory and L3 bandwidth.
- **Full multi-core scaling**: Schedules scales 0–2, fused L2-warm scale 1→2 downscaling, and error-map generation across all threads via dynamic atomic row-band work-stealing and a Linux `futex` barrier (`yield` fallback on non-Linux).
- **Fused BT.709 YUV420 scoring**: Decodes YUV420 planes directly into L1d linear-RGB tiles using pre-folded affine coefficients, eliminating full-frame RGB buffers.
- **Error maps & I/O**: Replaces per-pixel `powf` with a comptime 4096-entry `sqrt`-indexed LUT + exact 257-entry monotone threshold refinement; vectorizes 2×/4× bilinear upscaling; reuses the caller's `error_map` buffer in-place; streams TGA via SIMD `vpshufb` chunks; passes little-endian PNG error maps zero-copy; uses a single-allocation P7/P6/P5 reader and SSE4.1/SSSE3 `libspng`.

## Build & Install

### Requirements

- [Zig](https://ziglang.org/download/) `0.17.1` or a later 0.17 release
- [libjpeg-turbo](https://libjpeg-turbo.org), [libwebp](https://chromium.googlesource.com/webm/libwebp), [libavif](https://github.com/AOMediaCodec/libavif), [libjxl](https://github.com/libjxl/libjxl), [zlib](https://zlib.net)

### Build

```sh
zig build --release=fast
```

Default builds target `-Dcpu=native` (enabling host SIMD such as AVX2/FMA/F16C or FP16). Pass `-Dcpu=baseline` for portable binaries.

Outputs in `zig-out/`:
- `bin/fssimu2` — CLI executable
- `lib/libssimu2.{so,dylib,dll}` — C ABI shared library
- `include/ssimu2.h` — C header
- `lib/pkgconfig/ssimu2.pc` — relocatable `pkg-config` file

Install system-wide:

```sh
zig build --release=fast --prefix /usr/local
```

## Usage

```sh
fssimu2 [options] <reference> <distorted>

options:
  --json                 output result as json
  --err-map <out>        save error map to .png/.tga (still images only)
  -t, --threads <n>      worker threads (default: CPU threads)
  -h, --help             show this help
  -v, --version          show version information
```

Supported inputs: sRGB PNG, PNM/PAM, QOI, JPEG, WebP, AVIF, JXL, and 4:2:0 BT.709 Y4M (8/9/10/12/16-bit; limited range by default, full range when `XCOLORRANGE=FULL` is present).

```sh
# Still image score
./zig-out/bin/fssimu2 ref.png dst.png

# Still image with JSON output and Turbo error map
./zig-out/bin/fssimu2 --json --err-map err.png ref.png dst.png

# Y4M video score (reports avg, stddev, median, p5, p95, min, max)
./zig-out/bin/fssimu2 -t 12 ref.y4m dst.y4m
```

### Error Map

`--err-map <out>` writes a per-pixel [Turbo](https://research.google/blog/turbo-an-improved-rainbow-colormap-for-visualization/) error map as PNG or uncompressed 32-bit TGA. Example (`./fssimu2 --err-map map.png ref.png dst_bad.png`, score `49.37005220`):

![Sample Error Map](./map.webp)

## Library Usage

### Zig

1. Fetch the package:
   ```sh
   zig fetch --save git+https://github.com/tmp-buf/fssimu2.git
   ```

2. Expose the module in `build.zig`:
   ```zig
   const fssimu2 = b.dependency("fssimu2", .{
       .target = target,
       .optimize = optimize,
   });
   bin.root_module.addImport("fssimu2", fssimu2.module("fssimu2"));
   ```

3. Call the exported functions from `@import("fssimu2")`:
   - `computeSsimu2(allocator, ref, dist, w, h, channels, error_map)` — single-threaded score (+ optional error map)
   - `computeSsimu2Threaded(allocator, ref, dist, w, h, channels, error_map, max_threads)` — multi-threaded score (+ optional error map)
   - `computeSsimu2Parallel(allocator, ref, dist, w, h, channels)` — multi-threaded using all CPU threads
   - `computeSsimu2WithWorkspace(&ws, ref, dist, w, h, channels, error_map)` — reusable `Workspace` for frame loops
   - `computeSsimu2Yuv420WithWorkspace(&ws, ref_yuv, dist_yuv, w, h)` — direct 8-bit 4:2:0 BT.709 scoring

### C ABI

Include `<ssimu2.h>` and link with `-lssimu2` (or `pkg-config --cflags --libs ssimu2`):

```c
#define SSIMU2_OK 0
#define SSIMU2_INVALID_CHANNELS 1
#define SSIMU2_OUT_OF_MEMORY 2

// channels must be 3 (RGB) or 4 (RGBA; alpha is ignored).
// reference and distorted must hold at least (width * height * channels) bytes.
int ssimulacra2_score(
    const uint8_t *reference,
    const uint8_t *distorted,
    unsigned width,
    unsigned height,
    unsigned channels,
    double *out_score
);

// error_map must hold at least (width * height) uint32_t RGBA pixels.
int ssimulacra2_score_with_map(
    const uint8_t *reference,
    const uint8_t *distorted,
    unsigned width,
    unsigned height,
    unsigned channels,
    double *out_score,
    uint32_t *error_map
);
```

Build and run the examples in `c_abi_example/`:

```sh
cd c_abi_example
cc test.c pam_dec.c -I../zig-out/include -L../zig-out/lib -lssimu2 -o test
cc test_with_map.c pam_dec.c -I../zig-out/include -L../zig-out/lib -lssimu2 -o test_map

# Linux (use DYLD_LIBRARY_PATH on macOS; omit if installed system-wide)
LD_LIBRARY_PATH=../zig-out/lib ./test ref.pam dst.pam
LD_LIBRARY_PATH=../zig-out/lib ./test_map ref.pam dst.pam map.pam
```

## License

Apache 2.0 — see [LICENSE](./LICENSE).

Forked from [gianni-rosato/fssimu2](https://github.com/gianni-rosato/fssimu2). Includes code from [libspng](https://libspng.org) and [vapoursynth-zip](https://github.com/dnjulek/vapoursynth-zip); third-party licenses are in `legal/`.
