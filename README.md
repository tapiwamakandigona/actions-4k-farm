# actions-4k-farm

**Turn GitHub Actions into a free, parallel 4K 48fps AI video render farm — zero GPU required.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Pipeline](https://img.shields.io/badge/Pipeline-RIFE%20v4.6%20%2B%20Real--ESRGAN%20x4%20%2B%20HEVC-1D4ED8)](#how-it-works)
[![Runners](https://img.shields.io/badge/GitHub%20Actions-12%20Parallel%20Shards-047857)](.github/workflows/render4k.yml)

`actions-4k-farm` shards a video across parallel `ubuntu-latest` GitHub Actions runners to run neural frame interpolation (**RIFE v4.6** via Mesa `lavapipe` CPU Vulkan, with automatic `ffmpeg minterpolate` fallback), **4x AI super-resolution** (**Real-ESRGAN `realesr-general-x4v3`** / `SRVGGNetCompact` with memory-bounded 384px tiling), and final **4K HEVC (`libx265`, 25 Mbps, `hvc1`)** encoding with original audio preserved.

## How It Works

```text
input/input.mp4
      │
      ▼  [Job 1: prep]
  Extract audio + PNG frames ──► RIFE v4.6 interpolation (48 fps) ──► Split into N tar shards
      │
      ▼  [Job 2: upscale — matrix of N parallel ubuntu-latest runners]
  Shard 00..N-1 ──► CPU Real-ESRGAN x4 (384px tiles) ──► Near-lossless x264 segments (CRF 10)
      │
      ▼  [Job 3: stitch]
  Concatenate segments + mux original audio ──► 3840x2160 HEVC MP4 (final-4k artifact)
```

## Quick Start

1. **Fork this repository** and replace `input/input.mp4` with your source video.
2. Open the **Actions** tab → select **4K Render Farm** → click **Run workflow**.
3. Choose your `shards` (default: `12`) and `fps_target` (default: `48`), then download `final-4k` from the workflow artifacts when complete.

## Workflow Inputs

| Input | Default | Description |
| :--- | :---: | :--- |
| `shards` | `12` | Number of parallel upscale matrix runners |
| `fps_target` | `48` | Target interpolated output frame rate |

## Project Structure

- `.github/workflows/render4k.yml` — 3-stage GitHub Actions pipeline (`prep` → `upscale` matrix → `stitch`)
- `scripts/upscale.py` — Standalone PyTorch CPU `SRVGGNetCompact` tiled x4 frame upscaler (`realesr-general-x4v3`)
- `input/input.mp4` — Source video clip

## License

MIT License — see [LICENSE](LICENSE).
