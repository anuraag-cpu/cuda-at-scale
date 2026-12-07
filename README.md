# CUDA at Scale — Batch Image Processing with NPP and Custom Kernels

Course project for **CUDA at Scale for the Enterprise**. The program processes a
large collection of images entirely on the GPU, combining a **CUDA NPP library
call** with **two hand-written CUDA kernels**, and reports per-image and
aggregate timing.

## Quick start

```bash
make                 # build  -> bin/cudaBatchProcess
./run.sh             # prepare data if needed, process the batch, write data/run_log.txt
```

`run.sh` generates a 400-image dataset automatically if `data/input/` is empty,
so the pipeline always has a batch to run.

## What runs on the GPU

Each image flows through three GPU stages; the host only reads and writes files.

| Stage | Operation | Implementation |
|---|---|---|
| 1 | 5×5 box (mean) filter, replicated border | `nppiFilterBoxBorder_8u_C1R` — **NPP library** |
| 2 | Sobel gradient magnitude, clamped border | `sobelMagnitudeKernel` — **custom CUDA kernel** |
| 3 | Gamma correction (contrast shaping) | `gammaCorrectKernel` — **custom CUDA kernel** |

Device memory is allocated with `nppiMalloc_8u_C1` so every buffer is pitch
aligned, and transfers use `cudaMemcpy2D`. Timing is measured with CUDA events
around the full per-image GPU section (upload, three stages, download).

## Data

The batch requirement is met in either of two ways:

```bash
# hundreds of small images (default: 400 x 128x128)
python3 tools/prepare_data.py --synth 400 --out data/input --size 128

# tens of large images (e.g. 24 x 2048x2048)
python3 tools/prepare_data.py --synth 24 --out data/input --size 2048

# or convert any real dataset you have (SIPI, MNIST, Creative Commons, lab samples)
python3 tools/prepare_data.py --from /path/to/images --out data/input --max-dim 2048
```

`--from` walks a directory tree, converts jpg/png/bmp/tif/gif to 8-bit grayscale
PGM, and optionally downscales. Image I/O in the C++ code is a small
self-contained PGM reader/writer, so the project builds with **nothing but the
CUDA toolkit** — no FreeImage, no OpenCV.

## Usage

```
./bin/cudaBatchProcess [options]
  --input  <dir>   directory of 8-bit .pgm images   (default data/input)
  --output <dir>   directory for processed results   (default data/output)
  --mask   <n>     NPP box filter size, odd          (default 5)
  --gamma  <f>     gamma exponent for custom kernel   (default 0.75)
  --limit  <n>     process at most n images, 0 = all  (default 0)
  --keep-blur      also write the NPP box-filtered intermediate
```

For every input `foo.pgm` the program writes `foo_edges.pgm` (and `foo_blur.pgm`
with `--keep-blur`) into the output directory.

## Output and proof of execution

`run.sh` tees the full console output to `data/run_log.txt`, which contains the
GPU name, CUDA runtime and NPP versions, one line per image with its dimensions
and GPU time, and a summary with total pixels, total GPU time, mean time per
image and throughput in MPix/s. That log plus a handful of before/after images in
`data/output/` is the execution evidence committed to this repository.

## Layout

```
.
├── bin/                     built executable
├── data/
│   ├── input/               input images (.pgm)
│   ├── output/              processed results
│   └── run_log.txt          execution log (proof of run)
├── docs/PROOF.md            what evidence to capture
├── src/
│   ├── main.cu              pipeline, NPP call, custom kernels, timing
│   └── pgm.h                dependency-free PGM reader/writer
├── tools/prepare_data.py    dataset generator / converter
├── INSTALL
├── Makefile
├── run.sh
└── SUBMISSION.md            short project description
```

## Build notes

Tested against the CUDA toolkit with NPP (`-lnppif`, `-lnppisu`, `-lnppc`, …).
If CUDA lives somewhere unusual: `make CUDA_PATH=/opt/cuda`. If an older `nvcc`
rejects the architecture list: `make GENCODE=`.
