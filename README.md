![Mark](docs/logo.svg)
# VisionAlign

Train compact image and language encoders from scratch.

```mermaid
flowchart LR
Pixels --> CNN --> Cosine
Captions --> GRU_or_Transformer --> Cosine
Cosine --> Symmetric_InfoNCE
```

Use `visionalign train --config train.json` with `{"path":"pairs.csv","epochs":10}` (image,caption columns, paths relative to manifest). Use a separate held-out manifest with evaluate. Split by decoded pixel hash with split(prepare(path)) before fitting. For custom tensors pass (NCHW grayscale, caption strings, integer group tensor) to ContrastiveTrainer.fit. Equal group IDs distribute positive mass uniformly in each direction.

**Limitations.** Digits uses 1,400 training and 397 test examples with generated "digit N" captions, all ten labels seen. i2t1 is class-level recall against ten prompts. Reverse retrieval accepts any matching digit. This is neither unseen-class performance nor a natural caption benchmark. Batch latency includes both encoders. History records loss and temperature per epoch.


## Install and reproduce

Python 3.12.16 tested. Install a matching PyTorch build first for CUDA.

```sh
pip install git+https://github.com/waybe123/VisionAlign.git@v1.0.0
visionalign --version
visionalign benchmark
```

```python
from visionalign import benchmark

if __name__ == "__main__":
    print(benchmark(seed=42))
```

CLI commands take keyword arguments via `--config path.json`. See [API](docs/API.md), [data](docs/DATA.md) and [development notes](DEVELOPMENT_STATUS.md).

## Reference run

Windows 11 x64, i7-12700H, 16 GB, CPU, Python 3.12.16, Torch 2.9.1+cu128, seed 42. Process high-water RAM includes earlier trials. No GPU benchmark. Single run, timing includes cold starts.

| Method | i2t1 | Train s | Peak MB |
|---|---:|---:|---:|
| random | 0.10076 | 0.000 | 539.0 |
| gru | 0.96977 | 4.439 | 623.0 |
| transformer | 0.95970 | 2.644 | 626.0 |


![Comparison](benchmarks/comparison.png)

Local pytest result with statement coverage

```
TOTAL                           201     51    75%
3 passed in 6.57s
```
