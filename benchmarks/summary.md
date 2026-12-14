## Reference run

Windows 11 x64, i7-12700H, 16 GB, CPU, Python 3.12.16, Torch 2.9.1+cu128, seed 42. Process high-water RAM includes earlier trials. No GPU benchmark. Single run, timing includes cold starts.

| Method | i2t1 | Train s | Peak MB |
|---|---:|---:|---:|
| random | 0.10076 | 0.000 | 539.0 |
| gru | 0.96977 | 4.439 | 623.0 |
| transformer | 0.95970 | 2.644 | 626.0 |
