Train compact image and language encoders from scratch.

```mermaid
flowchart LR
Pixels --> CNN --> Cosine
Captions --> GRU_or_Transformer --> Cosine
Cosine --> Symmetric_InfoNCE
```

Use `visionalign train --config train.json` with `{"path":"pairs.csv","epochs":10}` (image,caption columns, paths relative to manifest). Use a separate held-out manifest with evaluate. Split by decoded pixel hash with split(prepare(path)) before fitting. For custom tensors pass (NCHW grayscale, caption strings, integer group tensor) to ContrastiveTrainer.fit. Equal group IDs distribute positive mass uniformly in each direction.

**Limitations.** Digits uses 1,400 training and 397 test examples with generated "digit N" captions, all ten labels seen. i2t1 is class-level recall against ten prompts. Reverse retrieval accepts any matching digit. This is neither unseen-class performance nor a natural caption benchmark. Batch latency includes both encoders. History records loss and temperature per epoch.
