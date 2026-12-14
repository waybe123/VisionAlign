# Public interfaces

## resources

`resources()`




## main

`main()`




## digits

`digits(seed=42)`




## prepare

`prepare(path: str)`

Return normalized records with pixel hashes for grouped splits.


## split

`split(records, fraction=0.8)`




## ProjectionHead

`ProjectionHead(in_features: int, out_features: int, bias: bool = True, device=None, dtype=None) -> None`


- `forward(self, x)`

## ImageEncoder

`ImageEncoder(dim=32, residual=False)`


- `forward(self, x)`

## TextEncoder

`TextEncoder(dim=32, kind='gru')`


- `forward(self, t)`

## DualEncoder

`DualEncoder(image_encoder='small_cnn', text_encoder='gru', embedding_dim=32)`


- `tokenize(self, captions, fit=False)`
- `forward(self, x, t)`

## ContrastiveLoss

`ContrastiveLoss(*args, **kwargs) -> None`


- `forward(self, s, groups=None)`

## ContrastiveTrainer

`ContrastiveTrainer(model, device='auto')`


- `fit(self, dataset, epochs=10, freeze=None, accumulate=1, amp=False, resume=False)`

## CrossModalRetriever

`CrossModalRetriever()`




## ZeroShotClassifier

`ZeroShotClassifier()`


- `predict(self, m, x, classes, templates=('{}',), k=1)`

## AlignmentEvaluator

`AlignmentEvaluator()`




## benchmark

`benchmark(seed=42, epochs=15, device='cpu')`




## run

`run(action, path=None, checkpoint='model.safetensors', epochs=10, query='', classes=None, output='vectors.npy', k=3)`


