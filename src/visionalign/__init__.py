import argparse
import json
import logging
import time
from pathlib import Path

import psutil
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn


def resources():
    info = psutil.Process().memory_info()
    return {
        "peak_ram_mb": round(getattr(info, "peak_wset", info.rss) / 1e6, 2),
        "cuda_peak_mb": round(torch.cuda.max_memory_allocated() / 1e6, 2)
        if torch.cuda.is_initialized()
        else None,
    }


def main():
    parser = argparse.ArgumentParser(prog="visionalign")
    parser.add_argument("--version", action="version", version="1.0.0")
    parser.add_argument("command", choices=commands)
    parser.add_argument("--config", type=Path, help="JSON keyword arguments")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    print(
        json.dumps(
            commands[args.command](
                **(json.loads(args.config.read_text()) if args.config else {})
            ),
            default=str,
            indent=2,
        )
    )


def digits(seed=42):
    import numpy as np

    a = torch.tensor(
        np.loadtxt(Path(__file__).with_name("digits.csv.gz"), delimiter=","),
        dtype=torch.float32,
    )
    a = a[torch.randperm(len(a), generator=torch.Generator().manual_seed(seed))]
    return a[:, :64].reshape(-1, 1, 8, 8) / 16, a[:, 64].long()


import csv
import functools
import hashlib
import operator

import numpy as np
from PIL import Image


def prepare(path: str):
    """Return normalized records with pixel hashes for grouped splits."""
    path = Path(path)
    if path.is_dir():
        rows = [
            {"image": str(f.resolve()), "caption": f.stem}
            for f in path.glob("*")
            if f.is_file() and f.suffix.lower() in Image.registered_extensions()
        ]
    else:
        with path.open(encoding="utf8") as f:
            rows = (
                list(csv.DictReader(f))
                if path.suffix == ".csv"
                else [json.loads(l) for l in f]
            )
    records = {}
    for row in rows:
        file = path.parent / row["image"]
        with Image.open(file) as im:
            key = hashlib.sha256(
                im.convert("RGB").tobytes() + str(im.size).encode()
            ).hexdigest()
        for c in row.get("captions", [row.get("caption")]):
            caption = " ".join(c.lower().split())
            if not caption:
                raise ValueError("Empty caption")
            records[key, caption] = (str(file), caption, key)
    return list(records.values())


def split(records, fraction=0.8):
    keys = sorted({r[2] for r in records})
    train = set(keys[: int(len(keys) * fraction)])
    return tuple([r for r in records if (r[2] in train) == b] for b in [True, False])


class ProjectionHead(nn.Linear):
    def forward(self, x):
        return F.normalize(super().forward(x), dim=-1)


class ImageEncoder(nn.Module):
    def __init__(self, dim=32, residual=False):
        super().__init__()
        self.start = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.block = nn.Sequential(
            nn.Conv2d(24, 24, 3, padding=1), nn.ReLU(), nn.Conv2d(24, 24, 3, padding=1)
        )
        self.residual = residual
        self.head = ProjectionHead(24, dim)

    def forward(self, x):
        h = self.start(x)
        return self.head(
            F.relu(self.block(h) + (h if self.residual else 0)).mean((2, 3))
        )


class TextEncoder(nn.Module):
    def __init__(self, dim=32, kind="gru"):
        super().__init__()
        self.token = nn.Embedding(4096, 32, padding_idx=0)
        self.position = nn.Embedding(64, 32)
        self.seq = {
            "gru": lambda: nn.GRU(32, 32, batch_first=True),
            "transformer": lambda: nn.TransformerEncoderLayer(
                32, 4, 64, batch_first=True
            ),
            "mean": nn.Identity,
        }[kind]()
        self.head = ProjectionHead(32, dim)

    def forward(self, t):
        mask = t != 0
        x = self.token(t) + self.position(torch.arange(t.size(1), device=t.device))
        if isinstance(self.seq, nn.GRU):
            x = self.seq(x)[0]
        elif isinstance(self.seq, nn.TransformerEncoderLayer):
            x = self.seq(x, src_key_padding_mask=~mask)
        return self.head(
            (x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        )


class DualEncoder(nn.Module):
    def __init__(self, image_encoder="small_cnn", text_encoder="gru", embedding_dim=32):
        super().__init__()
        self.image = ImageEncoder(embedding_dim, image_encoder == "resnet")
        self.text = TextEncoder(embedding_dim, text_encoder)
        self.scale = nn.Parameter(torch.tensor(2.66))
        self.vocab = {}

    def tokenize(self, captions, fit=False):
        words = [s.lower().split()[:64] for s in captions]
        if fit:
            self.vocab = {
                w: i + 2
                for i, w in enumerate(
                    sorted(set(functools.reduce(operator.iadd, words, [])))[:4094]
                )
            }
        return nn.utils.rnn.pad_sequence(
            [torch.tensor([self.vocab.get(w, 1) for w in row] or [1]) for row in words],
            batch_first=True,
        ).to(self.scale.device)

    def forward(self, x, t):
        return self.image(x) @ self.text(t).T * self.scale.clamp(max=4.6).exp()


class ContrastiveLoss(nn.Module):
    def forward(self, s, groups=None):
        if s.ndim != 2 or s.size(0) != s.size(1) or not torch.isfinite(s).all():
            raise ValueError("Expected finite square logits")
        g = torch.arange(len(s), device=s.device) if groups is None else groups
        pos = (g[:, None] == g).float()
        target = pos / pos.sum(1, keepdim=True)
        return (F.cross_entropy(s, target) + F.cross_entropy(s.T, target)) / 2


class ContrastiveTrainer:
    def __init__(self, model, device="auto"):
        self.model = model.to(
            ("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto"
            else device
        )

    def fit(
        self, dataset, epochs=10, freeze=None, accumulate=1, amp=False, resume=False
    ):
        x, c, g = dataset
        m = self.model.train()
        if freeze:
            getattr(m, freeze).requires_grad_(False)
        t = m.tokenize(c, not resume)
        x, g = x.to(t.device), g.to(t.device)
        opt = torch.optim.AdamW(m.parameters(), lr=0.004)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        history = []
        for _ in range(epochs):
            batches = torch.randperm(len(x)).split(64)
            losses = []
            for j, b in enumerate(batches):
                with torch.autocast(t.device.type, enabled=amp, dtype=torch.bfloat16):
                    loss = ContrastiveLoss()(m(x[b], t[b]).float(), g[b])
                (loss / min(accumulate, len(batches) - j + j % accumulate)).backward()
                if (j + 1) % accumulate == 0 or j + 1 == len(batches):
                    opt.step()
                    opt.zero_grad()
                losses.append(loss.item())
            schedule.step()
            history.append([np.mean(losses), float(m.scale.detach().neg().exp())])
        return history


class CrossModalRetriever:
    @staticmethod
    def search(query, index, k=5):
        return (query @ index.T).topk(min(len(index), k))


class ZeroShotClassifier:
    @torch.no_grad()
    def predict(self, m, x, classes, templates=("{}",), k=1):
        m.eval()
        vectors = F.normalize(
            torch.stack(
                [m.text(m.tokenize([t.format(c) for c in classes])) for t in templates]
            ).mean(0)
        )
        return CrossModalRetriever.search(m.image(x), vectors, k).indices


class AlignmentEvaluator:
    @staticmethod
    def evaluate(a, b, y, z):
        s = a @ b.T
        pos = y[:, None] == z
        sv = torch.linalg.svdvals(a - a.mean(0))
        p = sv / sv.sum().clamp(min=1e-8)
        out = {
            "positive": s[pos].mean().item(),
            "negative": s[~pos].mean().item(),
            "norm": a.norm(dim=1).mean().item(),
            "variance": a.var(0).mean().item(),
            "effective_rank": (-torch.special.xlogy(p, p).sum()).exp().item(),
        }
        for name, q, r in [("i2t", s, pos), ("t2i", s.T, pos.T)]:
            ranks = (
                r.gather(1, q.argsort(descending=True)).float().argmax(1).float() + 1
            )
            out.update(
                {name + str(k): (ranks <= k).float().mean().item() for k in (1, 5, 10)}
            )
            out[name + "_mrr"] = ranks.reciprocal().mean().item()
            out[name + "_median"] = ranks.quantile(0.5).item()
        return out


def benchmark(seed=42, epochs=15, device="cpu"):
    x, y = digits(seed)
    rows = []
    for kind in ["random", "gru", "transformer"]:
        torch.manual_seed(seed)
        m = DualEncoder(text_encoder="gru" if kind == "random" else kind).to(device)
        c = ["digit " + str(i) for i in y[:1400].tolist()]
        m.tokenize(c, True)
        start = time.perf_counter()
        h = (
            []
            if kind == "random"
            else ContrastiveTrainer(m, device).fit((x[:1400], c, y[:1400]), epochs)
        )
        duration = time.perf_counter() - start
        m.eval()
        with torch.no_grad():
            t = time.perf_counter()
            a = m.image(x[1400:].to(device)).cpu()
            b = m.text(m.tokenize(["digit " + str(i) for i in range(10)])).cpu()
            dt = time.perf_counter() - t
            rows.append(
                dict(
                    model=kind,
                    seconds=duration,
                    batch_ms=dt * 1000,
                    images_s=len(a) / dt,
                    history=h,
                    **AlignmentEvaluator.evaluate(a, b, y[1400:], torch.arange(10)),
                    **resources(),
                )
            )
    return rows


def run(
    action,
    path=None,
    checkpoint="model.safetensors",
    epochs=10,
    query="",
    classes=None,
    output="vectors.npy",
    k=3,
):
    records = prepare(path)
    x = torch.stack(
        [
            torch.tensor(
                np.array(Image.open(f).convert("L").resize((32, 32))),
                dtype=torch.float32,
            )
            / 255
            for f, _, _ in records
        ]
    )[:, None]
    c = [r[1] for r in records]
    g = torch.tensor([sorted({r[2] for r in records}).index(r[2]) for r in records])
    m = DualEncoder()
    if action != "train":
        m.load_state_dict(load_file(checkpoint))
        m.vocab = json.loads(Path(checkpoint + ".json").read_text())
    if action in ("train", "resume"):
        h = ContrastiveTrainer(m, "cpu").fit(
            (x, c, g), epochs, resume=action == "resume"
        )
        save_file(m.state_dict(), checkpoint)
        Path(checkpoint + ".json").write_text(json.dumps(m.vocab))
        return h
    m.eval()
    with torch.no_grad():
        a, b = m.image(x), m.text(m.tokenize(c))
        if action == "classify":
            return ZeroShotClassifier().predict(m, x, classes, k=k).tolist()
        if action == "retrieve":
            return CrossModalRetriever.search(
                m.text(m.tokenize([query])), a, k
            ).indices.tolist()
        if action == "embed":
            np.save(output, torch.stack([a, b]).numpy())
            return output
        return AlignmentEvaluator.evaluate(a, b, g, g)


from functools import partial

commands = dict(
    prepare=prepare,
    benchmark=benchmark,
    **{
        a: partial(run, a)
        for a in ["train", "resume", "embed", "retrieve", "classify", "evaluate"]
    },
)
