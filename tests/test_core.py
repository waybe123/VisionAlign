from visionalign import *


def test_loss():
    assert torch.allclose(
        ContrastiveLoss()(torch.eye(2)), torch.log1p(torch.exp(torch.tensor(-1.0)))
    )
    assert torch.allclose(
        ContrastiveLoss()(torch.eye(2), torch.zeros(2)), torch.tensor(0.8132617)
    )


def test_train():
    for d in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        m = DualEncoder().to(d)
        x, y = digits()
        before = [v.clone() for v in [m.image.head.weight, m.text.head.weight]]
        ContrastiveTrainer(m, d).fit(
            (x[:64], [str(i) for i in y[:64].tolist()], y[:64]), 1
        )
        for a, b in zip(before, [m.image.head.weight, m.text.head.weight]):
            assert not torch.equal(a, b)
        assert m.tokenize(["unknown"]).item() == 1
        assert torch.allclose(m.image(x[:2].to(d)).norm(dim=1), torch.ones(2, device=d))
        assert ZeroShotClassifier().predict(m, x[:2].to(d), ["1", "2"]).shape == (2, 1)


def test_io(tmp_path):
    for i in range(3):
        Image.new("L", (8, 8), i * 80).save(tmp_path / f"{i}.png")
    a, b = split(prepare(tmp_path))
    assert not {r[2] for r in a} & {r[2] for r in b}
    kwargs = {"path": tmp_path, "checkpoint": str(tmp_path / "m"), "epochs": 1}
    run("train", **kwargs)
    assert run("retrieve", **kwargs) == run("retrieve", **kwargs)
    run("resume", **kwargs)
    assert CrossModalRetriever.search(
        torch.eye(2), torch.eye(2), 1
    ).indices.tolist() == [[0], [1]]
