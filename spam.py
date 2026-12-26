"""Command line interface for training and classifying SMS messages."""
import argparse
import json
import random
from pathlib import Path
from zipfile import ZipFile

import requests
import tiktoken
import torch
from torch.utils.data import DataLoader
from model import SMSModel, enable_lora

DATA = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
WEIGHTS = "https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors?download=true"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CACHE = Path("cache")
LIMIT = 128


def fetch(url, name):
    CACHE.mkdir(exist_ok=True)
    dest = CACHE / name
    if not dest.exists():
        print("Downloading", name)
        temp = dest.with_suffix(".part")
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            with temp.open("wb") as out:
                for chunk in response.iter_content(1024 * 512):
                    out.write(chunk)
        temp.replace(dest)
    return dest


def splits(path):
    with ZipFile(path) as archive:
        lines = archive.read("SMSSpamCollection").decode("utf-8").splitlines()
    unique = {}
    for line in lines:
        if line.strip():
            label, text = line.split("\t", 1)
            unique.setdefault(text.strip(), {"ham": 0, "spam": 1}[label])
    rng = random.Random(123)
    groups = [[(text, label) for text, label in unique.items() if label == y]
              for y in range(2)]
    size = min(map(len, groups))
    train, valid, test = [], [], []
    for group in groups:
        rng.shuffle(group)
        train.extend(group[:int(size * .7)])
        valid.extend(group[int(size * .7):int(size * .8)])
        test.extend(group[int(size * .8):size])
    return train, valid, test


def batch(rows):
    enc = tiktoken.get_encoding("gpt2")
    sequences = [torch.tensor(enc.encode_ordinary(text)[:LIMIT], dtype=torch.long)
                 for text, _ in rows]
    lengths = torch.tensor([len(s) for s in sequences])
    if lengths.min() == 0:
        raise ValueError("Empty SMS")
    ids = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=50256)
    labels = torch.tensor([label for _, label in rows])
    return ids.to(DEVICE), lengths.to(DEVICE), labels.to(DEVICE)


def metrics(counts):
    tn, fp, fn, tp = counts
    return dict(accuracy=(tn + tp) / sum(counts), precision=tp / max(1, tp + fp),
                recall=tp / max(1, tp + fn), f1=2 * tp / max(1, 2 * tp + fp + fn),
                false_positives=fp, false_negatives=fn, examples=sum(counts))


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    counts = torch.zeros(4, dtype=torch.long)
    for x, lengths, y in loader:
        predicted = model(x, lengths).argmax(1)
        counts += torch.bincount((2 * y + predicted).cpu(), minlength=4)
    return metrics(counts.tolist())


def train(model, epochs, loaders, folder, method, smoke):
    train_set, valid, test = loaders
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "classifier.safetensors"
    from safetensors.torch import save_model, load_model
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=5e-5, weight_decay=0.1)
    history = []
    best = -1
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0
        for x, lengths, y in train_set:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x, lengths), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        scores = evaluate(model, valid)
        row = dict(epoch=epoch, train_loss=total / len(train_set.dataset), validation=scores)
        history.append(row)
        print(row, flush=True)
        if scores["f1"] > best:
            best, selected = scores["f1"], epoch
            save_model(model, str(checkpoint))
    load_model(model, str(checkpoint))
    report = dict(method=method, smoke=smoke, rank=(4 if smoke else 36) if method=="lora" else None,
                  batch_size=train_set.batch_size, learning_rate=5e-5, seed=123, trainable_parameters=sum(p.numel() for p in params),
                  selected_epoch=selected, history=history, test=evaluate(model, test))
    (folder / "metrics.json").write_text(json.dumps(report, indent=2))
    print("Test:", report["test"])
    return report


def build(method, smoke=False, pretrained=False):
    torch.manual_seed(123)
    model = SMSModel(width=32, heads=2, depth=2) if smoke else SMSModel()
    if pretrained:
        model.load_gpt2(fetch(WEIGHTS, "model.safetensors"))
    if method == "lora":
        enable_lora(model, rank=4 if smoke else 36, alpha=8 if smoke else 72)
    return model


def experiment(method, sets, args, root, smoke):
    model = build(method, smoke, pretrained=not smoke)
    print(method, "trainable parameters:", sum(p.numel() for p in model.parameters()
                                             if p.requires_grad), flush=True)
    # A dedicated generator makes batch order independent of adapter initialization.
    loaders = [DataLoader(rows, batch_size=args.batch_size, shuffle=i == 0,
                          generator=torch.Generator().manual_seed(123), collate_fn=batch)
               for i, rows in enumerate(sets)]
    return train(model.to(DEVICE), 1 if smoke else args.epochs, loaders,
                 root / method, method, smoke)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "smoke", "train", "predict", "count", "compare"])
    parser.add_argument("text", nargs="?")
    parser.add_argument("--method", choices=["baseline", "lora"], default="baseline")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("Epochs and batch size must be positive")
    if args.action == "count":
        with torch.device("meta"):
            for method in ("baseline", "lora"):
                net = build(method)
                print(method, sum(p.numel() for p in net.parameters() if p.requires_grad))
        return
    if args.action == "predict":
        if not args.text or not args.text.strip():
            parser.error("Provide a quoted SMS message")
        from safetensors.torch import load_model
        path = Path("run") / args.method / "classifier.safetensors"
        if not path.exists():
            parser.error(f"Run python spam.py train --method {args.method} first")
        model = build(args.method)
        load_model(model, str(path))
        model.to(DEVICE).eval()
        x, lengths, _ = batch([(args.text.strip(), 0)])
        with torch.no_grad():
            print(["ham", "spam"][model(x, lengths).argmax(1).item()])
        return
    sets = splits(fetch(DATA, "sms.zip"))
    print("Train, validation, test:", [len(rows) for rows in sets])
    if args.action == "prepare":
        return
    smoke = args.action == "smoke"
    root = Path("smoke-run" if smoke else "run")
    if smoke:
        print("Tiny random models for testing only. Do not report these scores.")
        sets = [rows[:4] + rows[-4:] for rows in sets]
    if args.action == "train":
        experiment(args.method, sets, args, root, False)
        return
    reports = {m: experiment(m, sets, args, root, smoke) for m in ("baseline", "lora")}
    delta = reports["lora"]["test"]["accuracy"] - reports["baseline"]["test"]["accuracy"]
    reports["accuracy_change_percentage_points"] = round(100 * delta, 4)
    (root / "comparison.json").write_text(json.dumps(reports, indent=2))
    print("LoRA accuracy change (percentage points):", round(100 * delta, 4))


if __name__ == "__main__":
    main()
