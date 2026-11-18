"""Fine-tunes NAFNet to restore damaged eye crops while keeping identity.

Pairs come from clear RAVDESS and MEAD crops of training people: the target is the clear
crop with a lighting change, the input is the same crop with synthetic video damage
(training/degrade.py). The loss is L1 to the target plus an identity term: one minus the
cosine between the frozen ARGUS embedder's embeddings of the restored crop and the target.

Validation uses fixed damaged copies of validation people's crops and reports matching
with the restorer off (damaged), on (restored), and on the clear targets. Epoch 0 is the
GoPro weights before fine-tuning. The best epoch is chosen on restored Rank-1, then EER.

Example (Kaggle): python -m training.train_restorer --out /kaggle/working/restore_run1
Smoke test:       python -m training.train_restorer --out outputs/restore/smoke --epochs 1 \
                      --max-train 64 --max-val 64 --batch-size 4 --workers 0
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from models.encoder import Encoder, pick_device
from models.nafnet import GOPRO_WIDTH32, NAFNet
from models.preprocess import MEAN, STD
from pipeline.config import captures_dir, load_config, resolve_path
from training.data import load_captures, locate_data
from training.degrade import fit, make_pair
from training.evaluate import evaluate

KAGGLE_INPUT = Path("/kaggle/input")


def to_tensor(bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(rgb.transpose(2, 0, 1).copy())


def to_bgr(t: torch.Tensor) -> np.ndarray:
    rgb = (t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def pick_profile(rng: np.random.Generator, weights: dict) -> str:
    names = list(weights)
    p = np.array([weights[n] for n in names], dtype=float)
    return names[int(rng.choice(len(names), p=p / p.sum()))]


class PairDataset(Dataset):
    """Damaged input and target for each clear crop, drawn fresh every epoch."""

    def __init__(self, paths: list[str], cfg: dict):
        self.paths, self.cfg = paths, cfg
        self.size = cfg["data"]["size"]
        self.epoch = 0

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        rng = np.random.default_rng([i, self.epoch, torch.initial_seed() % 2**32])
        clean = fit(cv2.imread(self.paths[i]), self.size)
        damaged, target = make_pair(clean, self.cfg, pick_profile(rng, self.cfg["train"]["profiles"]), rng)
        return to_tensor(damaged), to_tensor(target)


def fixed_pairs(paths: list[str], cfg: dict) -> tuple[list, list]:
    """Validation pairs with damage fixed by index, the same every epoch and every run."""
    size, seed = cfg["data"]["size"], cfg["train"]["val_seed"]
    inputs, targets = [], []
    for i, p in enumerate(paths):
        rng = np.random.default_rng([seed, i])
        damaged, target = make_pair(fit(cv2.imread(p), size), cfg,
                                    pick_profile(rng, cfg["train"]["profiles"]), rng)
        inputs.append(damaged)
        targets.append(target)
    return inputs, targets


def find_file(root: Path, name: str) -> Path:
    found = next(root.rglob(name), None)
    if found is None:
        raise SystemExit(f"{name} not found under {root}")
    return found


def locate_inputs(args, cfg) -> tuple[Path, Path, Path]:
    """Capture folder, NAFNet starting weights, and embedder, on Kaggle or on the server."""
    on_kaggle = KAGGLE_INPUT.exists()
    data_root = Path(args.data) if args.data else (KAGGLE_INPUT if on_kaggle else captures_dir(load_config("datasets")))
    data_dir = locate_data(data_root, Path(args.work))
    if on_kaggle:
        init = find_file(KAGGLE_INPUT, Path(cfg["model"]["init"]).name)
        embedder = find_file(KAGGLE_INPUT, "embedder.pt")
    else:
        init = resolve_path(cfg["model"]["init"])
        embedder = (resolve_path(load_config("live")["model_dir"]) / "embedder.pt").resolve()
    return data_dir, init, embedder


def embed(embedder, x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return embedder((x - mean) / std)


@torch.no_grad()
def embed_all(embedder, imgs, device, mean, std, batch: int) -> np.ndarray:
    out = []
    for i in range(0, len(imgs), batch):
        x = torch.stack([to_tensor(c) for c in imgs[i:i + batch]]).to(device)
        out.append(embed(embedder, x, mean, std).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def restore_all(net, imgs, device, batch: int) -> tuple[list, float]:
    net.eval()
    out, start = [], time.perf_counter()
    for i in range(0, len(imgs), batch):
        x = torch.stack([to_tensor(c) for c in imgs[i:i + batch]]).to(device)
        out += [to_bgr(t) for t in net(x)]
    if device.type == "cuda":
        torch.cuda.synchronize()
    return out, (time.perf_counter() - start) * 1000 / max(len(imgs), 1)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def validate(net, embedder, val_in, val_t, clear_emb, df_val, device, mean, std, batch) -> tuple[dict, list]:
    restored, ms = restore_all(net, val_in, device, batch)
    metrics = {"ms_per_crop": round(ms, 2)}
    for name, imgs in (("damaged", val_in), ("restored", restored)):
        metrics[f"psnr_{name}"] = float(np.mean([psnr(a, b) for a, b in zip(imgs, val_t)]))
        emb = embed_all(embedder, imgs, device, mean, std, batch)
        metrics[f"identity_{name}"] = float(np.mean(np.sum(emb * clear_emb, axis=1)))
        m = evaluate(df_val, emb, ranks=(1, 5))["all"]
        metrics[f"rank1_{name}"], metrics[f"eer_{name}"] = m.get("rank1"), m.get("eer")
    m = evaluate(df_val, clear_emb, ranks=(1, 5))["all"]
    metrics["rank1_clear"], metrics["eer_clear"] = m.get("rank1"), m.get("eer")
    return metrics, restored


def selection_key(m: dict) -> tuple:
    return (m.get("rank1_restored") or 0.0, -(m.get("eer_restored") if m.get("eer_restored") is not None else 1.0))


def save_sheet(path: Path, val_in, restored, val_t, cols: int):
    idx = np.linspace(0, len(val_in) - 1, min(cols, len(val_in))).astype(int)
    size = val_in[0].shape[1]
    gap = np.full((6, size * len(idx), 3), 255, np.uint8)
    rows = [np.hstack([imgs[i] for i in idx]) for imgs in (val_in, restored, val_t)]
    cv2.imwrite(str(path), np.vstack([rows[0], gap, rows[1], gap, rows[2]]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--data", help="capture dataset root (default: /kaggle/input, else datasets.yaml)")
    parser.add_argument("--work", default="/tmp/argus_restore")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-train", type=int, help="limit training crops, for a quick test")
    parser.add_argument("--max-val", type=int, help="limit validation crops, for a quick test")
    parser.add_argument("--batch-size", type=int, help="override restore.yaml, for a quick test on CPU")
    parser.add_argument("--workers", type=int, help="override restore.yaml data loader workers")
    args = parser.parse_args()

    cfg = load_config("restore")
    tcfg, size = cfg["train"], cfg["data"]["size"]
    epochs = args.epochs if args.epochs is not None else tcfg["epochs"]
    batch = args.batch_size or tcfg["batch_size"]
    workers = args.workers if args.workers is not None else tcfg["num_workers"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(tcfg["val_seed"])

    data_dir, init_path, embedder_path = locate_inputs(args, cfg)
    df = load_captures(data_dir, cfg["data"]["datasets"])
    df = df[df["grade"].isin(cfg["data"]["target_grades"])]
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    if args.max_train:
        train_df = train_df.sample(min(args.max_train, len(train_df)), random_state=0)
    if args.max_val:
        val_df = val_df.sample(min(args.max_val, len(val_df)), random_state=0)
    val_df = val_df.reset_index(drop=True)
    print(f"Data: {data_dir}\nTrain crops: {len(train_df)}  val crops: {len(val_df)}  batch: {batch}")
    print(f"Start: {init_path}\nEmbedder: {embedder_path}")

    device = pick_device()
    encoder = Encoder.from_checkpoint(embedder_path, str(device))
    if encoder.settings.get("input_size") != size:
        raise SystemExit(f"Embedder input size {encoder.settings.get('input_size')} differs from restore size {size}")
    embedder = encoder.model.eval()
    for p in embedder.parameters():
        p.requires_grad_(False)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    net = NAFNet(**GOPRO_WIDTH32)
    start = torch.load(init_path, map_location="cpu", weights_only=True)
    net.load_state_dict(start.get("params", start), strict=True)
    net.to(device)

    val_in, val_t = fixed_pairs(val_df["image_path"].tolist(), cfg)
    clear_emb = embed_all(embedder, val_t, device, mean, std, batch)

    metrics, restored = validate(net, embedder, val_in, val_t, clear_emb, val_df, device, mean, std, batch)
    history = [{"epoch": 0, **metrics}]
    save_sheet(out / "val_sheet_epoch0.png", val_in, restored, val_t, tcfg["sheet_columns"])
    print("epoch 0 (GoPro, before fine-tuning):", json.dumps(metrics))
    best, best_key, best_epoch, stale = metrics, selection_key(metrics), 0, 0

    dataset = PairDataset(train_df["image_path"].tolist(), cfg)
    loader = DataLoader(dataset, batch_size=batch, shuffle=True, num_workers=workers,
                        drop_last=len(dataset) > batch, pin_memory=device.type == "cuda")
    opt = torch.optim.AdamW(net.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"], betas=(0.9, 0.9))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(loader)), eta_min=1e-7)
    settings = {"arch": GOPRO_WIDTH32, "size": size, "profiles": tcfg["profiles"],
                "identity_weight": tcfg["identity_weight"], "start": init_path.name}

    for epoch in range(1, epochs + 1):
        net.train()
        dataset.epoch = epoch
        t0, l1_sum, id_sum, steps = time.perf_counter(), 0.0, 0.0, 0
        for x, t in loader:
            x, t = x.to(device, non_blocking=True), t.to(device, non_blocking=True)
            y = net(x)
            l1 = F.l1_loss(y, t)
            with torch.no_grad():
                e_t = embed(embedder, t, mean, std)
            identity = (1 - (embed(embedder, y, mean, std) * e_t).sum(dim=1)).mean()
            loss = l1 + tcfg["identity_weight"] * identity
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), tcfg["grad_clip"])
            opt.step()
            sched.step()
            l1_sum, id_sum, steps = l1_sum + l1.item(), id_sum + identity.item(), steps + 1

        metrics, restored = validate(net, embedder, val_in, val_t, clear_emb, val_df, device, mean, std, batch)
        row = {"epoch": epoch, "train_l1": l1_sum / max(steps, 1), "train_identity": id_sum / max(steps, 1),
               "seconds": round(time.perf_counter() - t0, 1), **metrics}
        history.append(row)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        print(f"epoch {epoch}:", json.dumps(row))

        if selection_key(metrics) > best_key:
            best, best_key, best_epoch, stale = metrics, selection_key(metrics), epoch, 0
            torch.save({"params": net.state_dict(), "settings": settings, "epoch": epoch, "metrics": metrics},
                       out / "restorer.pt")
            save_sheet(out / "val_sheet_best.png", val_in, restored, val_t, tcfg["sheet_columns"])
        else:
            stale += 1
            if stale >= tcfg["patience"]:
                print(f"Stopping: no better val Rank-1 for {stale} epochs")
                break

    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    summary = {"best_epoch": best_epoch, "epoch0": history[0], "best": best,
               "train_crops": len(train_df), "val_crops": len(val_df), "batch": batch, "settings": settings,
               "data": str(data_dir), "embedder": str(embedder_path)}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, default=str))
    if best_epoch == 0:
        print("No epoch beat the GoPro weights on val Rank-1; restorer.pt was not written")
    print(f"Best epoch {best_epoch}: " + json.dumps(best))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()