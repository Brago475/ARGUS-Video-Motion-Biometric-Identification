"""Trains the eye embedder with ArcFace and evaluates video-to-video matching.

Example: python -m training.train --out /kaggle/working/run_none
--epochs 0 evaluates the ImageNet backbone without training, as a control.
--input picks the model input: eye (eye crop), iris_masked (iris only), or iris_map
(unwrapped iris ring). Iris inputs default to the iris datasets in train.yaml.
--iris-filter trains the eye input on exactly the captures the iris runs use, for a
fair comparison. The best epoch is chosen on validation Rank-1, with lower EER breaking ties.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.embedder import ArcFaceHead, EyeEmbedder
from models.encoder import Encoder, pick_device
from pipeline.config import load_config
from training.data import CropDataset, TrainTransform, load_captures, locate_data
from training.evaluate import embed_captures, evaluate, format_results


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def model_settings(cfg: dict) -> dict:
    m = cfg["model"]
    return {"embedding_dim": m["embedding_dim"], "input_size": m["input_size"],
            "enhance": m["enhance"], "mild": m["mild"], "input": cfg["data"]["input"]}


def run_eval(model, settings, df, device, cfg) -> dict:
    model.eval()
    encoder = Encoder.from_model(model, settings, device, cfg["eval"]["batch_size"])
    emb = embed_captures(encoder, df["image_path"].tolist())
    return evaluate(df.reset_index(drop=True), emb, cfg["eval"]["ranks"])


def selection_key(metrics: dict) -> tuple:
    """Higher is better: Rank-1 first, then lower EER."""
    rank1 = metrics.get("rank1") or 0.0
    eer = metrics.get("eer")
    return (rank1, -(eer if eer is not None else 1.0))


def split_summary(df: pd.DataFrame) -> str:
    table = df.groupby(["dataset", "split"]).agg(subjects=("subject_id", "nunique"),
                                                 captures=("path", "size"))
    return table.to_string()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="/kaggle/input", help="folder that contains the capture dataset")
    parser.add_argument("--work", default="/kaggle/temp/argus-data", help="where zip uploads are extracted")
    parser.add_argument("--out", required=True)
    parser.add_argument("--enhance", choices=["none", "mild"])
    parser.add_argument("--epochs", type=int, help="0 evaluates the untrained backbone")
    parser.add_argument("--input", choices=["eye", "iris_masked", "iris_map"])
    parser.add_argument("--iris-filter", action="store_true",
                        help="use only captures with iris inputs, as the iris runs do")
    parser.add_argument("--datasets", nargs="+")
    args = parser.parse_args()

    cfg = load_config("train")
    if args.enhance is not None:
        cfg["model"]["enhance"] = args.enhance
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.input is not None:
        cfg["data"]["input"] = args.input
    data = cfg["data"]
    data["iris_filter"] = data["input"] != "eye" or args.iris_filter
    if args.datasets:
        data["datasets"] = args.datasets
    elif data["iris_filter"]:
        data["datasets"] = data["iris"]["datasets"]
    t = cfg["train"]
    seed_everything(t["seed"])
    device = pick_device()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data_dir = locate_data(Path(args.data), Path(args.work))
    df = load_captures(data_dir, data["datasets"], data["input"],
                       data["iris"]["min_coverage"] if data["iris_filter"] else None)
    print(f"Data: {data_dir}  input: {data['input']}  iris filter: {data['iris_filter']}\n{split_summary(df)}")

    train_df = df[df["split"] == "train"]
    counts = train_df["class_key"].value_counts()
    classes = sorted(counts[counts >= data["min_captures_per_class"]].index)
    label = {c: i for i, c in enumerate(classes)}
    train_df = train_df[train_df["class_key"].isin(label)]
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    print(f"Training classes (subject and eye): {len(classes)}  captures: {len(train_df)}  device: {device}")

    settings = model_settings(cfg)
    model = EyeEmbedder(settings["embedding_dim"], cfg["model"]["pretrained"]).to(device)
    best_key, best_epoch, history = (-1.0, -2.0), 0, []
    weights_path = out / "best_weights.pt"

    if t["epochs"] > 0:
        head = ArcFaceHead(settings["embedding_dim"], len(classes),
                           cfg["arcface"]["scale"], cfg["arcface"]["margin"]).to(device)
        loader = DataLoader(
            CropDataset(train_df["image_path"].tolist(), train_df["class_key"].map(label).tolist(),
                        TrainTransform(cfg)),
            batch_size=t["batch_size"], shuffle=True, num_workers=t["num_workers"],
            pin_memory=device.type == "cuda", drop_last=True, persistent_workers=t["num_workers"] > 0,
        )
        optimizer = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()),
                                      lr=t["lr"], weight_decay=t["weight_decay"])
        steps = len(loader)
        warmup, total = steps * t["warmup_epochs"], steps * t["epochs"]

        def schedule(step):
            if step < warmup:
                return (step + 1) / warmup
            return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
        use_amp = device.type == "cuda"
        scaler = torch.amp.GradScaler(enabled=use_amp)
        criterion = torch.nn.CrossEntropyLoss()

        for epoch in range(1, t["epochs"] + 1):
            start = time.time()
            model.train()
            head.train()
            loss_sum, seen = 0.0, 0
            for images, labels in tqdm(loader, desc=f"epoch {epoch}", leave=False):
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    emb = model(images)
                loss = criterion(head(emb, labels), labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                loss_sum += loss.item() * len(labels)
                seen += len(labels)

            val = run_eval(model, settings, val_df, device, cfg)["all"]
            key = selection_key(val)
            history.append({"epoch": epoch, "loss": loss_sum / seen, "val_rank1": val.get("rank1"),
                            "val_eer": val.get("eer"), "seconds": round(time.time() - start, 1)})
            print(f"epoch {epoch:3d}  loss {loss_sum / seen:.4f}  val rank1 {100 * key[0]:.2f}%  "
                  f"val eer {100 * (val.get('eer') or 0):.2f}%  {time.time() - start:.0f}s")

            if key > best_key:
                best_key, best_epoch = key, epoch
                torch.save(model.state_dict(), weights_path)
            elif epoch - best_epoch >= t["patience"]:
                print(f"No val improvement for {t['patience']} epochs, stopping")
                break

        model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
        weights_path.unlink()
    else:
        print("No training: evaluating the ImageNet backbone as a control")

    val_metrics = run_eval(model, settings, val_df, device, cfg)
    test_metrics = run_eval(model, settings, test_df, device, cfg)
    threshold = val_metrics["all"].get("threshold")

    torch.save({"state_dict": model.state_dict(), "settings": settings, "threshold": threshold,
                "best_epoch": best_epoch, "classes": len(classes)}, out / "embedder.pt")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    with open(out / "metrics.json", "w") as f:
        json.dump({"settings": settings, "best_epoch": best_epoch, "threshold": threshold,
                   "train": {"classes": len(classes), "captures": len(train_df),
                             "subjects": int(train_df["subject_id"].nunique())},
                   "val": val_metrics, "test": test_metrics, "config": cfg}, f, indent=2)

    print(f"\nBest epoch {best_epoch}, decision threshold (from val) {threshold}")
    print(format_results("Validation", val_metrics))
    print(format_results("Test (unseen subjects)", test_metrics))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()