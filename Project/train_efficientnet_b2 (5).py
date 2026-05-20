"""
EfficientNet-B2 training script for the CrossOuts dataset.

Usage:
    python train_efficientnet_b2.py --mode head_only          # subset (1000/200/200 per class)
    python train_efficientnet_b2.py --mode layer4_fc
    python train_efficientnet_b2.py --mode layer3_layer4_fc
    python train_efficientnet_b2.py --mode full

    --debug    tiny subset (50/20/20) for a quick end-to-end check
    --full     use the entire dataset (only after finding the best mode)
"""

import argparse
import copy
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import models, datasets, transforms
from torchvision.transforms import functional as F
from PIL import ImageOps
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score


# ── Reproducibility ──────────────────────────────────────────────────────────

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ── Data (reused from Megan's src/data.py) ───────────────────────────────────

class ResizePad:
    def __init__(self, size):
        self.target_h, self.target_w = size

    def __call__(self, img):
        w, h = img.size
        scale = min(1.0, self.target_w / w, self.target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        img = F.resize(img, (new_h, new_w))
        pad_w = self.target_w - new_w
        pad_h = self.target_h - new_h
        padding = (pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2)
        return F.pad(img, padding, fill=255)


class Invert:
    def __call__(self, img):
        return ImageOps.invert(img)


class CrossOutDataset(torch.utils.data.Dataset):
    def __init__(self, root, split, transform, task, exclude_classes=None):
        image_root = Path(root) / split / "images"
        self.base = datasets.ImageFolder(image_root, transform=transform)
        self.task = task
        exclude_classes = set(exclude_classes or [])

        self.indices = [
            i for i, (_, raw_label) in enumerate(self.base.samples)
            if self.base.classes[raw_label] not in exclude_classes
        ]

        if task == "binary":
            self.classes = ["CLEAN", "CROSSED"]
            clean_idx = self.base.class_to_idx["CLEAN"]
            self.label_map = {
                raw_idx: 0 if raw_idx == clean_idx else 1
                for raw_idx in range(len(self.base.classes))
            }
        elif task == "multiclass":
            kept_names = [c for c in self.base.classes if c not in exclude_classes]
            self.classes = kept_names
            self.label_map = {
                self.base.class_to_idx[name]: new_idx
                for new_idx, name in enumerate(kept_names)
            }
        else:
            raise ValueError(f"Unknown task: {task}")

        self.targets = [self.label_map[self.base.samples[i][1]] for i in self.indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        image, raw_label = self.base[self.indices[idx]]
        return image, self.label_map[raw_label]


def build_transform(split, target_size=(64, 256)):
    t = [transforms.Grayscale(num_output_channels=3)]
    if split == "train":
        t += [
            transforms.RandomApply([transforms.RandomRotation(degrees=5, fill=255)], p=0.5),
            transforms.RandomApply([transforms.RandomAffine(
                degrees=0, translate=(0.02, 0.02), scale=(0.95, 1.05), shear=0, fill=255
            )], p=0.5),
            transforms.RandomApply([transforms.ColorJitter(brightness=0.08, contrast=0.08)], p=0.3),
        ]
    t += [
        ResizePad(target_size),
        Invert(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
    return transforms.Compose(t)


def make_balanced_subset(dataset, n_per_class, seed=42):
    if n_per_class is None:
        return dataset
    rng = random.Random(seed)
    indices_by_class = {i: [] for i in range(len(dataset.classes))}
    for idx, label in enumerate(dataset.targets):
        indices_by_class[label].append(idx)
    selected = []
    for indices in indices_by_class.values():
        rng.shuffle(indices)
        selected.extend(indices[:min(n_per_class, len(indices))])
    rng.shuffle(selected)
    return Subset(dataset, selected)


def build_loaders(data_root, task, batch_size=32, num_workers=2, subset_per_class=None):
    exclude = ["MIXED"] if task == "multiclass" else []
    loaders, class_names = {}, None

    for split in ["train", "val", "test"]:
        dataset = CrossOutDataset(data_root, split, build_transform(split), task, exclude)
        if class_names is None:
            class_names = dataset.classes
        n = subset_per_class.get(split) if subset_per_class else None
        dataset = make_balanced_subset(dataset, n)
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=num_workers > 0,
        )

    return loaders, class_names


# ── Model ─────────────────────────────────────────────────────────────────────

def build_model(num_classes, train_mode):
    model = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.DEFAULT)

    for param in model.parameters():
        param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )
    for param in model.classifier.parameters():
        param.requires_grad = True

    if train_mode == "head_only":
        pass
    elif train_mode == "layer4_fc":
        for idx in [6, 7, 8]:
            for param in model.features[idx].parameters():
                param.requires_grad = True
    elif train_mode == "layer3_layer4_fc":
        for idx in [4, 5, 6, 7, 8]:
            for param in model.features[idx].parameters():
                param.requires_grad = True
    elif train_mode == "full":
        for param in model.parameters():
            param.requires_grad = True
    else:
        raise ValueError(f"Unknown train_mode '{train_mode}'.")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

    return model


def build_optimizer(model, train_mode):
    head_params   = list(model.classifier.parameters())
    layer4_params = [p for i in [6, 7, 8] for p in model.features[i].parameters()]
    layer3_params = [p for i in [4, 5]    for p in model.features[i].parameters()]

    if train_mode == "head_only":
        return torch.optim.Adam(head_params, lr=1e-4, weight_decay=1e-4)
    elif train_mode == "layer4_fc":
        return torch.optim.Adam([
            {"params": layer4_params, "lr": 1e-5},
            {"params": head_params,   "lr": 1e-4},
        ], weight_decay=1e-4)
    elif train_mode == "layer3_layer4_fc":
        return torch.optim.Adam([
            {"params": layer3_params, "lr": 1e-6},
            {"params": layer4_params, "lr": 1e-6},
            {"params": head_params,   "lr": 5e-5},
        ], weight_decay=1e-4)
    else:  # full
        return torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad],
            lr=1e-5, weight_decay=1e-4,
        )


# ── Training loop ─────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device, is_train, experiment=None, epoch=None):
    model.train() if is_train else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            correct    += (outputs.argmax(1) == labels).sum().item()
            total      += labels.size(0)

    avg_loss = total_loss / total
    avg_acc  = correct / total

    if experiment is not None and epoch is not None:
        prefix = "train" if is_train else "val"
        experiment.log_metric(f"{prefix}_loss", avg_loss, step=epoch)
        experiment.log_metric(f"{prefix}_acc",  avg_acc,  step=epoch)

    return avg_loss, avg_acc


def train(model, loaders, criterion, optimizer, device, epochs, patience, save_path, experiment=None):
    best_val_loss = float("inf")
    best_weights  = None
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, loaders["train"], criterion, optimizer, device,
                                          is_train=True,  experiment=experiment, epoch=epoch)
        val_loss,   val_acc   = run_epoch(model, loaders["val"],   criterion, optimizer, device,
                                          is_train=False, experiment=experiment, epoch=epoch)
        elapsed = time.time() - t0

        print(f"Epoch {epoch:3d}/{epochs} | "
              f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f} | "
              f"{elapsed:.0f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights  = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
            torch.save(best_weights, save_path)
            print(f"  -> New best model saved (val_loss={best_val_loss:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
                break

    model.load_state_dict(best_weights)
    return model, best_val_loss


def evaluate(model, loader, criterion, device, class_names, experiment=None):
    model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            all_preds.extend(outputs.argmax(1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(all_labels)
    print(f"\nTest loss: {avg_loss:.4f}")
    print(classification_report(all_labels, all_preds, target_names=class_names))

    if experiment is not None:
        experiment.log_metric("test_loss",            avg_loss)
        experiment.log_metric("test_f1_macro",        f1_score(all_labels, all_preds, average="macro"))
        experiment.log_metric("test_f1_weighted",     f1_score(all_labels, all_preds, average="weighted"))
        experiment.log_metric("test_precision_macro", precision_score(all_labels, all_preds, average="macro"))
        experiment.log_metric("test_recall_macro",    recall_score(all_labels, all_preds, average="macro"))

    return avg_loss, all_preds, all_labels


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True,
                        choices=["head_only", "layer4_fc", "layer3_layer4_fc", "full"])
    parser.add_argument("--task",   default="multiclass", choices=["binary", "multiclass"])
    parser.add_argument("--epochs", default=50, type=int)
    parser.add_argument("--data",   default="/tf/cross_out_dataset_v2")
    parser.add_argument("--debug",  action="store_true",
                        help="Tiny subset (50/20/20) for a quick end-to-end check, skips Comet")
    parser.add_argument("--full",   action="store_true",
                        help="Use the entire dataset (default is Megan's subset: 1000/200/200)")
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Task: {args.task} | Mode: {args.mode} | Epochs: {args.epochs}\n")

    exp_name  = f"efficientnet_b2_{args.task}_{args.mode}"
    save_path = Path("checkpoints") / f"{exp_name}_best.pt"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Comet (skipped in debug mode)
    experiment = None
    if not args.debug:
        try:
            from comet_ml import start
            experiment = start(
                api_key="9rndzyF28wHNvOyKU1155BlKx",
                project_name="d7047e-project",
                workspace="annzac-3",
                mode="create",
            )
            experiment.set_name(exp_name)
            experiment.log_parameters({
                "model": "efficientnet_b2",
                "train_mode": args.mode,
                "task": args.task,
                "epochs": args.epochs,
                "full_dataset": args.full,
            })
            print("Comet logging enabled.\n")
        except ImportError:
            print("comet_ml not installed — continuing without Comet logging.\n")

    # Data
    if args.debug:
        print("DEBUG MODE — using 50/20/20 per class\n")
        subset = {"train": 50, "val": 20, "test": 20}
    elif args.full:
        print("FULL DATASET MODE\n")
        subset = None
    else:
        print("Using Megan's subset: 1000 train / 200 val / 200 test per class\n")
        subset = {"train": 1000, "val": 200, "test": 200}

    print("Loading data...")
    loaders, class_names = build_loaders(args.data, args.task, subset_per_class=subset)
    print(f"Data loaded! Classes ({len(class_names)}): {class_names}\n")

    # Model
    model     = build_model(len(class_names), args.mode).to(device)
    optimizer = build_optimizer(model, args.mode)
    criterion = nn.CrossEntropyLoss()

    # Train
    patience = 9 if args.task == "binary" else 10
    model, best_val_loss = train(model, loaders, criterion, optimizer, device,
                                 args.epochs, patience, save_path, experiment)

    if experiment is not None:
        experiment.log_metric("best_val_loss", best_val_loss)

    # Test
    evaluate(model, loaders["test"], criterion, device, class_names, experiment)

    if experiment is not None:
        experiment.log_model("best_model", str(save_path))
        experiment.end()


if __name__ == "__main__":
    main()
