"""Code partagé par les notebooks à partir du 03.

Tout ce qui est ici est expliqué en détail dans notebooks/02_cnn_from_scratch.ipynb
(données, pré-traitement, CNN, boucle d'entraînement). On le regroupe pour ne pas le recopier
dans chaque notebook.
"""

import copy
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from torchvision.transforms import v2

ROOT = Path(__file__).resolve().parent
DATA, RUNS, MODELS = ROOT / "data", ROOT / "runs", ROOT / "models"
MODELS.mkdir(exist_ok=True)

H, W = 144, 256
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


# ---------------------------------------------------------------- données

def load_data():
    """Images 144×256 (uint8), étiquettes, noms des jeux, et découpage contigu du notebook 01."""
    data = torch.load(DATA / "gameplay_144x256.pt", weights_only=False)
    split = torch.load(DATA / "split_contigu.pt")
    return data["images"], data["labels"], data["classes"], split


class GameplayDataset(Dataset):
    def __init__(self, images, labels, indices, transform):
        self.images, self.labels = images, labels
        self.indices, self.transform = indices, transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        return self.transform(self.images[j]), self.labels[j]


# Augmentation justifiée dans le notebook 02 (section 2.2)
augment = v2.Compose([
    v2.RandomResizedCrop((H, W), scale=(0.6, 1.0), ratio=(16 / 9 * 0.9, 16 / 9 * 1.1), antialias=True),
    v2.ColorJitter(brightness=0.1, contrast=0.1),
])


def make_transforms(mean, std):
    """(transformation d'entraînement avec augmentation, transformation d'évaluation)."""
    normalize = v2.Normalize(list(mean), list(std))
    to_float = v2.ToDtype(torch.float32, scale=True)
    return v2.Compose([augment, to_float, normalize]), v2.Compose([to_float, normalize])


# ---------------------------------------------------------------- modèle de zéro (notebook 02)

def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class GameCNN(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.features = nn.Sequential(conv_block(3, 32), conv_block(32, 64),
                                      conv_block(64, 128), conv_block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


# ---------------------------------------------------------------- entraînement

def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _freeze_frozen_batchnorm(model):
    # Une BatchNorm dont les poids sont gelés doit aussi garder ses statistiques d'origine :
    # en mode train elle les mettrait à jour avec nos images. On la remet en mode eval.
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)
    if training:
        _freeze_frozen_batchnorm(model)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def train_model(model, name, images, labels, train_idx, val_idx, train_tf, eval_tf, epochs,
                param_groups=None, lr=1e-3, batch_size=64, eval_every=1, verbose=True, seed=0):
    """Entraîne avec AdamW + cosine schedule, garde le modèle de meilleure accuracy de validation.

    Renvoie (modèle, historique, durée en secondes).
    """
    torch.manual_seed(seed)
    model = model.to(device)
    train_loader = DataLoader(GameplayDataset(images, labels, train_idx, train_tf),
                              batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(GameplayDataset(images, labels, val_idx, eval_tf), batch_size=128)
    groups = param_groups if param_groups is not None else [
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    writer = None
    if name:
        shutil.rmtree(RUNS / name, ignore_errors=True)
        writer = SummaryWriter(RUNS / name)
    history = {"epoch": [], "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best = (-1.0, None, 0)
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        tl, ta = run_epoch(model, train_loader, optimizer)
        scheduler.step()
        if epoch % eval_every and epoch != epochs:
            continue
        vl, va = run_epoch(model, val_loader)
        for key, value in zip(history, (epoch, tl, vl, ta, va)):
            history[key].append(value)
        if writer:
            writer.add_scalar("loss/train", tl, epoch)
            writer.add_scalar("loss/val", vl, epoch)
            writer.add_scalar("accuracy/train", ta, epoch)
            writer.add_scalar("accuracy/val", va, epoch)
        if va > best[0]:
            best = (va, copy.deepcopy(model.state_dict()), epoch)
        if verbose:
            print(f"epoch {epoch:2d} | loss train {tl:.3f}  val {vl:.3f} | "
                  f"accuracy train {ta:6.1%}  val {va:6.1%} | {time.perf_counter() - start:4.0f} s")
    duration = time.perf_counter() - start
    if writer:
        writer.close()
    model.load_state_dict(best[1])
    if name:
        torch.save(best[1], MODELS / f"{name}.pt")
    if verbose:
        print(f"→ meilleure accuracy de validation : {best[0]:.1%} (epoch {best[2]}), {duration:.0f} s")
    return model, history, duration


@torch.no_grad()
def predict(model, images, labels, idx, eval_tf):
    model.eval()
    loader = DataLoader(GameplayDataset(images, labels, idx, eval_tf), batch_size=128)
    return torch.cat([model(x.to(device)).argmax(1).cpu() for x, _ in loader]).numpy()


def scores(y_true, y_pred):
    """(accuracy, recall moyen, recall par classe)."""
    rec = recall_score(y_true, y_pred, average=None)
    return accuracy_score(y_true, y_pred), rec.mean(), rec
