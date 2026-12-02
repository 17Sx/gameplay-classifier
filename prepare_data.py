"""Télécharge Gameplay Images et en garde une version réduite à 144×256.

Pourquoi : les 10 000 images originales (640×360) pèsent ~2,5 Go et sont
longues à décoder. On les décode une seule fois, on les réduit en gardant le
format 16:9, et on sauvegarde un seul tenseur uint8 qu'on rechargera en une
seconde dans tous les notebooks.

Usage (depuis la racine du projet) :
    uv run python prepare_data.py

Résultat : data/gameplay_144x256.pt contenant
    images  : uint8 [10000, 3, 144, 256]
    labels  : int64 [10000]
    rows    : int64 [10000]   (numéro de ligne d'origine, pour garder l'ordre des vidéos)
    classes : liste des 10 noms de jeux
    sizes   : tailles d'origine (largeur, hauteur) rencontrées
"""

import io
import urllib.request
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
OUT_FILE = ROOT / "data" / "gameplay_144x256.pt"

# Version figée du dataset (révision Hugging Face) : les résultats restent reproductibles.
REVISION = "227e4266899d746172ebd46f90e26af2d370f799"
BASE_URL = f"https://huggingface.co/datasets/Bingsu/Gameplay_Images/resolve/{REVISION}/data/"
SHARDS = [
    "train-00000-of-00004-26e1e7b0c2970d15.parquet",
    "train-00001-of-00004-07c2e80764858021.parquet",
    "train-00002-of-00004-5c425d11f843e166.parquet",
    "train-00003-of-00004-608084c187a2de93.parquet",
]
CLASSES = [
    "Among Us", "Apex Legends", "Fortnite", "Forza Horizon", "Free Fire",
    "Genshin Impact", "God of War", "Minecraft", "Roblox", "Terraria",
]
HEIGHT, WIDTH = 144, 256


def download() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in SHARDS:
        path = RAW_DIR / name
        if path.exists():
            continue
        print(f"Téléchargement de {name}…", flush=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(BASE_URL + name, tmp)
        tmp.rename(path)


def build() -> None:
    images, labels, sizes = [], [], Counter()
    for name in SHARDS:
        table = pq.read_table(RAW_DIR / name)
        print(f"{name} : {table.num_rows} images", flush=True)
        for img, label in zip(table.column("image").to_pylist(), table.column("label").to_pylist()):
            pil = Image.open(io.BytesIO(img["bytes"])).convert("RGB")
            sizes[pil.size] += 1
            # LANCZOS : réduction avec anti-aliasing, évite le crénelage des petits détails.
            pil = pil.resize((WIDTH, HEIGHT), Image.LANCZOS)
            images.append(torch.frombuffer(bytearray(pil.tobytes()), dtype=torch.uint8)
                          .view(HEIGHT, WIDTH, 3).permute(2, 0, 1).clone())
            labels.append(label)

    data = {
        "images": torch.stack(images),
        "labels": torch.tensor(labels),
        "rows": torch.arange(len(labels)),  # les shards sont dans l'ordre : ligne i = image i
        "classes": CLASSES,
        "sizes": dict(sizes),
    }
    torch.save(data, OUT_FILE)
    print(f"Sauvegardé : {OUT_FILE} — {tuple(data['images'].shape)}, tailles d'origine {dict(sizes)}")


if __name__ == "__main__":
    download()
    build()
