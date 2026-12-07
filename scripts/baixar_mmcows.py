"""Baixa a parte do dataset MmCows usada no projeto (~7,8 GB).

MmCows: A Multimodal Dataset for Dairy Cattle Monitoring (Vu et al., NeurIPS 2024)
https://huggingface.co/datasets/neis-lab/mmcows — licença CC BY-NC-SA 4.0

Baixa para data/mmcows/:
  * 0725_cam_3_1200-1500.zip  — imagens da câmera 3, 25/07, 12h–15h, 1 por segundo
  * behavior_labels.zip       — comportamento de cada vaca a cada 1 s (extraído)
  * visual/labels/.../cam_3/  — ID + caixa de cada vaca a cada 15 s

Os rótulos de ID ficam dentro do visual_data.zip (21 GB). Em vez de baixar o
arquivo inteiro, lemos só o índice do zip e os arquivos da câmera 3 usando
requisições HTTP com Range (alguns MB no total).

    python scripts/baixar_mmcows.py [--camera 3]
"""
from __future__ import annotations

import argparse
import io
import shutil
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://huggingface.co/datasets/neis-lab/mmcows/resolve/main"
DESTINO = Path("data/mmcows")


class ArquivoHTTP(io.RawIOBase):
    """Arquivo remoto somente leitura com acesso aleatório via HTTP Range."""

    def __init__(self, url: str):
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
            self.url, self.tamanho = r.url, int(r.headers["Content-Length"])
        self.pos = 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.tamanho + off}[whence]
        return self.pos

    def readinto(self, b):
        if self.pos >= self.tamanho or len(b) == 0:
            return 0
        fim = min(self.pos + len(b), self.tamanho) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{fim}"})
        with urllib.request.urlopen(req) as r:
            dados = r.read()
        b[:len(dados)] = dados
        self.pos += len(dados)
        return len(dados)


def baixar(url: str, destino: Path) -> None:
    if destino.exists():
        print(f"já existe: {destino}")
        return
    print(f"baixando {url} ...")
    tmp = destino.with_suffix(destino.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 22)
    tmp.rename(destino)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--camera", type=int, default=3, choices=[1, 2, 3, 4])
    a = p.parse_args()
    DESTINO.mkdir(parents=True, exist_ok=True)

    # 1. imagens (1 Hz, 12h–15h de 25/07)
    nome = f"0725_cam_{a.camera}_1200-1500.zip"
    baixar(f"{BASE}/1s_interval_images_3hr/{nome}", DESTINO / nome)

    # 2. rótulos de comportamento (32 MB)
    baixar(f"{BASE}/behavior_labels.zip", DESTINO / "behavior_labels.zip")
    with zipfile.ZipFile(DESTINO / "behavior_labels.zip") as z:
        z.extractall(DESTINO / "labels")

    # 3. rótulos de ID + caixa da câmera escolhida, lidos remotamente
    pasta = DESTINO / "visual" / "labels" / "combined" / "0725" / f"cam_{a.camera}"
    if pasta.exists() and any(pasta.iterdir()):
        print(f"já existe: {pasta}")
    else:
        print("lendo índice do visual_data.zip remotamente ...")
        remoto = io.BufferedReader(ArquivoHTTP(f"{BASE}/visual_data.zip"), buffer_size=1 << 16)
        with zipfile.ZipFile(remoto) as z:
            prefixo = f"visual_data/labels/combined/0725/cam_{a.camera}/"
            nomes = [n for n in z.namelist() if n.startswith(prefixo) and n.endswith(".txt")]
            pasta.mkdir(parents=True, exist_ok=True)
            for i, n in enumerate(nomes, 1):
                (pasta / Path(n).name).write_bytes(z.read(n))
                if i % 500 == 0:
                    print(f"  {i}/{len(nomes)} rótulos")
        print(f"{len(nomes)} arquivos de rótulo em {pasta}")
    print("pronto.")


if __name__ == "__main__":
    main()
