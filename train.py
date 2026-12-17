# -*- coding: utf-8 -*-
"""九宫格图标匹配模型训练

数据：data/labels.json + data/crops/<uid>/（prompt.jpg + cell_1..9.jpg）
用法：python train.py --epochs 40
输出：models/ 下的三个 ONNX（覆盖发布权重前请备份）
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "models"


def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


class Encoder(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        backbone = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
        backbone.fc = nn.Linear(backbone.fc.in_features, dim)
        self.net = backbone

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


class DualEncoder(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        self.prompt_enc = Encoder(dim)
        self.cell_enc = Encoder(dim)
        self.match_head = nn.Sequential(
            nn.Linear(dim * 3, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 1)
        )

    def forward(self, prompt, cells):
        B = prompt.shape[0]
        pe = self.prompt_enc(prompt)
        ce = self.cell_enc(cells.view(-1, *cells.shape[2:]))
        ce = ce.view(B, 9, -1)
        logits_cos = torch.bmm(ce, pe.unsqueeze(-1)).squeeze(-1)
        pe_exp = pe.unsqueeze(1).expand(-1, 9, -1)
        feats = torch.cat([ce, pe_exp, ce * pe_exp], dim=-1)
        logits_bce = self.match_head(feats).squeeze(-1)
        return logits_cos, logits_bce


def loss_infonce(logits, mask):
    logp = F.log_softmax(logits, dim=-1)
    pos = (logp * mask).sum(-1)
    return -(pos / mask.sum(-1).clamp(min=1)).mean()


def _select_from_scores(scores):
    scores = np.asarray(scores).reshape(-1)
    order = np.argsort(scores)[::-1]
    s_sorted = scores[order]
    if len(s_sorted) < 2:
        return {int(order[0]) + 1}
    gaps = s_sorted[:-1] - s_sorted[1:]
    split = int(np.argmax(gaps)) + 1
    return set(int(i) + 1 for i in order[:split])


def evaluate(model, loader, device):
    model.eval()
    exact = hit = n = 0
    with torch.no_grad():
        for prompt, cells, mask in loader:
            prompt, cells = prompt.to(device), cells.to(device)
            cos_logits, bce_logits = model(prompt, cells)
            combined = (cos_logits + bce_logits).cpu().numpy()
            picks = [_select_from_scores(row) for row in combined]
            for b in range(len(picks)):
                truth = set(torch.nonzero(mask[b]).flatten().tolist())
                n += 1
                if picks[b] == truth:
                    exact += 1
                if picks[b] & truth:
                    hit += 1
    return exact / max(n, 1), hit / max(n, 1), n


class NinePairDataset(Dataset):
    def __init__(self, items, train=True):
        self.items = [m for m in items if m["cells"]]
        self.train = train

    def __len__(self):
        return len(self.items)

    def _img(self, path):
        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
        arr = img.astype(np.float32) / 255.0
        arr = (arr - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
            [0.229, 0.224, 0.225], dtype=np.float32)
        return torch.from_numpy(arr.transpose(2, 0, 1))

    def __getitem__(self, idx):
        m = self.items[idx]
        d = DATA / "crops" / m["uid"]
        prompt = self._img(d / "prompt.jpg")
        cells = torch.stack([self._img(d / f"cell_{i}.jpg") for i in range(1, 10)])
        mask = torch.zeros(9)
        for c in m["cells"]:
            if 1 <= c <= 9:
                mask[c - 1] = 1.0
        if self.train and random.random() < 0.5:
            prompt = torch.flip(prompt, [2])
            cells = torch.flip(cells, [3])
        return prompt, cells, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--use-all", action="store_true", help="全部样本参与训练（拟合模式）")
    args = ap.parse_args()
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    labels = {x["uid"]: x for x in json.loads((DATA / "labels.json").read_text(encoding="utf-8"))}
    items = []
    for d in sorted((DATA / "crops").iterdir()):
        lab = labels.get(d.name)
        if lab and lab.get("cells"):
            items.append({"uid": d.name, "cells": lab["cells"]})
    random.shuffle(items)
    if args.use_all:
        train_items = items
        val_items = items
        print(f"拟合模式：全部 {len(items)} 张参与训练")
    else:
        cut = int(len(items) * 0.85)
        train_items, val_items = items[:cut], items[cut:]
        print(f"训练 {len(train_items)} / 验证 {len(val_items)}")
    train_ld = DataLoader(NinePairDataset(train_items, True), batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
    val_ld = DataLoader(NinePairDataset(val_items, False), batch_size=args.batch, shuffle=False, num_workers=0)

    model = DualEncoder().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best_val = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for prompt, cells, mask in train_ld:
            prompt, cells, mask = prompt.to(device), cells.to(device), mask.to(device)
            cos_logits, bce_logits = model(prompt, cells)
            loss = loss_infonce(cos_logits, mask) + 0.6 * F.binary_cross_entropy_with_logits(bce_logits, mask)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item()
        sched.step()
        val_exact, val_hit, val_n = evaluate(model, val_ld, device)
        print(f"epoch {epoch}: loss={total / max(len(train_ld), 1):.4f} | 全对={val_exact:.3f} 部分={val_hit:.3f} (n={val_n})")
        if val_exact >= best_val:
            best_val = val_exact
            torch.save(model.state_dict(), OUT / "best.pt")
    torch.save(model.state_dict(), OUT / "last.pt")

    model.load_state_dict(torch.load(OUT / "best.pt", map_location="cpu"))
    model = model.cpu().eval()
    dummy_p = torch.randn(1, 3, 128, 128)
    dummy_c = torch.randn(9, 3, 128, 128)
    pe = model.prompt_enc(dummy_p)
    ce = model.cell_enc(dummy_c)
    torch.onnx.export(model.prompt_enc, dummy_p, str(OUT / "prompt_encoder.onnx"),
                      input_names=["images"], output_names=["embedding"],
                      dynamic_axes={"images": {0: "batch"}, "embedding": {0: "batch"}})
    torch.onnx.export(model.cell_enc, dummy_c, str(OUT / "cell_encoder.onnx"),
                      input_names=["images"], output_names=["embedding"],
                      dynamic_axes={"images": {0: "batch"}, "embedding": {0: "batch"}})
    pe_exp = pe.expand(9, -1)
    feats = torch.cat([ce, pe_exp, ce * pe_exp], dim=-1)
    torch.onnx.export(model.match_head, feats, str(OUT / "matcher.onnx"),
                      input_names=["features"], output_names=["scores"],
                      dynamic_axes={"features": {0: "cells"}, "scores": {0: "cells"}})
    print("已导出 ONNX 至", OUT)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
