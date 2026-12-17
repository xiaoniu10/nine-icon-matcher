# -*- coding: utf-8 -*-
"""九宫格图标匹配推理（独立脚本，仅依赖 onnxruntime / opencv / numpy）

用法：
    python inference.py --image demo.jpg
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODEL_DIR = Path(__file__).resolve().parent / "models"


def crop_prompt(img):
    """左下角提示图标（344:384, 0:150 区域裁剪 + 白底归一化）"""
    prompt = cv2.cvtColor(img[344:384, 0:150], cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(prompt, cv2.COLOR_RGB2GRAY)
    ys, xs = np.where(gray < 210)
    if not len(xs):
        return None
    content = prompt[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    side = max(content.shape[:2])
    padding = max(8, side // 3)
    canvas = np.full((side + padding * 2, side + padding * 2, 3), 255, np.uint8)
    y = padding + (side - content.shape[0]) // 2
    x = padding + (side - content.shape[1]) // 2
    canvas[y:y + content.shape[0], x:x + content.shape[1]] = content
    return canvas


def crop_cells(img):
    """3x3 宫格切图（115px 一格，2px 内缩）"""
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    crops = []
    for row in range(3):
        for column in range(3):
            x1 = column * 115 + 2
            y1 = row * 115 + 2
            x2 = min((column + 1) * 115 - 2, 344)
            y2 = min((row + 1) * 115 - 2, 344)
            crops.append(rgb[y1:y2, x1:x2])
    return crops


def norm128(img):
    r = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    r = (r - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32)
    return r.transpose(2, 0, 1).astype(np.float32)


def predict(image_bytes, margin=None):
    """输入 344x384 九宫格图 bytes，返回命中格子/像素坐标/相似度"""
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("图片解码失败")
    scale_x, scale_y = img.shape[1] / 344.0, img.shape[0] / 384.0
    if (img.shape[1], img.shape[0]) != (344, 384):
        img = cv2.resize(img, (344, 384), interpolation=cv2.INTER_CUBIC)
    prompt = crop_prompt(img)
    if prompt is None:
        raise ValueError("提示图标区域为空")
    cells = crop_cells(img)

    p_sess = ort.InferenceSession(str(MODEL_DIR / "prompt_encoder.onnx"), providers=["CPUExecutionProvider"])
    c_sess = ort.InferenceSession(str(MODEL_DIR / "cell_encoder.onnx"), providers=["CPUExecutionProvider"])
    m_sess = ort.InferenceSession(str(MODEL_DIR / "matcher.onnx"), providers=["CPUExecutionProvider"])

    p_emb = p_sess.run(None, {p_sess.get_inputs()[0].name: norm128(prompt)[None]})[0][0]
    c_emb = c_sess.run(None, {c_sess.get_inputs()[0].name: np.stack([norm128(c) for c in cells])})[0]
    cos = c_emb @ p_emb
    pe_exp = np.repeat(p_emb[None, :], 9, axis=0)
    feats = np.concatenate([c_emb, pe_exp, c_emb * pe_exp], axis=1)
    bce = m_sess.run(None, {m_sess.get_inputs()[0].name: feats})[0].reshape(-1)
    combined = cos + bce

    order = np.argsort(combined)[::-1]
    s_sorted = combined[order]
    gaps = s_sorted[:-1] - s_sorted[1:]
    split = int(np.argmax(gaps)) + 1
    selected = sorted(int(i) + 1 for i in order[:split])

    result = []
    for i in selected:
        row, col = (i - 1) // 3, (i - 1) % 3
        x, y = col * 115 + 57, row * 115 + 57
        result.append({
            "cell": i,
            "pixel": [round(x * scale_x), round(y * scale_y)],
            "ratio": [round(x / 344 * 10000), round(y / 384 * 10000)],
        })
    return {"cells": selected, "points": result, "scores": [round(float(v), 4) for v in combined]}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="九宫格图标匹配推理")
    ap.add_argument("--image", required=True, help="344x384 九宫格图片路径")
    args = ap.parse_args()
    with open(args.image, "rb") as f:
        data = f.read()
    print(json.dumps(predict(data), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    import sys
    main()
