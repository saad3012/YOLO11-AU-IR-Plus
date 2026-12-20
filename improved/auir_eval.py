"""Evaluation beyond mAP: full-resolution mask quality, boundary F1, robustness, confidence intervals."""
import cv2
import numpy as np
import torch


def read_gt(label_path, h, w):
    """YOLO polygon label -> list of (class, uint8 mask) at original image resolution."""
    out = []
    for line in label_path.read_text().splitlines():
        v = line.split()
        if len(v) < 7:
            continue
        pts = np.array(v[1:], dtype=np.float32).reshape(-1, 2) * [w, h]
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
        out.append((int(v[0]), m))
    return out


def edge(m):
    return m - cv2.erode(m, np.ones((3, 3), np.uint8), borderValue=0)


def boundary_f1(p, g, tol):
    """Share of edge pixels that lie within `tol` pixels of the other mask's edge."""
    ep, eg = edge(p), edge(g)
    if ep.sum() == 0 or eg.sum() == 0:
        return 0.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    prec = (ep & cv2.dilate(eg, k)).sum() / ep.sum()
    rec = (eg & cv2.dilate(ep, k)).sum() / eg.sum()
    return 0.0 if prec + rec == 0 else float(2 * prec * rec / (prec + rec))


def per_instance(model, image_paths, conf=0.25, imgsz=640, device=0, tol=1, corrupt=None):
    """One row per ground-truth UAV. A UAV that is missed scores 0, so misses are not hidden."""
    rows = []
    for ip in image_paths:
        img = cv2.imread(str(ip))
        h, w = img.shape[:2]
        if corrupt is not None:
            img = corrupt(img)
        r = model.predict(img, imgsz=imgsz, conf=conf, device=device, retina_masks=True, verbose=False)[0]
        masks = [] if r.masks is None else (r.masks.data.cpu().numpy() > 0.5).astype(np.uint8)
        classes = [] if r.masks is None else r.boxes.cls.cpu().numpy().astype(int)
        for c, g in read_gt(ip.parent.parent / "labels" / f"{ip.stem}.txt", h, w):
            ious = [float((m & g).sum() / max((m | g).sum(), 1)) for m in masks]
            j = int(np.argmax(ious)) if ious else -1
            iou = ious[j] if ious else 0.0
            rows.append(dict(
                image=ip.name, cls=c, area=int(g.sum()), iou=iou, dice=2 * iou / (1 + iou),
                bf1=boundary_f1(masks[j], g, tol) if iou > 0 else 0.0,
                found=iou >= 0.5, right_class=bool(iou >= 0.5 and classes[j] == c), n_pred=len(masks),
            ))
    return rows


def paired_bootstrap(a, b, n=10000, seed=0):
    """Mean of (b - a) with a 95% interval, resampling images. a and b must be in the same image order."""
    d = np.asarray(b, float) - np.asarray(a, float)
    idx = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


# ---------------------------------------------------------------- robustness
def _noise(im, s):
    rng = np.random.default_rng(0)
    return np.clip(im + rng.normal(0, s, im.shape[:2] + (1,)), 0, 255).astype(np.uint8)


def _motion(im, k):
    ker = np.zeros((k, k), np.float32)
    ker[k // 2] = 1.0 / k
    return cv2.filter2D(im, -1, ker)


def _jpeg(im, q):
    return cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)


def _contrast(im, f):
    return np.clip((im.astype(np.float32) - im.mean()) * f + im.mean(), 0, 255).astype(np.uint8)


# 'seen' = same family as ThermalAugment; 'unseen' = never used in training, so the fairer test
CORRUPTIONS = {
    "clean": ("-", lambda im: im),
    "noise (sd 15)": ("seen", lambda im: _noise(im, 15)),
    "low contrast (x0.5)": ("seen", lambda im: _contrast(im, 0.5)),
    "motion blur (7 px)": ("unseen", lambda im: _motion(im, 7)),
    "JPEG (quality 15)": ("unseen", lambda im: _jpeg(im, 15)),
    "half resolution": ("unseen", lambda im: cv2.resize(
        cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), im.shape[1::-1])),
}


# ---------------------------------------------------------------- near-duplicate check
def background_similarity(train_paths, test_paths, size=32):
    """Highest correlation between each test image and any training image (1.0 = same picture)."""
    def vec(p):
        v = cv2.resize(cv2.imread(str(p), 0), (size, size), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        v -= v.mean()
        return v / (np.linalg.norm(v) + 1e-6)

    tr = np.stack([vec(p) for p in train_paths])
    te = np.stack([vec(p) for p in test_paths])
    s = te @ tr.T
    return s.max(1), s.argmax(1)
