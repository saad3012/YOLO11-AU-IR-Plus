"""
YOLO11-AU-IR+  : improvements on top of the authors' YOLO11-AU-IR (PLOS ONE 2025, e0330074).

The authors' files are NOT edited. Everything new lives here, so the original stays a clean baseline.

  1. Transfer learning   - load COCO yolo11n-seg weights into every layer whose name and shape match
  2. DetailProto         - fuse stride-4 (P2) backbone features into the mask prototype branch
  3. Boundary-aware loss - edge-weighted BCE + Dice for the mask branch
  4. ThermalAugment      - infrared sensor augmentation, with mosaic switched off for the last epochs
"""
import random
import sys
from dataclasses import asdict, dataclass

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.head import Segment
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.utils import LOGGER, RANK, colorstr
from ultralytics.utils.loss import v8SegmentationLoss
from ultralytics.utils.ops import crop_mask


@dataclass
class PlusConfig:
    detail_proto: bool = False
    boundary_loss: bool = False
    thermal_aug: bool = False
    edge_weight: float = 2.0  # extra weight on mask-edge pixels (0 = plain BCE)
    dice_gain: float = 0.5    # weight of the Dice term relative to the BCE term


# ------------------------------------------------------------------ 1. architecture
class DetailProto(nn.Module):
    """Mask prototype branch that also sees stride-4 features.

    The original Proto builds its 160x160 prototypes by upsampling the 80x80 P3 map, so thin rotors and
    arms are already lost. Backbone layer 2 still has a true 160x160 map; we project it cheaply and add it
    through a per-channel gate. The gate starts at 0, so training starts from exactly the original
    network and the detail path is only used as far as it lowers the loss.
    """

    def __init__(self, proto, c_detail):
        super().__init__()
        self.cv1, self.upsample, self.cv2, self.cv3 = proto.cv1, proto.upsample, proto.cv2, proto.cv3
        c_ = proto.cv1.conv.out_channels
        self.detail = nn.Sequential(
            Conv(c_detail, c_ // 2, 1),
            Conv(c_ // 2, c_ // 2, 3, g=c_ // 2),
            Conv(c_ // 2, c_, 1, act=False),
        )
        self.gate = nn.Parameter(torch.zeros(1, c_, 1, 1))

    def forward(self, p3, p2):
        x = self.upsample(self.cv1(p3))
        return self.cv3(self.cv2(x + self.gate * self.detail(p2)))


class DetailSegment(Segment):
    """Segment head that receives [P3, P4, P5, P2]; P2 is used by the prototype branch only."""

    def forward(self, x):
        feats, p2 = list(x[: self.nl]), x[self.nl]
        p = self.proto(feats[0], p2)
        bs = p.shape[0]
        mc = torch.cat([self.cv4[i](feats[i]).view(bs, self.nm, -1) for i in range(self.nl)], 2)
        out = super(Segment, self).forward(feats)
        if self.training:
            return out, mc, p
        return (torch.cat([out, mc], 1), p) if self.export else (torch.cat([out[0], mc], 1), (out[1], mc, p))


P2_LAYER = 2  # backbone C3k2 at stride 4 in YOLO11-AU-IR.yaml


class AUIRPlusModel(SegmentationModel):
    """Authors' network built from their YAML, then (optionally) given the detail head and new loss."""

    def __init__(self, cfg, ch=3, nc=None, verbose=True, plus=None):
        super().__init__(cfg, ch=ch, nc=nc, verbose=verbose)
        self.plus = plus or PlusConfig()

    def add_detail_head(self):
        """Call AFTER loading pretrained weights, so that parameter names still match the checkpoint."""
        head = self.model[-1]
        c_detail = self.model[P2_LAYER].cv2.conv.out_channels
        head.proto = DetailProto(head.proto, c_detail)
        head.__class__ = DetailSegment
        head.f = [*head.f, P2_LAYER]
        head.type = "auir_plus.DetailSegment"
        head.np = sum(p.numel() for p in head.parameters())
        self.save = sorted(set(self.save) | {P2_LAYER})

    def init_criterion(self):
        return BoundaryAwareSegLoss(self) if self.plus.boundary_loss else v8SegmentationLoss(self)


# ------------------------------------------------------------------ 2. loss
class BoundaryAwareSegLoss(v8SegmentationLoss):
    """Box, class (the authors' ATFL) and DFL losses are unchanged; only the mask term is replaced."""

    def __init__(self, model):
        super().__init__(model)
        self.edge_weight = model.plus.edge_weight
        self.dice_gain = model.plus.dice_gain

    def single_mask_loss(self, gt_mask, pred, proto, xyxy, area):
        logits = torch.einsum("in,nhw->ihw", pred, proto).float()  # float32: the sums overflow in fp16
        gt = gt_mask.float()
        inside = crop_mask(torch.ones_like(gt), xyxy)

        # 3x3 morphological gradient = pixels on either side of the mask edge
        dilated = F.max_pool2d(gt[:, None], 3, 1, 1)[:, 0]
        eroded = -F.max_pool2d(-gt[:, None], 3, 1, 1)[:, 0]
        w = (1.0 + self.edge_weight * (dilated - eroded)) * inside

        bce = F.binary_cross_entropy_with_logits(logits, gt, reduction="none")
        bce = (bce * w).sum((1, 2)) / w.sum((1, 2)).clamp(min=1.0)

        prob = logits.sigmoid() * inside
        g = gt * inside
        dice = 1.0 - (2.0 * (prob * g).sum((1, 2)) + 1.0) / (prob.sum((1, 2)) + g.sum((1, 2)) + 1.0)
        return (bce + self.dice_gain * dice).sum()


# ------------------------------------------------------------------ 3. data
class ThermalAugment:
    """Photometric changes that other infrared sensors and scenes would produce. Geometry is untouched."""

    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, labels):
        if random.random() > self.p:
            return labels
        img = labels["img"].astype(np.float32)
        h, w = img.shape[:2]
        if random.random() < 0.7:  # sensor gain and offset (AGC differences, weak target contrast)
            m = img.mean()
            img = (img - m) * random.uniform(0.6, 1.4) + m + random.uniform(-25, 25)
        if random.random() < 0.3:  # smooth non-uniformity, e.g. lens vignetting
            field = np.random.uniform(-25, 25, (3, 3)).astype(np.float32)
            img += cv2.resize(field, (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
        if random.random() < 0.3:  # defocus
            img = cv2.GaussianBlur(img, (0, 0), random.uniform(0.4, 1.2))
        if random.random() < 0.5:  # temporal noise, same in all 3 channels because the source is 1-channel
            img += np.random.normal(0, random.uniform(2, 10), (h, w, 1)).astype(np.float32)
        labels["img"] = np.clip(img, 0, 255).astype(np.uint8)
        return labels


class ThermalDataset(YOLODataset):
    def build_transforms(self, hyp=None):
        t = super().build_transforms(hyp)
        if self.augment:
            t.insert(-1, ThermalAugment())  # just before Format; also re-applied after close_mosaic
        return t


# ------------------------------------------------------------------ 4. trainer
def make_trainer(plus: PlusConfig):
    class PlusTrainer(SegmentationTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = AUIRPlusModel(cfg, ch=3, nc=self.data["nc"], verbose=verbose and RANK == -1, plus=plus)
            if weights:
                model.load(weights)
            if plus.detail_proto:
                model.add_detail_head()
            LOGGER.info(f"{colorstr('AU-IR+:')} {asdict(plus)}")
            return model

        def build_dataset(self, img_path, mode="train", batch=None):
            if mode != "train" or not plus.thermal_aug:
                return super().build_dataset(img_path, mode, batch)
            a = self.args
            return ThermalDataset(
                img_path=img_path, imgsz=a.imgsz, batch_size=batch, augment=True, hyp=a, rect=a.rect,
                cache=a.cache or None, single_cls=a.single_cls or False, stride=32, pad=0.0,
                prefix=colorstr(f"{mode}: "), task=a.task, classes=a.classes, data=self.data, fraction=a.fraction,
            )

    return PlusTrainer


# ------------------------------------------------------------------ 5. experiment variants
# Each row adds one idea to the row above it, so every gain or loss can be traced to its cause.
VARIANTS = {
    "baseline": dict(plus=None, pretrained=False, close_mosaic=0),
    "A_transfer": dict(plus=PlusConfig(), pretrained=True, close_mosaic=0),
    "B_boundary": dict(plus=PlusConfig(detail_proto=True, boundary_loss=True), pretrained=True, close_mosaic=0),
    "C_full": dict(
        plus=PlusConfig(detail_proto=True, boundary_loss=True, thermal_aug=True), pretrained=True, close_mosaic=15
    ),
}
