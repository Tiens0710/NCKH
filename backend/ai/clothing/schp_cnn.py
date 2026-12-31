"""Inference for the CFPD whole-person + SCHP + masked CNN experiment."""
from pathlib import Path
import hashlib
import importlib
import sys
from urllib.request import urlretrieve

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .clothing_colors import COLOR_LABELS

METHOD = "schp_predicted_mask_cnn"
GROUPS = [[i for i in range(20) if i not in (5, 7, 9, 12)], [5, 7], [9, 12]]
SCHP_REVISION = "24a6952918a8c6168b89ae32ad61e7e447e3987b"

def color_model(n):
    layers = []
    channels = 4
    for width in (32, 64, 96, 128):
        layers += [nn.Conv2d(channels, width, 3, padding=1, bias=False),
                   nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(2)]
        channels = width
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Dropout(.2), nn.Linear(channels, n))


def garment_tensor(rgb, mask):
    weight = cv2.resize(mask.astype(np.float32), (96, 96), interpolation=cv2.INTER_AREA)
    pixels = cv2.resize(rgb.astype(np.float32)/255 * mask[:, :, None],
                        (96, 96), interpolation=cv2.INTER_AREA)
    pixels = np.divide(pixels, np.maximum(weight[:, :, None], 1e-6))
    pixels = (pixels-.5)*2*(weight[:, :, None]>.25)
    return torch.from_numpy(np.concatenate([pixels, weight[:, :, None]], axis=2).transpose(2,0,1).copy())


def load_parser_source(root):
    root = Path(root).resolve()
    base = f"https://huggingface.co/spaces/zhengchong/CatVTON/resolve/{SCHP_REVISION}/model/SCHP/"
    directory = root / "model/SCHP"
    for name in ("__init__.py", "networks/__init__.py", "networks/AugmentCE2P.py", "utils/transforms.py"):
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            temporary = path.with_suffix(".partial")
            urlretrieve(base + name, temporary)
            temporary.replace(path)
    (root / "model/__init__.py").touch()
    sys.path.insert(0, str(root))
    networks = importlib.import_module("model.SCHP.networks")
    transforms = importlib.import_module("model.SCHP.utils.transforms")
    if root not in Path(networks.__file__).resolve().parents:
        raise RuntimeError("SCHP module is already loaded from a different source directory")
    return networks, transforms.get_affine_transform


def match_person_instances(result, boxes, min_iou=.50, ambiguity_margin=.10):
    """Match RF-DETR boxes to unique segmentation instances; abstain on ambiguity."""
    indices = torch.where((result["labels"] == 1) & (result["scores"] >= .5))[0]
    assigned = [None] * len(boxes)
    if not len(indices) or not len(boxes):
        return assigned
    candidates = result["boxes"][indices].detach().cpu().numpy()
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    low = np.maximum(boxes[:, None, :2], candidates[None, :, :2])
    high = np.minimum(boxes[:, None, 2:], candidates[None, :, 2:])
    intersection = np.maximum(high-low, 0).prod(axis=2)
    area = np.maximum(boxes[:, 2:]-boxes[:, :2], 0).prod(axis=1)
    other_area = np.maximum(candidates[:, 2:]-candidates[:, :2], 0).prod(axis=1)
    iou = intersection / np.maximum(area[:, None]+other_area[None, :]-intersection, 1e-6)
    for row in range(len(boxes)):
        col = int(iou[row].argmax())
        score = iou[row, col]
        rival_matches = np.delete(iou[row], col)
        rival_people = np.delete(iou[:, col], row)
        if (score < min_iou or (rival_matches.size and score-rival_matches.max() < ambiguity_margin)
                or (rival_people.size and score-rival_people.max() < ambiguity_margin)):
            continue
        assigned[row] = int(indices[col])
    return assigned


def crop_visible_fabric(rgb, mask):
    """Use the tight bounding rectangle of the actual visible mask."""
    if not mask.any():
        return rgb[:0, :0], mask[:0, :0]
    y, x = np.where(mask)
    region = np.s_[y.min():y.max()+1,x.min():x.max()+1]
    return rgb[region], mask[region]


class SCHPColorAnalyzer:
    """Returns one upper/lower result for each person box in input order."""

    def __init__(self, schp_checkpoint, cnn_checkpoint, device="auto", source_dir=None):
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                                   "cpu" if device == "auto" else device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("SCHP/CNN configured for CUDA but no GPU is available")
        networks, self.affine = load_parser_source(source_dir or Path.home()/".cache/campus-schp"/SCHP_REVISION)
        self.parser = networks.init_model("resnet101", num_classes=20, pretrained=None)
        self.parser.load_state_dict(torch.load(schp_checkpoint, map_location="cpu", weights_only=True), strict=True)
        self.parser.to(self.device).eval()
        saved = torch.load(cnn_checkpoint, map_location="cpu", weights_only=True)
        self.labels = saved["labels"]
        self.mask_policy = saved.get("mask_policy", {"upper":"pre","lower":"pre"})
        if set(self.mask_policy)!={"upper","lower"} or not set(self.mask_policy.values())<={"raw","post","pre"}:
            raise ValueError("Invalid trained mask policy")
        if len(set(self.labels)) != len(self.labels) or set(s.split("_",1)[0] for s in self.labels) != {"upper","lower"}:
            raise ValueError("CNN checkpoint has invalid upper/lower label mapping")
        if any("_" not in label or label.split("_",1)[1] not in COLOR_LABELS for label in self.labels):
            raise ValueError("CNN checkpoint contains unsupported color labels")
        self.cnn = color_model(len(self.labels))
        self.cnn.load_state_dict(saved["model"], strict=True)
        self.cnn.to(self.device).eval()
        from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights
        self.segmenter = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT).to(self.device).eval()
        def digest(path):
            with Path(path).open("rb") as handle:
                return hashlib.file_digest(handle, "sha256").hexdigest()
        self.metadata = {"method": METHOD, "schp_sha256": digest(schp_checkpoint),
                         "cnn_sha256": digest(cnn_checkpoint), "cnn_epoch": saved.get("epoch"),
                         "person_mask": "maskrcnn_resnet50_fpn_v2", "mask_threshold": .5,
                         "labels": self.labels,
                         "training_preprocessing": saved.get("preprocessing", "legacy_gt_box"),
                         "mask_policy": self.mask_policy,
                         "inference_preprocessing": "tight_visible_mask_v1"}

    @torch.inference_mode()
    def parse(self, rgb, person, *, pre_mask=True, post_mask=True):
        h, w = rgb.shape[:2]
        if not person.any():
            return np.zeros((h,w), np.uint8)
        masked = rgb.copy()
        if pre_mask:
            masked[~person] = 0
        center = np.array([(w-1)/2, (h-1)/2], np.float32)
        scale = np.full(2, max(w-1,h-1), np.float32)
        transform = self.affine(center, scale, 0, [384,384])
        image = cv2.warpAffine(masked[:,:,::-1], transform, (384,384))
        image = (image.astype(np.float32)/255-np.array([.406,.456,.485],np.float32))/np.array([.225,.224,.229],np.float32)
        x = torch.from_numpy(image.transpose(2,0,1).copy())[None].to(self.device)
        logits = self.parser(x).float()
        grouped = torch.stack([logits[:, ids].logsumexp(dim=1) for ids in GROUPS], dim=1)
        grouped = F.interpolate(grouped, (384,384), mode="bilinear", align_corners=True)[0].permute(1,2,0).cpu().numpy()
        parsed = cv2.warpAffine(grouped, cv2.invertAffineTransform(transform), (w,h)).argmax(2).astype(np.uint8)
        if post_mask:
            parsed[~person] = 0
        return parsed

    @torch.inference_mode()
    def classify(self, rgb, mask, part):
        count = int(mask.sum())
        if count < 24:
            return {"name":"unknown","label":COLOR_LABELS["unknown"],"dominant_fraction":0.0,
                    "frame_quality":0.0,"mask_pixels":count,"model_score":None}
        fabric, visible = crop_visible_fabric(rgb, mask)
        logits = self.cnn(garment_tensor(fabric, visible)[None].to(self.device))[0]
        allowed = torch.tensor([label.startswith(part+"_") for label in self.labels],device=self.device)
        probabilities = logits.masked_fill(~allowed,-1e4).softmax(0)
        index = int(probabilities.argmax())
        name = self.labels[index].split("_",1)[1]
        # Keep legacy pixel-agreement field neutral; model probability is separate.
        return {"name":name,"label":COLOR_LABELS[name],"dominant_fraction":0.0,
                "model_score":float(probabilities[index]),"mask_pixels":count,
                "frame_quality":float(np.sqrt(count))}

    @torch.inference_mode()
    def describe(self, frame, boxes, backpack_mask=None, target_indices=None):
        """Segment once per frame, associate against all boxes, parse only due tracks."""
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1,4)
        selected = list(range(len(boxes))) if target_indices is None else list(target_indices)
        if not selected:
            return []
        h,w = frame.shape[:2]
        if backpack_mask is not None and (backpack_mask.shape != (h,w) or backpack_mask.dtype != np.bool_):
            raise ValueError("Backpack mask must match the frame")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb.copy()).permute(2,0,1).float().div(255).to(self.device)
        instances = self.segmenter([tensor])[0]
        matched = match_person_instances(instances, boxes)
        person_indices = torch.where((instances["labels"]==1)&(instances["scores"]>=.5))[0]
        person_masks = instances["masks"][person_indices,0]>=.5
        overlap = person_masks.sum(dim=0)>1
        output=[]
        for idx in selected:
            x,y,X,Y=np.clip([np.floor(boxes[idx,0]),np.floor(boxes[idx,1]),
                             np.ceil(boxes[idx,2]),np.ceil(boxes[idx,3])],0,[w,h,w,h]).astype(int)
            crop=rgb[y:Y,x:X]
            parsed=np.zeros(crop.shape[:2],np.uint8)
            if matched[idx] is not None and min(crop.shape[:2])>=4:
                person=((instances["masks"][matched[idx],0]>=.5)&~overlap)[y:Y,x:X].cpu().numpy()
                if person.any():
                    policies = getattr(self,"mask_policy",{"upper":"pre","lower":"pre"})
                    variants = {}
                    if "pre" in policies.values():
                        variants["pre"]=self.parse(crop,person,pre_mask=True,post_mask=True)
                    if {"raw","post"} & set(policies.values()):
                        raw=self.parse(crop,person,pre_mask=False,post_mask=False)
                        # Keep ownership safety: raw cannot use pixels claimed by another person.
                        other=(person_masks.sum(dim=0)>0)[y:Y,x:X].cpu().numpy() & ~person
                        raw[other]=0
                        variants["raw"]=raw
                        variants["post"]=np.where(person,raw,0)
                    for part,group in (("upper",1),("lower",2)):
                        parsed[variants[policies[part]]==group]=group
            upper=parsed==1
            if backpack_mask is not None:
                upper &= ~backpack_mask[y:Y,x:X]
            output.append({"method":METHOD,"approximate":True,"person_mask_matched":matched[idx] is not None,
                           "upper":self.classify(crop,upper,"upper"),"lower":self.classify(crop,parsed==2,"lower")})
        return output
