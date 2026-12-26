"""Research-only recognition of annotated visible markings in CeyMo.

Ground-truth crops are provided; this does not detect arrows, establish ego-lane
ownership, or measure MyLight end-to-end recall. Official test stays untouched
until model/regularization selection on train/validation.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50

CLASSES = (
    "left_arrow",
    "right_arrow",
    "straight_arrow",
    "straight_left_arrow",
    "straight_right_arrow",
    "other",
)


def group_id(name):
    return re.sub(r"[A-Za-z]+$", "", Path(name).stem)


def xml_names(path):
    with zipfile.ZipFile(path) as archive:
        return sorted(
            n for n in archive.namelist() if "/bbox_annotations/" in n and n.endswith(".xml")
        )


def load_crops(path, names):
    images, labels, hashes = [], [], set()
    label_map = {
        "LA": "left_arrow",
        "RA": "right_arrow",
        "SA": "straight_arrow",
        "SLA": "straight_left_arrow",
        "SRA": "straight_right_arrow",
    }
    with zipfile.ZipFile(path) as archive:
        for name in names:
            annotation = ET.fromstring(archive.read(name))
            root = name.split("/")[0]
            raw = archive.read(root + "/images/" + annotation.findtext("filename"))
            hashes.add(hashlib.sha256(raw).hexdigest())
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            w, h = im.size
            for obj in annotation.findall("object"):
                box = obj.find("bndbox")
                x, y, x2, y2 = [float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
                bw, bh = x2 - x, y2 - y
                if min(bw, bh) < 5:
                    continue
                px, py = 0.12 * bw, 0.12 * bh
                crop = im.crop((max(0, x - px), max(0, y - py), min(w, x2 + px), min(h, y2 + py)))
                images.append(np.array(crop.resize((160, 160), Image.Resampling.BILINEAR)))
                labels.append(CLASSES.index(label_map.get(obj.findtext("name"), "other")))
    return images, np.asarray(labels), hashes


def hog_features(images):
    from skimage.feature import hog

    return np.stack(
        [
            hog(
                cv2.cvtColor(cv2.resize(x, (96, 96)), cv2.COLOR_RGB2GRAY),
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                block_norm="L2-Hys",
            )
            for x in images
        ]
    )


def resnet_features(images):
    torch.set_num_threads(6)
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = torch.nn.Identity()
    model.eval()
    preprocess = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    features = []
    with torch.inference_mode():
        for i in range(0, len(images), 48):
            batch = torch.stack([preprocess(x) for x in images[i : i + 48]])
            features.append(model(batch).numpy())
            if (i // 48) % 10 == 0:
                print("FEATURES", i, "/", len(images), flush=True)
    return np.concatenate(features)


def score(y, pred):
    report = classification_report(
        y,
        pred,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": report["accuracy"],
        "macro_f1": report["macro avg"]["f1-score"],
        "classes": {c: report[c] for c in CLASSES},
        "confusion": confusion_matrix(y, pred, labels=list(range(len(CLASSES)))).tolist(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archives", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ridge-only", action="store_true", help="Fast linear head for frozen features")
    p.add_argument("--hog-only", action="store_true", help="Reproduce portable HOG baseline")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    train_zip, test_zip = (a.archives / f"{s}.zip" for s in ("train", "test"))
    train_names, test_names = xml_names(train_zip), xml_names(test_zip)
    test_groups = {group_id(n) for n in test_names}
    overlap = {group_id(n) for n in train_names} & test_groups
    train_names = [n for n in train_names if group_id(n) not in overlap]
    groups = sorted({group_id(n) for n in train_names})
    random.Random(305).shuffle(groups)
    val_groups = set(groups[: round(len(groups) * 0.15)])
    val_names = [n for n in train_names if group_id(n) in val_groups]
    train_names = [n for n in train_names if group_id(n) not in val_groups]
    packs = {}
    for split, archive, names in (
        ("train", train_zip, train_names),
        ("validation", train_zip, val_names),
        ("test", test_zip, test_names),
    ):
        images, y, hashes = load_crops(archive, names)
        packs[split] = (images, y, hashes)
        print(split, len(names), len(images), dict(Counter(y)), flush=True)
    for a1, a2 in (("train", "validation"), ("train", "test"), ("validation", "test")):
        assert not packs[a1][2] & packs[a2][2], "Exact-image leakage"
    report = {
        "scope": (
            "CeyMo annotated marking crops (oracle crop); Sri Lanka, "
            "not US ego movement, no deployment"
        ),
        "classes": CLASSES,
        "excluded_overlap_filename_groups": sorted(overlap),
        "split_rule": (
            "Official test; exclude shared numeric stems from training; "
            "group validation by numeric stem"
        ),
        "split_image_counts": {
            "train": len(train_names),
            "validation": len(val_names),
            "test": len(test_names),
        },
        "archive_sha256": {
            x.name: hashlib.file_digest(x.open("rb"), "sha256").hexdigest()
            for x in (train_zip, test_zip)
        },
        "models": {},
        "counts": {
            k: {CLASSES[i]: int((v[1] == i).sum()) for i in range(len(CLASSES))}
            for k, v in packs.items()
        },
    }
    candidates_to_run = (
        (("ResNet50_Ridge", resnet_features),)
        if a.ridge_only
        else (("HOG_SVM", hog_features), ("ResNet50_SVM", resnet_features))
    )
    if a.hog_only:
        candidates_to_run = (("HOG_SVM", hog_features),)
    for name, feature in candidates_to_run:
        x = {k: feature(v[0]) for k, v in packs.items()}
        candidates = []
        for c in (1.0, 10.0, 100.0) if a.ridge_only else (0.01, 0.1, 1.0):
            head = (
                RidgeClassifier(
                    alpha=c, class_weight="balanced", solver="lsqr", max_iter=300, tol=1e-3
                )
                if a.ridge_only
                else LinearSVC(
                    C=c, class_weight="balanced", dual="auto", max_iter=3000, random_state=305
                )
            )
            model = make_pipeline(StandardScaler(), head)
            model.fit(x["train"], packs["train"][1])
            val = score(packs["validation"][1], model.predict(x["validation"]))
            candidates.append((val["macro_f1"], c, model, val))
        _, c, model, val = max(candidates, key=lambda p: (p[0], -p[1]))
        test = score(packs["test"][1], model.predict(x["test"]))
        report["models"][name] = {
            "alpha" if a.ridge_only else "C": c,
            "validation": val,
            "test": test,
        }
        print(name, "val", val["macro_f1"], "test", test["macro_f1"], flush=True)
        (a.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        import joblib

        joblib.dump(model, a.out / (name + "_arrow_classifier.joblib"))


if __name__ == "__main__":
    main()
