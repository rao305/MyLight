"""Zero-shot offline visual-label diagnostic, not a model-generated truth set."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "Qwen/Qwen3.5-9B"
PROMPT = """Look at the lane occupied by the camera vehicle, not adjacent lanes.
What movement is EXPLICITLY indicated by visible road arrows or lane-specific signs?
Report LEFT, RIGHT, STRAIGHT, MULTIPLE, or UNKNOWN. If markings/signs are missing,
unreadable, ambiguous, or for another lane, answer UNKNOWN. Do not infer from
other cars, green lights, or what a driver might choose. This is offline image
annotation, not advice on whether to drive. Respond using one line:
LABEL: <label>; EVIDENCE: <visible marking or why unknown>."""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--images-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--revision", required=True)
    a = p.parse_args()
    rows = json.loads(a.manifest.read_text())["rows"]
    groups = {}
    for row in rows:
        groups.setdefault((row["movement"], row["cluster"]), []).append(row)
    sample = []
    for label in ("LEFT", "RIGHT", "STRAIGHT", "UNKNOWN"):
        eligible = sorted(k for k in groups if k[0] == label)
        for k in eligible[: 20 if label in ("LEFT", "RIGHT") else 10]:
            values = sorted(groups[k], key=lambda r: r["file"])
            sample.append(values[len(values) // 2])
    proc = AutoProcessor.from_pretrained(MODEL, revision=a.revision)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, revision=a.revision, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=False
    ).eval()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    output = []
    for i, row in enumerate(sample):
        im = Image.open(a.images_root / row["file"]).convert("RGB")
        msgs = [
            {
                "role": "user",
                "content": [{"type": "image", "image": im}, {"type": "text", "text": PROMPT}],
            }
        ]
        inp = proc.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        ).to(model.device)
        start = time.monotonic()
        with torch.inference_mode():
            tokens = model.generate(**inp, max_new_tokens=90, do_sample=False)
        gen = proc.batch_decode(tokens[:, inp["input_ids"].shape[1] :], skip_special_tokens=True)[0]
        match = re.search(r"LABEL:\s*(LEFT|RIGHT|STRAIGHT|MULTIPLE|UNKNOWN)\b", gen, re.I)
        pred = match.group(1).upper() if match else "UNPARSEABLE"
        output.append(
            {
                "file": row["file"],
                "cluster": row["cluster"],
                "movement": row["movement"],
                "prediction": pred,
                "response": gen,
                "seconds": time.monotonic() - start,
            }
        )
        a.out.write_text(
            json.dumps(
                {
                    "scope": (
                        "one frame per class/location from corrected development set; "
                        "topology and visible-marking labels may disagree; not ground truth"
                    ),
                    "model": MODEL,
                    "revision": a.revision,
                    "prompt": PROMPT,
                    "rows": output,
                    "counts": dict(Counter(x["prediction"] for x in output)),
                },
                indent=2,
            )
        )
        print(i + 1, len(sample), row["movement"], pred, gen[:140], flush=True)
    print("VLM AUDIT COMPLETE", flush=True)


if __name__ == "__main__":
    main()
