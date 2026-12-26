"""Propose human-review candidates from public BDD training images only.

The VLM output is NOT a training label or a driving decision. The queue must
be reviewed against visible ego-lane markings and independently grouped
before any training/evaluation.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "Qwen/Qwen3.5-9B"
PROMPT = """The image is a recorded dashboard view. Inspect the lane directly
occupied by the camera car near the bottom center. Find ONLY an explicit
painted directional arrow or a lane-specific posted direction sign applying
to that exact lane. Do not use the color of a traffic light, vehicle behavior,
or infer a direction from an adjacent lane. If a marking is obscured, missing,
belongs to another lane or the camera's lane is unclear, answer UNKNOWN.
A lane permitting multiple movements is MULTIPLE. No driving advice.
Reply exactly in this format:
LABEL: LEFT|RIGHT|STRAIGHT|MULTIPLE|UNKNOWN; EVIDENCE: what and where."""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--day", type=int, default=240)
    parser.add_argument("--night", type=int, default=60)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    candidates = args.out / "review"
    candidates.mkdir(exist_ok=True)
    rows = [
        r
        for r in json.loads((args.pack / "train.json").read_text())
        if r["domain"] == "bdd" and r["source_split"] == "train"
    ]
    random.Random(4821).shuffle(rows)
    seen, sample = set(), []
    for tod, n in (("daytime", args.day), ("night", args.night)):
        count = 0
        for r in rows:
            prefix = r["image_id"].split("-")[0]
            if r["timeofday"] != tod or prefix in seen:
                continue
            sample.append(r)
            seen.add(prefix)
            count += 1
            if count == n:
                break
    proc = AutoProcessor.from_pretrained(MODEL, revision=args.revision)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL,
        revision=args.revision,
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=False,
    ).eval()
    with (args.out / "proposals.jsonl").open("w") as result:
        for i, row in enumerate(sample):
            im = Image.open(args.pack / "images" / row["path"]).convert("RGB")
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": im},
                        {"type": "text", "text": PROMPT},
                    ],
                }
            ]
            inp = proc.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=False,
            ).to(model.device)
            with torch.inference_mode():
                output = model.generate(**inp, max_new_tokens=90, do_sample=False)
            reply = proc.batch_decode(
                output[:, inp["input_ids"].shape[1] :], skip_special_tokens=True
            )[0]
            match = re.search(r"LABEL:\s*(LEFT|RIGHT|STRAIGHT|MULTIPLE|UNKNOWN)\b", reply, re.I)
            label = match.group(1).upper() if match else "UNPARSEABLE"
            item = {
                "image_id": row["image_id"],
                "path": row["path"],
                "image_sha256": row["sha256"],
                "timeofday": row["timeofday"],
                "predicted_movement": label,
                "response": reply,
                "verified_movement": None,
                "location_cluster": None,
                "status": "NEEDS_REVIEW" if label in ("LEFT", "RIGHT", "MULTIPLE") else "SCREENED",
            }
            result.write(json.dumps(item) + "\n")
            result.flush()
            if item["status"] == "NEEDS_REVIEW":
                # Private review only: do not publish the image or promote the label.
                im.thumbnail((960, 540))
                im.save(candidates / (row["image_id"] + ".jpg"), quality=85)
            if (i + 1) % 20 == 0:
                print("SCREENED", i + 1, "/", len(sample), flush=True)
    print("SCREEN COMPLETE", len(sample), flush=True)


if __name__ == "__main__":
    main()
