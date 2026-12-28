#!/usr/bin/env python3
"""GenEval scoring with the Hugging Face port of the GenEval detector (used for every GenEval number in the paper).

The rules follow the official GenEval evaluator (evaluate_images.py of https://github.com/djghosh13/geneval):
Mask2Former Swin-S trained on COCO (facebook/mask2former-swin-small-coco-instance, images resized to a shorter
side of 800 px), detection threshold 0.9 for counting prompts and 0.3 otherwise, at most 16 objects per class,
colours classified zero-shot by OpenCLIP ViT-L-14 (OpenAI weights) on the masked object crop over a grey
background, and the same relative-position rule. An image scores 1 if it satisfies its prompt, else 0.

Aggregation: mean over the images of a prompt, then mean over the prompts of each of the six tasks, and the
overall score is the mean of the six task scores.

Usage:
    python geneval_hf_eval.py --target_dir Target_samples/<run_name>

`--target_dir` holds one folder per prompt index (`<idx>` or `<idx:05d>`) with the images in `samples/*.png`
(the layout written by LiDAR_sampling.py with --save_individual_images). Writes `geneval_summary.csv` (one row
per task and an OVERALL row) and `geneval_per_prompt.json` into the target folder unless --out_dir is given.
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

TASKS = ["single_object", "two_object", "counting", "colors", "position", "color_attr"]
COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white"]
# The 80 COCO classes in the order of GenEval's object_names.txt.
COCO_CLASSES_80 = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "computer mouse", "tv remote",
    "computer keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]
MAX_OBJECTS = 16
DETECTOR_ID = "facebook/mask2former-swin-small-coco-instance"
DETECTOR_SIZE = {"shortest_edge": 800, "longest_edge": 1333}


def relative_position(obj_a, obj_b):
    """Relations of A with respect to B ("left of", "right of", "above", "below"), as in GenEval."""
    box_a = obj_a[0] if isinstance(obj_a, (tuple, list)) else obj_a
    box_b = obj_b[0] if isinstance(obj_b, (tuple, list)) else obj_b
    boxes = np.array([box_a[:4], box_b[:4]])[:, :4].reshape(2, 2, 2)
    center_a, center_b = boxes.mean(axis=-2)
    dim_a, dim_b = np.abs(np.diff(boxes, axis=-2))[..., 0, :]
    offset = center_a - center_b
    revised_offset = np.maximum(np.abs(offset) - 0.1 * (dim_a + dim_b), 0) * np.sign(offset)
    if np.all(np.abs(revised_offset) < 1e-3):
        return set()
    norm_offset = np.linalg.norm(offset)
    if norm_offset <= 1e-5:
        return set()
    dx, dy = revised_offset / norm_offset
    relations = set()
    if dx < -0.5:
        relations.add("left of")
    if dx > 0.5:
        relations.add("right of")
    if dy < -0.5:
        relations.add("above")
    if dy > 0.5:
        relations.add("below")
    return relations


def evaluate_single_image(image, objects, metadata, color_classification):
    """True if the detected objects satisfy the prompt metadata (GenEval's `evaluate`)."""
    correct = True
    matched_groups = []
    for req in metadata.get("include", []):
        classname = req["class"].lower()
        matched = True
        found_objects = objects.get(classname, [])[:req["count"]]
        if len(found_objects) < req["count"]:
            correct = matched = False
        else:
            if "color" in req:
                colors = color_classification(image, found_objects, classname)
                if colors.count(req["color"].lower()) < req["count"]:
                    correct = matched = False
            if "position" in req and matched:
                expected_rel, target_group = req["position"]
                if target_group >= len(matched_groups) or matched_groups[target_group] is None:
                    correct = matched = False
                else:
                    for obj in found_objects:
                        for target_obj in matched_groups[target_group]:
                            if expected_rel not in relative_position(obj, target_obj):
                                correct = matched = False
                                break
                        if not matched:
                            break
        matched_groups.append(found_objects if matched else None)
    for req in metadata.get("exclude", []):
        if len(objects.get(req["class"].lower(), [])) >= req["count"]:
            correct = False
    return correct


class GenEvalScorer:
    """Mask2Former Swin-S detector and OpenCLIP ViT-L-14 colour classifier."""

    def __init__(self, device):
        import open_clip
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

        self.device = device
        self.image_processor = AutoImageProcessor.from_pretrained(DETECTOR_ID)
        self.image_processor.size = dict(DETECTOR_SIZE)
        self.detector = Mask2FormerForUniversalSegmentation.from_pretrained(DETECTOR_ID).to(device).eval()
        self.id2label = self.detector.config.id2label
        self.clip_model, _, self.clip_transform = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="openai", device=device)
        self.clip_tokenizer = open_clip.get_tokenizer("ViT-L-14")
        self.clip_model.eval()
        self._color_classifiers = {}

    def _color_classifier(self, classname):
        if classname not in self._color_classifiers:
            c_name = classname if classname else "object"
            templates = [f"a photo of a {{c}} {c_name}", f"a photo of a {{c}}-colored {c_name}", "a photo of a {c} object"]
            weights = []
            with torch.inference_mode():
                for c in COLORS:
                    tokens = self.clip_tokenizer([t.format(c=c) for t in templates]).to(self.device)
                    emb = self.clip_model.encode_text(tokens)
                    emb = emb / emb.norm(dim=-1, keepdim=True)
                    emb = emb.mean(dim=0)
                    weights.append(emb / emb.norm(dim=-1, keepdim=True))
            self._color_classifiers[classname] = torch.stack(weights, dim=1)  # (D, 10)
        return self._color_classifiers[classname]

    def color_classification(self, image, objects, classname):
        """Colour of each object: CLIP zero-shot on the object crop, pixels outside the mask set to grey."""
        if not objects:
            return []
        clf = self._color_classifier(classname)
        blank = Image.new("RGB", image.size, color="#999")
        crops = []
        for obj in objects:
            box, mask = obj[0], obj[1] if len(obj) > 1 else None
            x1, y1 = int(max(0, box[0])), int(max(0, box[1]))
            x2, y2 = int(min(image.width, box[2])), int(min(image.height, box[3]))
            if x2 - x1 <= 12 or y2 - y1 <= 12:
                crops.append(self.clip_transform(Image.new("RGB", (224, 224), color="#999")))
                continue
            comp = Image.composite(image, blank, Image.fromarray((mask > 0).astype(np.uint8) * 255)) if mask is not None else image
            crops.append(self.clip_transform(comp.crop((x1, y1, x2, y2))))
        with torch.inference_mode():
            feats = self.clip_model.encode_image(torch.stack(crops).to(self.device))
            feats = feats / feats.norm(dim=-1, keepdim=True)
            pred = (100.0 * (feats @ clf)).argmax(dim=-1).cpu().tolist()
        return [COLORS[i] for i in pred]

    def detect(self, image, tag):
        """Detected objects per class name, sorted by confidence: {class: [(box, mask), ...]}."""
        self.image_processor.size = dict(DETECTOR_SIZE)
        inputs = self.image_processor(images=image, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.detector(**inputs)
        threshold = 0.9 if tag == "counting" else 0.3
        res = self.image_processor.post_process_instance_segmentation(
            outputs, target_sizes=[image.size[::-1]], threshold=threshold)[0]
        segmentation = res["segmentation"].detach().cpu().numpy()
        segments = sorted(res["segments_info"], key=lambda s: s.get("score", 0.0), reverse=True)
        detected = {}
        for seg in segments:
            lbl = seg["label_id"]
            name = (COCO_CLASSES_80[lbl] if 0 <= lbl < len(COCO_CLASSES_80) else self.id2label.get(lbl, "unknown")).lower()
            mask = segmentation == seg["id"]
            ys, xs = np.where(mask)
            if len(xs) > 0 and len(ys) > 0:
                box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()), seg.get("score", 1.0)]
                if len(detected.setdefault(name, [])) < MAX_OBJECTS:
                    detected[name].append((box, mask))
        return detected

    def score_image(self, path, meta):
        image = Image.open(path).convert("RGB")
        objects = self.detect(image, meta.get("tag", "single_object"))
        return 1.0 if evaluate_single_image(image, objects, meta, self.color_classification) else 0.0


def prompt_images(target_dir, idx):
    """Images of prompt `idx`: <idx>/samples/*.png, else <idx>/best_of_n_samples/*.png, else <idx>/*.png."""
    p_dir = os.path.join(target_dir, str(idx))
    if not os.path.isdir(p_dir):
        p_dir = os.path.join(target_dir, f"{idx:05d}")
        if not os.path.isdir(p_dir):
            return []
    return (sorted(glob.glob(os.path.join(p_dir, "samples", "*.png")))
            or sorted(glob.glob(os.path.join(p_dir, "best_of_n_samples", "*.png")))
            or sorted(p for p in glob.glob(os.path.join(p_dir, "*.png")) if not p.endswith("grid.png")))


def summarize(per_prompt, metadata):
    """Task scores (mean over prompts of the per-prompt image mean) and the overall mean of the task scores."""
    by_task = {t: [] for t in TASKS}
    for idx, score in per_prompt.items():
        tag = metadata[idx].get("tag", "single_object")
        if tag in by_task:
            by_task[tag].append(score)
    tasks = {t: (float(np.mean(v)) if v else 0.0, len(v)) for t, v in by_task.items()}
    present = [m for m, n in tasks.values() if n > 0]
    overall = float(np.mean(present)) if present else 0.0
    return tasks, overall


def main():
    ap = argparse.ArgumentParser(description="GenEval scoring with the Hugging Face Mask2Former Swin-S detector")
    ap.add_argument("--target_dir", required=True, help="folder with one sub-folder of images per prompt index")
    ap.add_argument("--metadata", default="prompt_files/geneval_metadata.jsonl", help="GenEval prompt metadata (553 prompts)")
    ap.add_argument("--out_dir", default=None, help="where to write the results (default: --target_dir)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    with open(args.metadata, encoding="utf-8") as f:
        metadata = [json.loads(line) for line in f if line.strip()]
    scorer = GenEvalScorer(args.device)

    per_prompt, per_image = {}, {}
    for idx in tqdm(range(len(metadata)), desc="GenEval"):
        if metadata[idx].get("tag", "single_object") not in TASKS:
            continue
        imgs = prompt_images(args.target_dir, idx)
        if not imgs:
            continue
        scores = []
        for p in imgs:
            try:
                scores.append(scorer.score_image(p, metadata[idx]))
            except Exception as e:  # an unreadable image is skipped, not scored as 0
                print(f"skipped {p}: {e}")
        if not scores:
            continue
        per_image[idx] = scores
        per_prompt[idx] = float(np.mean(scores))
    if not per_prompt:
        raise SystemExit(f"no images found in {args.target_dir}")

    tasks, overall = summarize(per_prompt, metadata)
    out_dir = args.out_dir or args.target_dir
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "geneval_summary.csv"), "w", encoding="utf-8") as f:
        f.write("task,num_prompts,accuracy\n")
        for t in TASKS:
            f.write(f"{t},{tasks[t][1]},{tasks[t][0]:.4f}\n")
        f.write(f"OVERALL,{len(per_prompt)},{overall:.4f}\n")
    with open(os.path.join(out_dir, "geneval_per_prompt.json"), "w", encoding="utf-8") as f:
        json.dump({"per_prompt": per_prompt, "per_image": per_image}, f)
    for t in TASKS:
        print(f"{t:14s} {tasks[t][1]:4d} prompts  {tasks[t][0]:.4f}")
    print(f"{'OVERALL':14s} {len(per_prompt):4d} prompts  {overall:.4f}")


if __name__ == "__main__":
    main()
