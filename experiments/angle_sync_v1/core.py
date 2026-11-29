"""Blind RGB template reader. No original, latent, attack angle or CEG imports."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def rotate_field(field, degrees):
    """PIL counterclockwise positive, same convention as RGB attacks."""
    return np.asarray(Image.fromarray(np.asarray(field, np.float32)).rotate(
        float(degrees), resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0), dtype=np.float32)


def template_bank(cfg, wrong_identity=False):
    """Three distinct public codes for one identity, each at canonical orientation."""
    size = cfg["patch_size"]
    window = np.outer(np.hanning(size), np.hanning(size))
    bank = []
    for index, _ in enumerate(cfg["channel_angles"]):
        seed = cfg["template_seed"] + 1009 * index + (1000003 if wrong_identity else 0)
        noise = np.random.default_rng(seed).standard_normal((size, size))
        field = (gaussian_filter(noise, 0.8) - gaussian_filter(noise, 2.2)) * window
        field -= window * (field.sum() / window.sum())
        field /= np.sqrt(np.mean(field ** 2))
        bank.append(field.astype(np.float32))
    return np.stack(bank)


def reference_field(cfg):
    """Physical pre-orientation is minus the represented attack angle."""
    fields = [rotate_field(code, -angle) for code, angle in zip(template_bank(cfg), cfg["channel_angles"])]
    patch = np.sum(fields, axis=0)
    patch *= cfg["target_patch_rms"] / np.sqrt(np.mean(patch ** 2))
    n, p = cfg["image_size"], cfg["patch_size"]
    start = (n - p) // 2
    canvas = np.zeros((n, n), np.float32)
    canvas[start:start+p, start:start+p] = patch
    return canvas


def highpass(value, sigma):
    return value - gaussian_filter(value, sigma, mode="reflect")


def ncc_map(image_feature, template):
    """Zero-mean normalized correlation over every valid image location."""
    template = template.astype(np.float64) - float(template.mean())
    kernel = np.ones(template.shape, np.float64)
    count = template.size
    local_sum = fftconvolve(image_feature, kernel, mode="valid")
    local_sq = fftconvolve(image_feature ** 2, kernel, mode="valid")
    variance = np.maximum(local_sq - local_sum ** 2 / count, 0)
    numerator = fftconvolve(image_feature, template[::-1, ::-1], mode="valid")
    denominator = np.sqrt(variance * np.sum(template ** 2))
    return np.clip(np.divide(numerator, denominator, out=np.zeros_like(numerator),
                             where=denominator > 1e-10), -1, 1)


def detect(rgb, cfg):
    """Pure blind API: RGB + public config only. No center restriction or rotation search."""
    pixels = np.asarray(rgb)
    n = cfg["image_size"]
    if pixels.dtype != np.uint8 or pixels.shape != (n, n, 3):
        raise ValueError("Reader requires exact-size uint8 RGB")
    gray = pixels.astype(np.float64).mean(axis=2) / 255.0
    feature = highpass(gray, cfg["highpass_sigma"])
    responses = []
    for wrong in (False, True):
        for code, angle in zip(template_bank(cfg, wrong), cfg["channel_angles"]):
            template = highpass(code.astype(np.float64), cfg["highpass_sigma"])
            scores = ncc_map(feature, template)
            row, col = np.unravel_index(np.argmax(scores), scores.shape)
            offset = (cfg["patch_size"] - 1) / 2
            responses.append({"identity": "wrong" if wrong else "target", "angle_label": angle,
                              "score": float(scores[row, col]), "x": float(col + offset),
                              "y": float(row + offset)})
    target = sorted((x for x in responses if x["identity"] == "target"), key=lambda x: -x["score"])
    wrong = max(x["score"] for x in responses if x["identity"] == "wrong")
    best = target[0]
    # A proposal, not a watermark verdict, geometric uniqueness proof or calibrated FPR.
    accepted = best["score"] >= cfg["score_threshold"] and best["score"] - wrong >= cfg["identity_margin"]
    return {"responses": responses, "proposal": dict(best), "proposal_accepted": bool(accepted),
            "wrong_identity_max": float(wrong), "channel_gap": float(best["score"] - target[1]["score"])}


def attack(rgb, degrees):
    """Center rotation, fixed canvas, bilinear, black fill. No crop in phase one."""
    return np.asarray(Image.fromarray(rgb).rotate(float(degrees), Image.Resampling.BILINEAR,
                      expand=False, fillcolor=(0, 0, 0)), dtype=np.uint8)


def quality(clean, marked, cfg):
    error = (marked.astype(np.float64) - clean.astype(np.float64)) / 255
    n, p = cfg["image_size"], cfg["patch_size"]
    start = (n-p)//2
    mse = float(np.mean(error ** 2))
    local = float(np.mean(error[start:start+p, start:start+p] ** 2))
    # Finite ceiling is explicitly a reporting convention for byte-identical images.
    return {"psnr_db": float(-10*np.log10(max(mse, 1e-12))),
            "patch_psnr_db": float(-10*np.log10(max(local, 1e-12))),
            "max_rgb_change": int(np.abs(marked.astype(int)-clean.astype(int)).max()),
            "byte_identical": bool(mse == 0), "psnr_pass": bool(mse <= 10 ** (-cfg["psnr_min_db"]/10))}


def evaluate_source(clean, marked, cfg, source_id):
    """Truth is introduced ONLY here, after calls to the pure detector."""
    rows = []
    center = (cfg["image_size"]-1)/2
    for arm, rgb in (("unmarked", clean), ("marked", marked)):
        for theta in cfg["attack_angles"]:
            result = detect(attack(rgb, theta), cfg)
            proposal = result["proposal"]
            loc_error = float(np.hypot(proposal["x"]-center, proposal["y"]-center))
            nearest_distance = min(abs(theta-a) for a in cfg["channel_angles"])
            nearest = [a for a in cfg["channel_angles"] if abs(theta-a) == nearest_distance]
            rows.append({"source_id": source_id, "arm": arm, "attack_angle": theta,
                         **result, "localization_error_px": loc_error,
                         "nearest_channel_correct": proposal["angle_label"] in nearest,
                         "coarse_angle_error_deg": abs(proposal["angle_label"]-theta),
                         "correct_proposal": bool(result["proposal_accepted"] and
                             loc_error <= cfg["localization_tolerance_px"] and proposal["angle_label"] in nearest)})
    curves = []
    for channel in cfg["channel_angles"]:
        values = []
        for row in rows:
            if row["arm"] == "marked":
                response = next(x for x in row["responses"] if x["identity"] == "target" and x["angle_label"] == channel)
                values.append((response["score"], row["attack_angle"], response))
        score, theta, response = max(values, key=lambda x: x[0])
        curves.append({"channel": channel, "peak_attack_angle": theta, "peak_score": score,
                       "peak_error_deg": abs(theta-channel),
                       "peak_localization_error_px": float(np.hypot(response["x"]-center, response["y"]-center))})
    clean_row = next(r for r in rows if r["arm"] == "marked" and r["attack_angle"] == 0)
    q = quality(clean, marked, cfg)
    gate = bool(q["psnr_pass"] and clean_row["correct_proposal"] and all(
        c["peak_error_deg"] <= cfg["peak_tolerance_deg"] and c["peak_localization_error_px"] <= cfg["localization_tolerance_px"]
        and c["peak_score"] >= cfg["score_threshold"] for c in curves))
    return {"source_id": source_id, "quality": q, "curves": curves, "rows": rows,
            "engineering_gate_pass": gate, "visual_quality_review": "pending_user_review"}
