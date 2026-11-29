"""CPU engineering checks; these do not establish a writable SD3.5 channel."""
import ast
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import (attack, detect, evaluate_source, reference_field, rotate_field,
                  template_bank, ncc_map, atomic_json)
from runner import load_cfg, optimize_latent, record_files, verified, evaluation

pytestmark = pytest.mark.quick


@pytest.fixture
def cfg():
    return dict(load_cfg(), image_size=128, patch_size=48, optimization_steps=8, checkpoint_every=4)


def rgb_for_field(field, amplitude=1):
    return np.round(np.clip(.5 + amplitude*field[..., None], 0, 1)*255).astype(np.uint8).repeat(3, axis=2)


def test_rotation_sign_and_channel_identity(cfg):
    marked = rgb_for_field(reference_field(cfg), 3)
    for theta in cfg["channel_angles"]:
        result = detect(attack(marked, theta), cfg)
        assert result["proposal_accepted"]
        assert result["proposal"]["angle_label"] == theta
        assert abs(result["proposal"]["x"] - 63.5) <= 1
        assert abs(result["proposal"]["y"] - 63.5) <= 1


def test_reader_localizes_away_from_center(cfg):
    field = reference_field(cfg)
    # Exact integer translation with zero extension, no wrap.
    shifted = np.zeros_like(field)
    shifted[9:, 11:] = field[:-9, :-11]
    result = detect(rgb_for_field(shifted, 3), cfg)
    assert result["proposal"]["angle_label"] == 0
    assert abs(result["proposal"]["x"] - 74.5) <= 1
    assert abs(result["proposal"]["y"] - 72.5) <= 1


def test_constant_image_rejected(cfg):
    result = detect(np.full((128, 128, 3), 128, np.uint8), cfg)
    assert not result["proposal_accepted"]
    assert all(np.isfinite(r["score"]) for r in result["responses"])


def test_ncc_matches_direct_calculation():
    rng = np.random.default_rng(10)
    x, t = rng.normal(size=(15, 17)), rng.normal(size=(5, 4))
    result = ncc_map(x, t)
    for y, x0 in ((0, 0), (4, 5), (10, 13)):
        patch = x[y:y+5, x0:x0+4]
        a, b = patch-patch.mean(), t-t.mean()
        expected = (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())
        assert result[y, x0] == pytest.approx(expected, abs=1e-10)


def test_resume_exact_and_fixed_budget(cfg, tmp_path):
    torch.set_num_threads(2)
    z = torch.full((1, 3, 128, 128), .5)
    decoder = lambda x: x.clamp(0, 1)
    full = optimize_latent(z, decoder, cfg)
    cp = tmp_path/"state.pt"
    interrupted = optimize_latent(z, decoder, cfg, cp, "same", stop_after=4)
    resumed = optimize_latent(z, decoder, cfg, cp, "same")
    assert interrupted[-1] == 4 and resumed[-1] == 8
    assert torch.equal(full[2], resumed[2])
    assert np.array_equal(full[1], resumed[1])
    assert np.max(np.abs(full[1].astype(int)-full[0].astype(int))) > 0
    with pytest.raises(RuntimeError, match="identity"):
        optimize_latent(z, decoder, cfg, cp, "changed")


def test_no_target_does_not_pass(cfg):
    clean = np.full((128, 128, 3), 128, np.uint8)
    report = evaluate_source(clean, clean, cfg, "fixture")
    assert not report["engineering_gate_pass"]
    assert len(report["rows"]) == 2*len(cfg["attack_angles"])
    assert not any(r["correct_proposal"] for r in report["rows"])


def test_tamper_is_not_silently_reused(tmp_path):
    file = tmp_path/"data.bin"
    file.write_bytes(b"good")
    record_files(tmp_path, "manifest.json", [file])
    assert verified(tmp_path, "manifest.json")
    file.write_bytes(b"bad")
    with pytest.raises(RuntimeError, match="changed"):
        verified(tmp_path, "manifest.json")


def test_missing_units_stay_in_denominator(cfg, tmp_path):
    atomic_json(tmp_path/"run.json", {"identity": {"mode": "synthetic_engineering_only"}})
    result = evaluation(tmp_path, cfg)
    assert result["planned_sources"] == 4
    assert result["completed_sources"] == 0
    assert result["planned_marked_conditions"] == 52
    assert result["status"] == "incomplete"


def test_reader_boundary_and_no_legacy_imports():
    import inspect
    assert list(inspect.signature(detect).parameters) == ["rgb", "cfg"]
    for filename in ("core.py", "runner.py"):
        tree = ast.parse(Path(__file__).with_name(filename).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith(("cegwm", "governance"))
            if isinstance(node, ast.Import):
                assert all(not a.name.startswith(("cegwm", "governance")) for a in node.names)


def test_frozen_vae_checkpointing_keeps_latent_gradient():
    from diffusers import AutoencoderKL
    torch.set_num_threads(2)
    torch.manual_seed(1)
    vae = AutoencoderKL(block_out_channels=(16, 16),
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
        layers_per_block=1, norm_num_groups=8, latent_channels=4, sample_size=32)
    vae.eval().requires_grad_(False)
    vae.enable_gradient_checkpointing()
    z = torch.randn(1, 4, 16, 16, requires_grad=True)
    result = vae.decode(z).sample
    result.square().mean().backward()
    assert z.grad is not None and torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in vae.parameters())
