"""Behavioral tests for the ``realesrgan_jax.cli`` subcommands."""

import json
from pathlib import Path

import jax
import numpy as np
import pytest
from flax import nnx

from realesrgan_jax.cli import build_parser, main
from realesrgan_jax.inference import load_image, save_image
from realesrgan_jax.models import SRVGGConfig, SRVGGNetCompact
from realesrgan_jax.quantize import load_exported
from realesrgan_jax.weights import save_nnx_safetensors


def _save_tiny_srvgg_checkpoint(path: Path, *, scale: int = 4) -> SRVGGNetCompact:
    model = SRVGGNetCompact(
        SRVGGConfig(num_feat=16, num_conv=2, upscale=scale),  # type: ignore[arg-type]
        rngs=nnx.Rngs(0),
    )
    save_nnx_safetensors(model, path)
    return model


def test_cli_parser_covers_all_subcommands_and_flags() -> None:
    parser = build_parser()

    up = parser.parse_args(
        [
            "upscale",
            "--input",
            "in.png",
            "--output",
            "out.png",
            "--model",
            "realesr-general-x4v3",
            "--outscale",
            "2.0",
            "--tile",
            "128",
            "--tile-pad",
            "8",
            "--tile-batch-size",
            "4",
            "--no-cache",
            "--precision",
            "bfloat16",
            "--dni-weight",
            "0.4",
            "--face-enhance",
            "--face-weight",
            "0.7",
            "--alpha-upsampler",
            "bicubic",
        ]
    )
    assert up.command == "upscale"
    assert up.tile == 128
    assert up.tile_batch_size == 4
    assert up.no_cache is True
    assert up.precision == "bfloat16"
    assert up.dni_weight == pytest.approx(0.4)
    assert up.face_enhance is True
    assert up.face_weight == pytest.approx(0.7)
    assert up.alpha_upsampler == "bicubic"

    tr = parser.parse_args(
        [
            "train",
            "--stage",
            "realesrgan",
            "--data-dir",
            "datasets/gt",
            "--checkpoint-dir",
            "ckpt",
            "--steps",
            "20",
            "--no-resume",
            "--pretrained-g",
            "g.safetensors",
            "--vgg-weights",
            "vgg.pth",
            "--no-data-parallel",
            "--trace-dir",
            "traces",
            "--num-workers",
            "2",
        ]
    )
    assert tr.command == "train"
    assert tr.stage == "realesrgan"
    assert tr.steps == 20
    assert tr.resume is False
    assert tr.pretrained_g == Path("g.safetensors")
    assert tr.vgg_weights == Path("vgg.pth")
    assert tr.data_parallel is False
    assert tr.trace_dir == Path("traces")
    assert tr.num_workers == 2

    q = parser.parse_args(
        [
            "quantize",
            "--model",
            "RealESRGAN_x4plus",
            "--recipe",
            "w8a8_fp8",
            "--height",
            "32",
            "--width",
            "48",
            "--benchmark",
        ]
    )
    assert q.command == "quantize"
    assert q.recipe == "w8a8_fp8"
    assert q.benchmark is True

    ex = parser.parse_args(
        [
            "export",
            "--model",
            "RealESRGAN_x4plus",
            "--output",
            "out.stablehlo",
            "--polymorphic",
        ]
    )
    assert ex.command == "export"
    assert ex.format == "stablehlo"
    assert ex.polymorphic is True

    ex_pjrt = parser.parse_args(
        [
            "export",
            "--format",
            "pjrt",
            "--model",
            "realesr-general-x4v3",
            "--output",
            "bundle_dir",
        ]
    )
    assert ex_pjrt.command == "export"
    assert ex_pjrt.format == "pjrt"
    assert ex_pjrt.height is None
    assert ex_pjrt.width is None
    assert ex_pjrt.precision is None
    assert ex_pjrt.no_cache is False

    top_no_cache = parser.parse_args(["--no-cache", "export", "-o", "out.stablehlo"])
    assert top_no_cache.no_cache is True


def test_cli_upscale_single_and_directory_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ckpt = tmp_path / "tiny_srvgg.safetensors"
    _save_tiny_srvgg_checkpoint(ckpt, scale=4)

    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, size=(16, 20, 3), dtype=np.uint8)
    src_file = tmp_path / "input.png"
    dst_file = tmp_path / "output.png"
    save_image(img, src_file)

    rc = main(
        [
            "upscale",
            "--input",
            str(src_file),
            "--output",
            str(dst_file),
            "--model",
            str(ckpt),
            "--arch",
            "srvgg",
            "--scale",
            "4",
            "--num-feat",
            "16",
            "--num-conv",
            "2",
            "--outscale",
            "2.0",
            "--tile",
            "16",
            "--tile-pad",
            "4",
        ]
    )
    assert rc == 0
    assert dst_file.is_file()
    restored = load_image(dst_file)
    assert restored.shape == (32, 40, 3)
    assert restored.dtype == np.uint8
    assert "Saved upscaled image" in capsys.readouterr().out

    # Directory mode processes every image inside the folder
    in_dir = tmp_path / "batch_in"
    out_dir = tmp_path / "batch_out"
    in_dir.mkdir()
    save_image(img, in_dir / "a.png")
    save_image(img, in_dir / "b.png")
    rc_dir = main(
        [
            "upscale",
            "--input",
            str(in_dir),
            "--output",
            str(out_dir),
            "--model",
            str(ckpt),
            "--arch",
            "srvgg",
            "--scale",
            "4",
            "--num-feat",
            "16",
            "--num-conv",
            "2",
        ]
    )
    assert rc_dir == 0
    assert load_image(out_dir / "a.png").shape == (64, 80, 3)
    assert load_image(out_dir / "b.png").shape == (64, 80, 3)


def test_cli_export_polymorphic_and_quantize_benchmark(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ckpt = tmp_path / "tiny_srvgg.safetensors"
    model = _save_tiny_srvgg_checkpoint(ckpt, scale=4)

    # Polymorphic StableHLO export round-trip
    out_hlo = tmp_path / "srvgg.stablehlo"
    rc_ex = main(
        [
            "export",
            "--model",
            str(ckpt),
            "--arch",
            "srvgg",
            "--scale",
            "4",
            "--num-feat",
            "16",
            "--num-conv",
            "2",
            "--output",
            str(out_hlo),
            "--polymorphic",
        ]
    )
    assert rc_ex == 0
    assert out_hlo.is_file()

    exported = load_exported(out_hlo)
    for shape in ((1, 16, 16, 3), (2, 12, 20, 3)):
        x = jax.random.uniform(jax.random.key(shape[1]), shape)
        np.testing.assert_allclose(
            np.asarray(exported.call(x)), np.asarray(model(x)), atol=1e-5, rtol=1e-5
        )

    # Quantize + benchmark CLI
    capsys.readouterr()
    rc_q = main(
        [
            "quantize",
            "--model",
            str(ckpt),
            "--arch",
            "srvgg",
            "--scale",
            "4",
            "--num-feat",
            "16",
            "--num-conv",
            "2",
            "--recipe",
            "w8a8_int8",
            "--height",
            "16",
            "--width",
            "16",
            "--benchmark",
        ]
    )
    assert rc_q == 0
    out_text = capsys.readouterr().out
    assert "Quantized model with recipe=w8a8_int8" in out_text
    assert "Quantized median:" in out_text


def test_cli_rejects_missing_model_file(tmp_path: Path) -> None:
    src_file = tmp_path / "img.png"
    save_image(np.zeros((8, 8, 3), dtype=np.uint8), src_file)
    with pytest.raises(FileNotFoundError, match="neither a registered pretrained name"):
        main(
            [
                "upscale",
                "--input",
                str(src_file),
                "--output",
                str(tmp_path / "out.png"),
                "--model",
                str(tmp_path / "does_not_exist.safetensors"),
            ]
        )


def test_cli_export_pjrt_bundle(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ckpt = tmp_path / "tiny_srvgg.safetensors"
    _save_tiny_srvgg_checkpoint(ckpt, scale=4)

    bundle_dir = tmp_path / "pjrt_bundle"
    rc = main(
        [
            "export",
            "--format",
            "pjrt",
            "--model",
            str(ckpt),
            "--arch",
            "srvgg",
            "--scale",
            "4",
            "--num-feat",
            "16",
            "--num-conv",
            "2",
            "--height",
            "16",
            "--width",
            "16",
            "--output",
            str(bundle_dir),
        ]
    )
    assert rc == 0
    assert "Exported PJRT bundle" in capsys.readouterr().out

    meta = json.loads((bundle_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["model_name"] == "tiny_srvgg"
    assert meta["scale"] == 4
    assert meta["dtype"] == "float16"
    assert meta["input_shape"] == [1, 16, 16, 3]
    assert meta["output_shape"] == [1, 64, 64, 3]
    assert meta["executable_filename"] == "executable.pjrt"
    raw = (bundle_dir / "executable.pjrt").read_bytes()
    assert len(raw) > 0
    assert b"pjrt_ifrt" not in raw[:64]

    with pytest.raises(ValueError, match="--polymorphic"):
        main(
            [
                "export",
                "--format",
                "pjrt",
                "--model",
                str(ckpt),
                "--output",
                str(tmp_path / "bad_bundle"),
                "--polymorphic",
            ]
        )


def test_cli_upscale_tile_batch_size_and_cache_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import realesrgan_jax.cli as cli_mod

    ckpt = tmp_path / "tiny_srvgg.safetensors"
    _save_tiny_srvgg_checkpoint(ckpt, scale=4)

    img = np.random.default_rng(7).integers(0, 256, size=(20, 24, 3), dtype=np.uint8)
    src_file = tmp_path / "in.png"
    out_b1 = tmp_path / "out_b1.png"
    out_b4 = tmp_path / "out_b4.png"
    save_image(img, src_file)

    cache_calls: list[int] = []
    monkeypatch.setattr(cli_mod, "enable_compilation_cache", lambda: cache_calls.append(1))

    base_args = [
        "upscale",
        "--input",
        str(src_file),
        "--model",
        str(ckpt),
        "--arch",
        "srvgg",
        "--scale",
        "4",
        "--num-feat",
        "16",
        "--num-conv",
        "2",
        "--tile",
        "8",
        "--tile-pad",
        "2",
    ]
    assert main([*base_args, "--output", str(out_b1), "--tile-batch-size", "1", "--no-cache"]) == 0
    assert len(cache_calls) == 0

    monkeypatch.setenv("REALESRGAN_JAX_DISABLE_CACHE", "1")
    assert main([*base_args, "--output", str(out_b4), "--tile-batch-size", "4"]) == 0
    assert len(cache_calls) == 0

    np.testing.assert_array_equal(load_image(out_b4), load_image(out_b1))

    monkeypatch.delenv("REALESRGAN_JAX_DISABLE_CACHE", raising=False)
    assert main([*base_args, "--output", str(out_b4), "--tile-batch-size", "4"]) == 0
    assert len(cache_calls) == 1


def test_cli_train_smoke_with_pretrained_checkpoint_and_trace(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import yaml

    from realesrgan_jax.models import RRDBNet, RRDBNetConfig
    from realesrgan_jax.training import CheckpointConfig, TrainingCheckpointer

    data_dir = tmp_path / "gt"
    data_dir.mkdir()
    img = np.random.default_rng(3).integers(0, 256, size=(24, 24, 3), dtype=np.uint8)
    for i in range(4):
        save_image(img, data_dir / f"gt_{i}.png")

    net_g = RRDBNet(
        RRDBNetConfig(scale=4, num_feat=8, num_block=1, num_grow_ch=4),
        rngs=nnx.Rngs(0),
    )
    pretrained_g = tmp_path / "init_g.safetensors"
    save_nnx_safetensors(net_g, pretrained_g)

    cfg_path = tmp_path / "train.yml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "model_type": "RealESRNetModel",
                "scale": 4,
                "manual_seed": 0,
                "gt_size": 16,
                "queue_size": 4,
                "resize_scales": [1.0],
                "resize_scales2": [1.0],
                "network_g": {
                    "type": "RRDBNet",
                    "num_in_ch": 3,
                    "num_out_ch": 3,
                    "num_feat": 8,
                    "num_block": 1,
                    "num_grow_ch": 4,
                },
                "train": {
                    "optim_g": {"type": "Adam", "lr": 1e-3},
                    "scheduler": {"type": "MultiStepLR", "milestones": [10], "gamma": 0.5},
                    "total_iter": 2,
                },
                "logger": {"print_freq": 1, "save_checkpoint_freq": 2},
            }
        ),
        encoding="utf-8",
    )

    ckpt_dir = tmp_path / "ckpt"
    trace_dir = tmp_path / "trace"
    rc = main(
        [
            "train",
            "--config",
            str(cfg_path),
            "--data-dir",
            str(data_dir),
            "--pretrained-g",
            str(pretrained_g),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--trace-dir",
            str(trace_dir),
            "--no-data-parallel",
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--crop-size",
            "16",
            "--no-cache",
        ]
    )
    assert rc == 0
    assert "Training completed at step 2" in capsys.readouterr().out
    with TrainingCheckpointer(CheckpointConfig(directory=ckpt_dir)) as ckpt:
        assert ckpt.latest_step() == 2
    assert any(p.is_file() for p in trace_dir.rglob("*"))
