"""Typed, immutable training configurations and a YAML loader for Real-ESRGAN recipes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

import optax
import yaml

from realesrgan_jax.data import DatasetConfig, PairedDatasetConfig
from realesrgan_jax.degradation import DegradationConfig, KernelConfig
from realesrgan_jax.losses import GANLossType, PerceptualCriterion
from realesrgan_jax.models import (
    ActivationType,
    RRDBNetConfig,
    SRVGGConfig,
    UNetDiscriminatorSNConfig,
    VGG19Config,
)

if TYPE_CHECKING:
    from realesrgan_jax.types import ScaleFactor

type GeneratorConfig = RRDBNetConfig | SRVGGConfig
type TrainConfig = RealESRNetTrainConfig | RealESRGANTrainConfig


@dataclass(frozen=True, kw_only=True)
class OptimizerConfig:
    """Adam optimizer with a multi-step learning-rate schedule.

    Matches PyTorch ``Adam`` (L2 ``weight_decay`` added to the gradient) combined
    with ``MultiStepLR``: the learning rate is multiplied by ``gamma`` once the
    update count reaches each milestone.

    Attributes:
        learning_rate: Initial learning rate.
        betas: Adam ``(beta1, beta2)`` coefficients.
        eps: Adam numerical-stability epsilon.
        weight_decay: L2 penalty coefficient added to gradients before Adam.
        milestones: Update counts at which the learning rate decays by ``gamma``.
        gamma: Multiplicative learning-rate decay factor at each milestone.
        grad_clip_norm: Optional global gradient-norm clipping threshold.
    """

    learning_rate: float = 2e-4
    betas: tuple[float, float] = (0.9, 0.99)
    eps: float = 1e-8
    weight_decay: float = 0.0
    milestones: tuple[int, ...] = ()
    gamma: float = 0.5
    grad_clip_norm: float | None = None

    def __post_init__(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if self.weight_decay < 0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}")
        if any(m <= 0 for m in self.milestones) or list(self.milestones) != sorted(self.milestones):
            raise ValueError(f"milestones must be positive and sorted, got {self.milestones}")
        if self.grad_clip_norm is not None and self.grad_clip_norm <= 0:
            raise ValueError(f"grad_clip_norm must be > 0, got {self.grad_clip_norm}")

    def schedule(self) -> optax.Schedule:
        """Return the multi-step learning-rate schedule as an ``optax.Schedule``."""
        if not self.milestones:
            return optax.constant_schedule(self.learning_rate)
        return optax.piecewise_constant_schedule(
            self.learning_rate, {int(m): self.gamma for m in self.milestones}
        )

    def build(self) -> optax.GradientTransformation:
        """Build the ``optax`` gradient transformation for this configuration."""
        chain: list[optax.GradientTransformation] = []
        if self.grad_clip_norm is not None:
            chain.append(optax.clip_by_global_norm(self.grad_clip_norm))
        if self.weight_decay > 0:
            chain.append(optax.add_decayed_weights(self.weight_decay))
        chain.append(optax.scale_by_adam(b1=self.betas[0], b2=self.betas[1], eps=self.eps))
        chain.append(optax.scale_by_learning_rate(self.schedule()))
        return optax.chain(*chain)


@dataclass(frozen=True, kw_only=True)
class EMAConfig:
    """Exponential moving average of generator parameters.

    Attributes:
        decay: EMA decay per training iteration; ``0`` disables EMA tracking.
    """

    decay: float = 0.999

    def __post_init__(self) -> None:
        if not 0.0 <= self.decay < 1.0:
            raise ValueError(f"decay must be in [0, 1), got {self.decay}")

    @property
    def enabled(self) -> bool:
        """Whether EMA tracking is active."""
        return self.decay > 0.0


@dataclass(frozen=True, kw_only=True)
class CheckpointConfig:
    """Orbax checkpoint manager settings.

    Attributes:
        directory: Root directory holding step-numbered checkpoints.
        save_interval_steps: Save every this many training iterations.
        max_to_keep: Number of most recent checkpoints to retain (``None`` keeps all).
        async_save: Write array data in a background thread.
    """

    directory: str | Path
    save_interval_steps: int = 5000
    max_to_keep: int | None = 3
    async_save: bool = True

    def __post_init__(self) -> None:
        if self.save_interval_steps < 1:
            raise ValueError(f"save_interval_steps must be >= 1, got {self.save_interval_steps}")
        if self.max_to_keep is not None and self.max_to_keep < 1:
            raise ValueError(f"max_to_keep must be None or >= 1, got {self.max_to_keep}")


_DEFAULT_LAYER_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("conv1_2", 0.1),
    ("conv2_2", 0.1),
    ("conv3_4", 1.0),
    ("conv4_4", 1.0),
    ("conv5_4", 1.0),
)


@dataclass(frozen=True, kw_only=True)
class PerceptualLossConfig:
    """VGG19 perceptual (content and style) loss settings.

    Attributes:
        layer_weights: ``(layer_name, weight)`` pairs of VGG19 feature taps.
        perceptual_weight: Global content-loss weight (``0`` disables it).
        style_weight: Global Gram-matrix style-loss weight (``0`` disables it).
        criterion: Feature distance metric.
        use_input_norm: Normalize inputs with ImageNet mean and standard deviation.
        range_norm: Map ``[-1, 1]`` inputs to ``[0, 1]`` before normalization.
    """

    layer_weights: tuple[tuple[str, float], ...] = _DEFAULT_LAYER_WEIGHTS
    perceptual_weight: float = 1.0
    style_weight: float = 0.0
    criterion: PerceptualCriterion = PerceptualCriterion.L1
    use_input_norm: bool = True
    range_norm: bool = False

    def __post_init__(self) -> None:
        if not self.layer_weights:
            raise ValueError("layer_weights must not be empty")

    @property
    def layer_weight_map(self) -> dict[str, float]:
        """Layer weights as a ``dict`` for :func:`realesrgan_jax.losses.perceptual_loss`."""
        return dict(self.layer_weights)

    def vgg_config(self) -> VGG19Config:
        """Return the :class:`VGG19Config` extracting exactly the configured layers."""
        return VGG19Config(
            layer_names=tuple(name for name, _ in self.layer_weights),
            use_input_norm=self.use_input_norm,
            range_norm=self.range_norm,
        )


@dataclass(frozen=True, kw_only=True)
class GANLossConfig:
    """Adversarial loss settings.

    Attributes:
        gan_type: Adversarial loss formulation.
        loss_weight: Generator adversarial-loss weight.
        real_label_val: Target value for real samples.
        fake_label_val: Target value for fake samples.
    """

    gan_type: GANLossType = GANLossType.VANILLA
    loss_weight: float = 0.1
    real_label_val: float = 1.0
    fake_label_val: float = 0.0


def _generator_scale(net_g: GeneratorConfig) -> int:
    return net_g.scale if isinstance(net_g, RRDBNetConfig) else net_g.upscale


def _validate_common(
    net_g: GeneratorConfig,
    degradation: DegradationConfig,
    total_iter: int,
    pool_size: int | None,
    batch_size: int | None,
) -> None:
    if _generator_scale(net_g) != degradation.scale:
        raise ValueError(
            f"Generator scale ({_generator_scale(net_g)}) must match degradation scale "
            f"({degradation.scale})"
        )
    if total_iter < 1:
        raise ValueError(f"total_iter must be >= 1, got {total_iter}")
    if pool_size is not None:
        if pool_size < 1:
            raise ValueError(f"pool_size must be None or >= 1, got {pool_size}")
        if batch_size is not None and pool_size % batch_size != 0:
            raise ValueError(
                f"pool_size ({pool_size}) must be divisible by batch size ({batch_size})"
            )


def _dataset_batch_size(dataset: DatasetConfig | PairedDatasetConfig | None) -> int | None:
    return None if dataset is None else dataset.batch_size


@dataclass(frozen=True, kw_only=True)
class RealESRNetTrainConfig:
    """Stage 1 (PSNR-oriented, L1-only) Real-ESRNet training configuration.

    Attributes:
        net_g: Generator architecture.
        degradation: Synthetic degradation settings; ``degradation.gt_size`` sets
            the training patch size and ``degradation.scale`` the SR factor.
        optim_g: Generator optimizer.
        ema: Generator EMA settings.
        pixel_loss_weight: L1 loss weight.
        gt_usm: Use the USM-sharpened ground truth as the L1 target.
        high_order_degradation: Synthesize LQ on the fly from ``"gt"`` and kernel
            batches; when ``False``, batches must provide paired ``"lq"``/``"gt"``.
        pool_size: Training-pair pool capacity; ``None`` disables the pool.
        total_iter: Total number of training iterations.
        seed: Seed for all on-device randomness (degradation, pool shuffling).
        val_freq: Validate every this many iterations (``None`` disables).
        log_freq: Record training metrics every this many iterations.
        checkpoint: Optional Orbax checkpoint settings.
        dataset: Optional training dataset settings.
    """

    net_g: GeneratorConfig = field(default_factory=RRDBNetConfig)
    degradation: DegradationConfig = field(default_factory=lambda: DegradationConfig(gt_size=256))
    optim_g: OptimizerConfig = field(
        default_factory=lambda: OptimizerConfig(learning_rate=2e-4, milestones=(1_000_000,))
    )
    ema: EMAConfig = field(default_factory=EMAConfig)
    pixel_loss_weight: float = 1.0
    gt_usm: bool = True
    high_order_degradation: bool = True
    pool_size: int | None = 180
    total_iter: int = 1_000_000
    seed: int = 0
    val_freq: int | None = None
    log_freq: int = 100
    checkpoint: CheckpointConfig | None = None
    dataset: DatasetConfig | PairedDatasetConfig | None = None

    def __post_init__(self) -> None:
        _validate_common(
            self.net_g,
            self.degradation,
            self.total_iter,
            self.pool_size,
            _dataset_batch_size(self.dataset),
        )

    @property
    def scale(self) -> ScaleFactor:
        """Super-resolution scale factor."""
        return self.degradation.scale


@dataclass(frozen=True, kw_only=True)
class RealESRGANTrainConfig:
    """Stage 2 (GAN) Real-ESRGAN training configuration.

    The generator is updated on iteration ``t`` (1-based) when
    ``t % net_d_iters == 0 and t > net_d_init_iters``; the discriminator is
    updated every iteration.

    Attributes:
        net_g: Generator architecture.
        net_d: U-Net discriminator architecture.
        degradation: Synthetic degradation settings (patch size and scale).
        optim_g: Generator optimizer.
        optim_d: Discriminator optimizer.
        ema: Generator EMA settings.
        pixel_loss_weight: L1 loss weight.
        perceptual: VGG19 perceptual loss settings.
        gan: Adversarial loss settings.
        l1_gt_usm: Use the USM-sharpened ground truth for the L1 loss.
        percep_gt_usm: Use the USM-sharpened ground truth for the perceptual loss.
        gan_gt_usm: Use the USM-sharpened ground truth as the discriminator's real input.
        net_d_iters: Update the generator every this many iterations.
        net_d_init_iters: Number of initial discriminator-only iterations.
        high_order_degradation: Synthesize LQ on the fly (see
            :class:`RealESRNetTrainConfig`).
        pool_size: Training-pair pool capacity; ``None`` disables the pool.
        total_iter: Total number of training iterations.
        seed: Seed for all on-device randomness.
        val_freq: Validate every this many iterations (``None`` disables).
        log_freq: Record training metrics every this many iterations.
        checkpoint: Optional Orbax checkpoint settings.
        dataset: Optional training dataset settings.
    """

    net_g: GeneratorConfig = field(default_factory=RRDBNetConfig)
    net_d: UNetDiscriminatorSNConfig = field(default_factory=UNetDiscriminatorSNConfig)
    degradation: DegradationConfig = field(default_factory=lambda: DegradationConfig(gt_size=256))
    optim_g: OptimizerConfig = field(
        default_factory=lambda: OptimizerConfig(learning_rate=1e-4, milestones=(400_000,))
    )
    optim_d: OptimizerConfig = field(
        default_factory=lambda: OptimizerConfig(learning_rate=1e-4, milestones=(400_000,))
    )
    ema: EMAConfig = field(default_factory=EMAConfig)
    pixel_loss_weight: float = 1.0
    perceptual: PerceptualLossConfig = field(default_factory=PerceptualLossConfig)
    gan: GANLossConfig = field(default_factory=GANLossConfig)
    l1_gt_usm: bool = True
    percep_gt_usm: bool = True
    gan_gt_usm: bool = False
    net_d_iters: int = 1
    net_d_init_iters: int = 0
    high_order_degradation: bool = True
    pool_size: int | None = 180
    total_iter: int = 400_000
    seed: int = 0
    val_freq: int | None = None
    log_freq: int = 100
    checkpoint: CheckpointConfig | None = None
    dataset: DatasetConfig | PairedDatasetConfig | None = None

    def __post_init__(self) -> None:
        _validate_common(
            self.net_g,
            self.degradation,
            self.total_iter,
            self.pool_size,
            _dataset_batch_size(self.dataset),
        )
        if self.net_d_iters < 1:
            raise ValueError(f"net_d_iters must be >= 1, got {self.net_d_iters}")
        if self.net_d_init_iters < 0:
            raise ValueError(f"net_d_init_iters must be >= 0, got {self.net_d_init_iters}")

    @property
    def scale(self) -> ScaleFactor:
        """Super-resolution scale factor."""
        return self.degradation.scale

    def updates_generator(self, step: int) -> bool:
        """Whether the generator is optimized on 1-based training iteration ``step``."""
        return step % self.net_d_iters == 0 and step > self.net_d_init_iters


# --------------------------------------------------------------------------- #
# YAML loading
# --------------------------------------------------------------------------- #

_DEGRADATION_KEYS = tuple(
    f.name for f in fields(DegradationConfig) if f.name not in {"scale", "gt_size"}
)

_KERNEL_KEY_MAP: dict[str, str] = {
    "blur_kernel_size": "kernel_size",
    "kernel_list": "kernel_list",
    "kernel_prob": "kernel_prob",
    "sinc_prob": "sinc_prob",
    "blur_sigma": "blur_sigma",
    "betag_range": "betag_range",
    "betap_range": "betap_range",
    "kernel_list2": "kernel_list2",
    "kernel_prob2": "kernel_prob2",
    "sinc_prob2": "sinc_prob2",
    "blur_sigma2": "blur_sigma2",
    "betag_range2": "betag_range2",
    "betap_range2": "betap_range2",
    "final_sinc_prob": "final_sinc_prob",
}


def _as_tuple(value: Any) -> Any:
    return tuple(_as_tuple(v) for v in value) if isinstance(value, list) else value


def _section(opt: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = opt.get(key)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"Config section '{key}' must be a mapping, got {type(value).__name__}")
    return value


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _parse_generator(opt: Mapping[str, Any], scale: ScaleFactor) -> GeneratorConfig:
    net = dict(_section(opt, "network_g"))
    arch = net.pop("type", "RRDBNet")
    if arch == "RRDBNet":
        return RRDBNetConfig(
            num_in_ch=int(net.get("num_in_ch", 3)),
            num_out_ch=int(net.get("num_out_ch", 3)),
            scale=scale,
            num_feat=int(net.get("num_feat", 64)),
            num_block=int(net.get("num_block", 23)),
            num_grow_ch=int(net.get("num_grow_ch", 32)),
        )
    if arch == "SRVGGNetCompact":
        upscale = int(net.get("upscale", scale))
        if upscale != scale:
            raise ValueError(f"network_g.upscale ({upscale}) must match scale ({scale})")
        return SRVGGConfig(
            num_in_ch=int(net.get("num_in_ch", 3)),
            num_out_ch=int(net.get("num_out_ch", 3)),
            num_feat=int(net.get("num_feat", 64)),
            num_conv=int(net.get("num_conv", 16)),
            upscale=scale,
            act_type=ActivationType(net.get("act_type", "prelu")),
        )
    raise ValueError(f"Unsupported network_g.type '{arch}'")


def _parse_discriminator(opt: Mapping[str, Any]) -> UNetDiscriminatorSNConfig:
    net = dict(_section(opt, "network_d"))
    arch = net.pop("type", "UNetDiscriminatorSN")
    if arch != "UNetDiscriminatorSN":
        raise ValueError(f"Unsupported network_d.type '{arch}'")
    return UNetDiscriminatorSNConfig(
        num_in_ch=int(net.get("num_in_ch", 3)),
        num_feat=int(net.get("num_feat", 64)),
        skip_connection=bool(net.get("skip_connection", True)),
    )


def _parse_optimizer(
    train: Mapping[str, Any],
    key: str,
    scheduler: Mapping[str, Any],
) -> OptimizerConfig:
    optim = _section(train, key)
    opt_type = optim.get("type", "Adam")
    if opt_type != "Adam":
        raise ValueError(f"Unsupported optimizer type '{opt_type}' in train.{key}")
    sched_type = scheduler.get("type", "MultiStepLR")
    if sched_type != "MultiStepLR":
        raise ValueError(f"Unsupported scheduler type '{sched_type}'")
    betas = optim.get("betas", [0.9, 0.99])
    return OptimizerConfig(
        learning_rate=float(optim.get("lr", 2e-4)),
        betas=(float(betas[0]), float(betas[1])),
        weight_decay=float(optim.get("weight_decay", 0.0)),
        milestones=tuple(int(m) for m in scheduler.get("milestones", ())),
        gamma=float(scheduler.get("gamma", 0.5)),
    )


def _parse_degradation(opt: Mapping[str, Any], scale: ScaleFactor) -> DegradationConfig:
    kwargs = {k: _as_tuple(opt[k]) for k in _DEGRADATION_KEYS if k in opt}
    gt_size = opt.get("gt_size")
    return DegradationConfig(scale=scale, gt_size=_optional_int(gt_size), **kwargs)


def _parse_dataset(
    opt: Mapping[str, Any],
    scale: ScaleFactor,
    seed: int,
) -> DatasetConfig | PairedDatasetConfig | None:
    datasets = _section(opt, "datasets")
    train = _section(datasets, "train")
    if not train:
        return None
    ds_type = train.get("type", "RealESRGANDataset")
    batch_size = int(train.get("batch_size_per_gpu", 12))
    if ds_type == "RealESRGANDataset":
        kernel_kwargs = {
            dst: _as_tuple(train[src]) for src, dst in _KERNEL_KEY_MAP.items() if src in train
        }
        return DatasetConfig(
            gt_root=str(train["dataroot_gt"]),
            meta_info=train.get("meta_info"),
            use_hflip=bool(train.get("use_hflip", True)),
            use_rot=bool(train.get("use_rot", False)),
            batch_size=batch_size,
            shuffle=bool(train.get("use_shuffle", True)),
            seed=seed,
            kernel_config=KernelConfig(**kernel_kwargs),
        )
    if ds_type in {"RealESRGANPairedDataset", "PairedImageDataset"}:
        return PairedDatasetConfig(
            gt_root=str(train["dataroot_gt"]),
            lq_root=str(train["dataroot_lq"]),
            scale=scale,
            meta_info=train.get("meta_info"),
            gt_size=_optional_int(train.get("gt_size")),
            use_hflip=bool(train.get("use_hflip", True)),
            use_rot=bool(train.get("use_rot", False)),
            batch_size=batch_size,
            shuffle=bool(train.get("use_shuffle", True)),
            seed=seed,
        )
    raise ValueError(f"Unsupported datasets.train.type '{ds_type}'")


def _parse_checkpoint(
    opt: Mapping[str, Any], checkpoint_dir: str | Path | None
) -> CheckpointConfig | None:
    if checkpoint_dir is None:
        return None
    logger = _section(opt, "logger")
    return CheckpointConfig(
        directory=checkpoint_dir,
        save_interval_steps=int(logger.get("save_checkpoint_freq", 5000)),
    )


def load_train_config(
    source: str | Path | Mapping[str, Any],
    *,
    checkpoint_dir: str | Path | None = None,
) -> TrainConfig:
    """Parse an official Real-ESRGAN YAML training recipe into a typed configuration.

    ``model_type: RealESRNetModel`` yields a :class:`RealESRNetTrainConfig` and
    ``model_type: RealESRGANModel`` a :class:`RealESRGANTrainConfig`. Degradation,
    dataset/kernel, network, optimizer/scheduler, loss, EMA, and validation
    settings are mapped onto their typed counterparts. Sections that do not
    affect training math (``logger`` other than the checkpoint interval,
    ``dist_params``, ``path``) are ignored.

    Args:
        source: Path to a YAML file, or an already-parsed mapping.
        checkpoint_dir: Optional checkpoint directory; when given, a
            :class:`CheckpointConfig` is created using ``logger.save_checkpoint_freq``.

    Returns:
        The parsed stage 1 or stage 2 training configuration.

    Raises:
        ValueError: On an unsupported ``model_type``, network, optimizer,
            scheduler, loss, or dataset type, or on inconsistent values.
    """
    if isinstance(source, Mapping):
        opt: Mapping[str, Any] = source
    else:
        with Path(source).open(encoding="utf-8") as f:
            loaded = yaml.safe_load(f)
        if not isinstance(loaded, Mapping):
            raise ValueError(f"Top-level YAML in '{source}' must be a mapping")
        opt = loaded

    model_type = opt.get("model_type")
    scale_raw = int(opt.get("scale", 4))
    if scale_raw not in (1, 2, 4):
        raise ValueError(f"scale must be 1, 2, or 4, got {scale_raw}")
    scale: ScaleFactor = scale_raw  # type: ignore[assignment]
    seed = int(opt.get("manual_seed", 0))
    train = _section(opt, "train")
    scheduler = _section(train, "scheduler")
    val = _section(opt, "val")

    pixel = _section(train, "pixel_opt")
    if pixel and pixel.get("type", "L1Loss") != "L1Loss":
        raise ValueError(f"Unsupported pixel_opt.type '{pixel.get('type')}'")
    pool_size = opt.get("queue_size", 180)

    common: dict[str, Any] = {
        "net_g": _parse_generator(opt, scale),
        "degradation": _parse_degradation(opt, scale),
        "optim_g": _parse_optimizer(train, "optim_g", scheduler),
        "ema": EMAConfig(decay=float(train.get("ema_decay", 0.999))),
        "pixel_loss_weight": float(pixel.get("loss_weight", 1.0)),
        "high_order_degradation": bool(opt.get("high_order_degradation", True)),
        "pool_size": _optional_int(pool_size),
        "total_iter": int(train.get("total_iter", 1_000_000)),
        "seed": seed,
        "val_freq": _optional_int(val.get("val_freq")),
        "log_freq": int(_section(opt, "logger").get("print_freq", 100)),
        "checkpoint": _parse_checkpoint(opt, checkpoint_dir),
        "dataset": _parse_dataset(opt, scale, seed),
    }

    if model_type == "RealESRNetModel":
        return RealESRNetTrainConfig(gt_usm=bool(opt.get("gt_usm", True)), **common)

    if model_type == "RealESRGANModel":
        percep = _section(train, "perceptual_opt")
        if percep and percep.get("vgg_type", "vgg19") != "vgg19":
            raise ValueError(f"Unsupported perceptual_opt.vgg_type '{percep.get('vgg_type')}'")
        gan = _section(train, "gan_opt")
        layer_weights = percep.get("layer_weights")
        perceptual = PerceptualLossConfig(
            layer_weights=(
                tuple((str(k), float(v)) for k, v in layer_weights.items())
                if layer_weights
                else _DEFAULT_LAYER_WEIGHTS
            ),
            perceptual_weight=float(percep.get("perceptual_weight", 1.0)),
            style_weight=float(percep.get("style_weight", 0.0)),
            criterion=PerceptualCriterion(percep.get("criterion", "l1")),
            use_input_norm=bool(percep.get("use_input_norm", True)),
            range_norm=bool(percep.get("range_norm", False)),
        )
        gan_cfg = GANLossConfig(
            gan_type=GANLossType(gan.get("gan_type", "vanilla")),
            loss_weight=float(gan.get("loss_weight", 0.1)),
            real_label_val=float(gan.get("real_label_val", 1.0)),
            fake_label_val=float(gan.get("fake_label_val", 0.0)),
        )
        return RealESRGANTrainConfig(
            net_d=_parse_discriminator(opt),
            optim_d=_parse_optimizer(train, "optim_d", scheduler),
            perceptual=perceptual,
            gan=gan_cfg,
            l1_gt_usm=bool(opt.get("l1_gt_usm", True)),
            percep_gt_usm=bool(opt.get("percep_gt_usm", True)),
            gan_gt_usm=bool(opt.get("gan_gt_usm", False)),
            net_d_iters=int(train.get("net_d_iters", 1)),
            net_d_init_iters=int(train.get("net_d_init_iters", 0)),
            **common,
        )

    raise ValueError(
        f"Unsupported model_type '{model_type}'; expected 'RealESRNetModel' or 'RealESRGANModel'"
    )
