"""Real-ESRNet / Real-ESRGAN training: typed configs, EMA, SPMD sharding, Orbax
checkpointing, JIT training steps, and high-level training loops.

Canonical import path: ``realesrgan_jax.training``.

Example:
    >>> from flax import nnx  # doctest: +SKIP
    >>> from realesrgan_jax.data import DatasetConfig, build_realesrgan_dataset
    >>> from realesrgan_jax.training import (
    ...     CheckpointConfig,
    ...     RealESRNetTrainConfig,
    ...     TrainingCheckpointer,
    ...     train_realesrnet,
    ... )
    >>> config = RealESRNetTrainConfig(total_iter=1000)
    >>> data = iter(build_realesrgan_dataset(DatasetConfig(gt_root="datasets/DF2K")))
    >>> with TrainingCheckpointer(CheckpointConfig(directory="ckpt")) as ckpt:
    ...     result = train_realesrnet(config, data, checkpointer=ckpt)
"""

from realesrgan_jax.training._checkpoint import TrainingCheckpointer
from realesrgan_jax.training._config import (
    CheckpointConfig,
    EMAConfig,
    GANLossConfig,
    GeneratorConfig,
    OptimizerConfig,
    OptimizerType,
    PerceptualLossConfig,
    RealESRGANTrainConfig,
    RealESRNetTrainConfig,
    ScheduleType,
    TrainConfig,
    load_train_config,
)
from realesrgan_jax.training._ema import (
    apply_ema_state,
    ema_model,
    init_ema_state,
    update_ema_state,
)
from realesrgan_jax.training._sharding import DataParallelMesh, create_data_parallel_sharding
from realesrgan_jax.training._state import (
    RealESRGANState,
    RealESRNetState,
    TrainState,
    build_generator,
)
from realesrgan_jax.training._steps import (
    DiscriminatorLossTerms,
    GeneratorLossTerms,
    RealESRGANMetrics,
    RealESRNetMetrics,
    TrainingPair,
    discriminator_loss,
    generator_loss,
    realesrgan_train_step,
    realesrnet_train_step,
    synthesize_training_pair,
)
from realesrgan_jax.training._trainer import (
    TrainResult,
    evaluate_sr_model,
    train_realesrgan,
    train_realesrnet,
)

__all__ = [
    "CheckpointConfig",
    "DataParallelMesh",
    "DiscriminatorLossTerms",
    "EMAConfig",
    "GANLossConfig",
    "GeneratorConfig",
    "GeneratorLossTerms",
    "OptimizerConfig",
    "OptimizerType",
    "PerceptualLossConfig",
    "RealESRGANMetrics",
    "RealESRGANState",
    "RealESRGANTrainConfig",
    "RealESRNetMetrics",
    "RealESRNetState",
    "RealESRNetTrainConfig",
    "ScheduleType",
    "TrainConfig",
    "TrainResult",
    "TrainState",
    "TrainingCheckpointer",
    "TrainingPair",
    "apply_ema_state",
    "build_generator",
    "create_data_parallel_sharding",
    "discriminator_loss",
    "ema_model",
    "evaluate_sr_model",
    "generator_loss",
    "init_ema_state",
    "load_train_config",
    "realesrgan_train_step",
    "realesrnet_train_step",
    "synthesize_training_pair",
    "train_realesrgan",
    "train_realesrnet",
    "update_ema_state",
]
