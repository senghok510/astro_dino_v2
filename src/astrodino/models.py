"""Classifier head and the DINOv2 adaptation strategies.

* ``frozen``    - paper section 5.2: a one-hidden-layer MLP on frozen embeddings.
* ``lastblock`` - unfreeze the final transformer block alongside the head.
* ``lora``      - low-rank adapters on the final block's query/value projections.
* ``full``      - unfreeze the whole backbone (included for completeness).

Only ``frozen`` comes from the paper. The others quantify how much of the gap
to the paper's larger ViT-L/14 can be closed by adapting the small backbone.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence

import torch
import torch.nn as nn

from . import NUM_CLASSES
from .backbones import load_dinov2
from .config import LoraConfig, ModelConfig, OptimConfig
from .utils import get_logger, set_seed

LOGGER = get_logger()


class MorphologyMLP(nn.Module):
    """Paper section 5.2: one hidden layer of 256 units with ReLU.

    The layer stack lives under ``.network`` so checkpoints written by the
    original notebooks (``network.0.weight``, ``network.2.weight``) still load.
    ``dropout`` is an optional addition, 0.0 for paper parity.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_dim, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def build_head(cfg: ModelConfig) -> MorphologyMLP:
    return MorphologyMLP(cfg.embedding_dim, cfg.hidden_dim, NUM_CLASSES, cfg.dropout)


def new_head_state(cfg: ModelConfig, seed: int) -> dict[str, torch.Tensor]:
    """Deterministic initial head weights shared by every adaptation mode.

    The notebooks did this too: starting each experiment from identical random
    head weights keeps a method comparison from being partly an init comparison.
    """
    set_seed(seed)
    return copy.deepcopy(build_head(cfg).state_dict())


class LoRAQKV(nn.Module):
    """A fused ``qkv`` linear with trainable low-rank updates on some slices.

    The fused projection emits ``[q | k | v]`` of width ``3 * dim``. Each
    adapter writes ``B(A(x)) * alpha/rank`` into its own slice and zeros
    elsewhere. ``B`` starts at zero, so the wrapped layer is numerically
    identical to the frozen original before any training step.
    """

    _SLOTS = {"q": 0, "k": 1, "v": 2}

    def __init__(
        self,
        base_qkv: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        targets: Sequence[str] = ("q", "v"),
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        if not targets:
            raise ValueError("LoRA needs at least one target projection")
        unknown = set(targets) - set(self._SLOTS)
        if unknown:
            raise ValueError(f"LoRA targets must be a subset of q/k/v, got {sorted(unknown)}")

        self.base = base_qkv
        self.base.requires_grad_(False)
        self.dim = base_qkv.in_features
        if base_qkv.out_features != 3 * self.dim:
            raise ValueError(
                "expected a fused qkv projection with out_features == 3 * in_features, "
                f"got {base_qkv.out_features} vs {self.dim}"
            )
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(rank)
        self.targets = tuple(targets)

        for name in self.targets:
            down = nn.Linear(self.dim, self.rank, bias=False)
            up = nn.Linear(self.rank, self.dim, bias=False)
            nn.init.kaiming_uniform_(down.weight, a=math.sqrt(5))
            nn.init.zeros_(up.weight)
            setattr(self, f"{name}_A", down)
            setattr(self, f"{name}_B", up)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        deltas: list[torch.Tensor | None] = [None, None, None]
        for name in self.targets:
            down: nn.Linear = getattr(self, f"{name}_A")
            up: nn.Linear = getattr(self, f"{name}_B")
            deltas[self._SLOTS[name]] = up(down(x)) * self.scaling
        reference = next(d for d in deltas if d is not None)
        zeros = torch.zeros_like(reference)
        return out + torch.cat([d if d is not None else zeros for d in deltas], dim=-1)

    def extra_repr(self) -> str:
        return f"rank={self.rank}, alpha={self.alpha}, targets={self.targets}"


class AdaptedDINOv2(nn.Module):
    """Backbone + head where only selected backbone tensors train.

    ``train()`` is overridden so frozen parts stay in eval mode: leaving them in
    train mode would let their normalisation statistics drift even though their
    weights never receive a gradient.
    """

    def __init__(
        self,
        cfg: ModelConfig,
        head_state: dict[str, torch.Tensor] | None = None,
        lora: LoraConfig | None = None,
    ) -> None:
        super().__init__()
        if cfg.mode == "frozen":
            raise ValueError("mode='frozen' trains on cached embeddings; use build_head()")

        self.mode = cfg.mode
        self.backbone = load_dinov2(cfg.backbone, device=None, eval_mode=True)
        self.head = build_head(cfg)
        if head_state is not None:
            self.head.load_state_dict(head_state)

        self.backbone.requires_grad_(False)
        self._trainable_blocks: list[nn.Module] = []
        n_blocks = len(self.backbone.blocks)

        if cfg.mode == "full":
            self.backbone.requires_grad_(True)
            self._trainable_blocks = list(self.backbone.blocks)
        elif cfg.mode == "lastblock":
            self.backbone.blocks[-1].requires_grad_(True)
            self._trainable_blocks = [self.backbone.blocks[-1]]
        elif cfg.mode == "lora":
            lora_cfg = lora or LoraConfig()
            depth = min(lora_cfg.last_n_blocks, n_blocks)
            for block in list(self.backbone.blocks)[-depth:]:
                block.attn.qkv = LoRAQKV(
                    block.attn.qkv,
                    rank=lora_cfg.rank,
                    alpha=lora_cfg.alpha,
                    targets=lora_cfg.targets,
                )
                self._trainable_blocks.append(block)
        else:  # pragma: no cover - guarded by ModelConfig validation
            raise ValueError(f"unhandled mode {cfg.mode!r}")

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        for block in self._trainable_blocks:
            block.train(mode)
        self.head.train(mode)
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # Deliberately not wrapped in no_grad: the unfrozen tensors, whether a
        # whole block or just the LoRA matrices, need gradients.
        return self.head(self.backbone(images))

    def trainable_backbone_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.backbone.parameters() if p.requires_grad]


def build_model(
    cfg: ModelConfig,
    head_state: dict[str, torch.Tensor] | None = None,
    lora: LoraConfig | None = None,
    device=None,
) -> nn.Module:
    """Assemble the model for the requested adaptation mode.

    ``mode='frozen'`` returns just the head: that path consumes cached
    embeddings, which is what makes the probe cheap enough to run on CPU.
    """
    if cfg.mode == "frozen":
        model: nn.Module = build_head(cfg)
        if head_state is not None:
            model.load_state_dict(head_state)
    else:
        model = AdaptedDINOv2(cfg, head_state=head_state, lora=lora)
        assert_expected_trainables(model, cfg, lora)
    return model.to(device) if device is not None else model


def assert_expected_trainables(
    model: AdaptedDINOv2, cfg: ModelConfig, lora: LoraConfig | None
) -> None:
    """Fail loudly if the freeze/unfreeze bookkeeping does not match the mode."""
    names = {n for n, p in model.backbone.named_parameters() if p.requires_grad}
    n_blocks = len(model.backbone.blocks)

    if cfg.mode == "lastblock":
        stray = {n for n in names if not n.startswith(f"blocks.{n_blocks - 1}.")}
        if stray:
            raise RuntimeError(f"mode=lastblock unfroze unexpected tensors: {sorted(stray)[:5]}")
        if not names:
            raise RuntimeError("mode=lastblock unfroze nothing")
    elif cfg.mode == "lora":
        lora_cfg = lora or LoraConfig()
        depth = min(lora_cfg.last_n_blocks, n_blocks)
        expected = {
            f"blocks.{index}.attn.qkv.{target}_{side}.weight"
            for index in range(n_blocks - depth, n_blocks)
            for target in lora_cfg.targets
            for side in ("A", "B")
        }
        if names != expected:
            raise RuntimeError(
                "mode=lora trainable set mismatch\n"
                f"  missing: {sorted(expected - names)}\n"
                f"  extra:   {sorted(names - expected)}"
            )


def optimizer_param_groups(
    model: nn.Module,
    cfg: ModelConfig,
    optim_cfg: OptimConfig,
    lora_cfg: LoraConfig,
) -> list[dict]:
    """Two groups: a small LR for backbone tensors, a larger one for the head."""
    if cfg.mode == "frozen":
        return [{"params": list(model.parameters()), "lr": optim_cfg.head_lr, "name": "head"}]

    backbone_lr = lora_cfg.lr if cfg.mode == "lora" else optim_cfg.backbone_lr
    backbone_params = model.trainable_backbone_parameters()
    if not backbone_params:
        raise RuntimeError(f"mode={cfg.mode} produced no trainable backbone parameters")
    return [
        {"params": backbone_params, "lr": backbone_lr, "name": "backbone"},
        {"params": list(model.head.parameters()), "lr": optim_cfg.head_lr, "name": "head"},
    ]


def build_optimizer(
    model: nn.Module,
    cfg: ModelConfig,
    optim_cfg: OptimConfig,
    lora_cfg: LoraConfig,
) -> torch.optim.Optimizer:
    groups = optimizer_param_groups(model, cfg, optim_cfg, lora_cfg)
    LOGGER.info(
        "Optimiser groups: %s",
        ", ".join(
            f"{g['name']} lr={g['lr']:g} ({sum(p.numel() for p in g['params']):,} params)"
            for g in groups
        ),
    )
    return torch.optim.Adam(
        [{k: v for k, v in g.items() if k != "name"} for g in groups],
        weight_decay=optim_cfg.weight_decay,
    )


def trainable_parameter_names(model: nn.Module) -> list[str]:
    return [name for name, p in model.named_parameters() if p.requires_grad]
