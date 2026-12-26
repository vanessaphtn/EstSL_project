"""Configurable pose-to-text architecture for the project's T5 and mT5 checkpoints.

Use the same PoseConfig for the loader and the model. Step 9's standalone
loader retains its interim defaults. This entry point sets the Step 10 defaults.
"""

import json
from dataclasses import dataclass, fields
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .dataset import ROOT, make_loader
from .projection import ACTIVATIONS, INITIALIZERS, NORMALIZATIONS, build_projection

# Names under models/, with the expected family and hidden width.
MODELS = {
    "t5-small": ("t5", 512),
    "t5-base": ("t5", 768),
    "t5-large": ("t5", 1024),
    "t5-v1_1-base": ("t5", 768),
    "mt5-base": ("mt5", 768),
}


@dataclass(frozen=True)
class PoseConfig:
    """Shared defaults for scripts using this architecture. See README Step 10."""

    model: str = "t5-v1_1-base"
    keypoints: int = 75
    projection: str = "linear"
    hidden_dims: tuple[int, ...] = ()
    activation: str | None = None
    dropout: float = 0.0
    normalization: str = "none"
    bias: bool = False
    init: str = "xavier-uniform"
    freeze_projection: bool = False
    freeze_encoder: bool = False
    freeze_decoder: bool = False
    frame_stride: int = 2
    max_frames: int = 256
    max_target_tokens: int = 128
    batch_size: int = 128
    beams: int = 5

    def __post_init__(self):
        # JSON and argparse deserialize tuples as lists.
        object.__setattr__(self, "hidden_dims", tuple(self.hidden_dims))
        if self.projection == "mlp" and self.activation is None:
            object.__setattr__(self, "activation", "relu")
        if self.model not in MODELS or self.keypoints not in (75, 128):
            raise ValueError("Unknown model or unsupported XY layout")
        if min(self.frame_stride, self.max_frames, self.batch_size, self.beams) < 1:
            raise ValueError("Stride, frame limit, batch size and beam count must be positive")
        if self.max_target_tokens < 2:
            raise ValueError("The token cap must allow a token and EOS")

    @classmethod
    def from_args(cls, args):
        return cls(**{field.name: getattr(args, field.name) for field in fields(cls)})

    def loader(self, tokenizer, *, batch_size=None, **options):
        """Pass dataset, split, target_language and other Step 9 options here."""
        return make_loader(
            tokenizer,
            keypoints=self.keypoints,
            frame_stride=self.frame_stride,
            max_frames=self.max_frames,
            max_target_tokens=self.max_target_tokens,
            batch_size=self.batch_size if batch_size is None else batch_size,
            **options,
        )


def add_model_arguments(parser):
    """Reuse these CLI flags in later training and evaluation scripts."""
    d = PoseConfig()
    group = parser.add_argument_group("Pose inputs and text model")
    group.add_argument("--model", choices=MODELS, default=d.model)
    group.add_argument("--keypoints", type=int, choices=(75, 128), default=d.keypoints)
    group.add_argument("--frame-stride", type=int, default=d.frame_stride)
    group.add_argument("--max-frames", type=int, default=d.max_frames)
    group.add_argument("--max-target-tokens", type=int, default=d.max_target_tokens)
    group.add_argument(
        "--batch-size",
        type=int,
        default=d.batch_size,
        help="Full loader batch size. The CPU check uses only a small sample.",
    )
    group.add_argument("--beams", type=int, default=d.beams)
    group = parser.add_argument_group("Pose projection only")
    group.add_argument("--projection", choices=("linear", "mlp"), default=d.projection)
    group.add_argument(
        "--hidden-dims",
        nargs="+",
        type=int,
        default=d.hidden_dims,
        help="One positive width per hidden layer, for example 512 1024",
    )
    group.add_argument(
        "--activation",
        choices=ACTIVATIONS,
        default=d.activation,
        help="MLP hidden activation (ReLU by default)",
    )
    group.add_argument(
        "--dropout", type=float, default=d.dropout, help="After each hidden activation"
    )
    group.add_argument("--normalization", choices=NORMALIZATIONS, default=d.normalization)
    group.add_argument("--bias", action="store_true", help="Add biases to projection linear layers")
    group.add_argument("--init", choices=INITIALIZERS, default=d.init)
    group = parser.add_argument_group("Freezing")
    group.add_argument("--freeze-projection", action="store_true")
    group.add_argument("--freeze-encoder", action="store_true")
    group.add_argument(
        "--freeze-decoder",
        action="store_true",
        help="Includes shared text embeddings and the vocabulary output layer",
    )


class PoseT5(nn.Module):
    """Project pose frames and pass their embeddings directly to the T5 encoder."""

    def __init__(self, backbone, config):
        super().__init__()
        self.t5 = backbone
        self.settings = config
        self.input_dim = 2 * config.keypoints
        self.output_dim = backbone.config.d_model
        self.projection = build_projection(
            self.input_dim,
            self.output_dim,
            projection=config.projection,
            hidden_dims=config.hidden_dims,
            activation=config.activation,
            dropout=config.dropout,
            normalization=config.normalization,
            bias=config.bias,
            init=config.init,
        )
        self._set_trainable()

    def parameter_groups(self):
        """Disjoint groups. The pose encoder never looks up text token IDs.

        Shared text embeddings therefore follow the decoder freeze flag.
        Original T5 also ties its vocabulary output weight to the same table.
        """
        shared = list(self.t5.shared.parameters())
        shared_ids = {id(p) for p in shared}

        def private(module):
            return [p for p in module.parameters() if id(p) not in shared_ids]

        groups = {
            "projection": list(self.projection.parameters()),
            "encoder": private(self.t5.encoder),
            "decoder": private(self.t5.decoder),
            "text_embeddings": shared,
            "output_head": private(self.t5.lm_head),
        }
        ids = [id(p) for group in groups.values() for p in group]
        if len(set(ids)) != len(ids) or set(ids) != {id(p) for p in self.parameters()}:
            raise RuntimeError("Unexpected shared or unassigned weights in this backbone")
        return groups

    def _set_trainable(self):
        frozen = self.settings
        for name, params in self.parameter_groups().items():
            if name == "projection":
                freeze = frozen.freeze_projection
            elif name == "encoder":
                freeze = frozen.freeze_encoder
            else:
                freeze = frozen.freeze_decoder
            for param in params:
                param.requires_grad_(not freeze)
        self.train(self.training)

    def train(self, mode=True):
        """Frozen layers also disable dropout. Gradients can still pass through them."""
        super().train(mode)
        if self.settings.freeze_projection:
            self.projection.eval()
        if self.settings.freeze_encoder:
            self.t5.encoder.eval()
        if self.settings.freeze_decoder:
            self.t5.decoder.eval()
            self.t5.shared.eval()
            self.t5.lm_head.eval()
        return self

    def parameter_counts(self):
        counts = {}
        for name, params in self.parameter_groups().items():
            total = sum(p.numel() for p in params)
            trainable = sum(p.numel() for p in params if p.requires_grad)
            counts[name] = dict(total=total, trainable=trainable, frozen=total - trainable)
        counts["total"] = {
            key: sum(row[key] for row in counts.values())
            for key in ("total", "trainable", "frozen")
        }
        return counts

    def project(self, pose, attention_mask):
        if pose.ndim != 3 or pose.size(-1) != self.input_dim:
            raise ValueError(
                f"Expected pose [batch, frames, {self.input_dim}], got {tuple(pose.shape)}"
            )
        if attention_mask.shape != pose.shape[:2]:
            raise ValueError("Frame mask must have shape [batch, frames]")
        # Bias or layer normalization can make projected padding nonzero.
        embeddings = self.projection(pose)
        return embeddings.masked_fill(~attention_mask.bool().unsqueeze(-1), 0)

    def forward(self, pose, attention_mask, labels):
        if labels.ndim != 2 or labels.size(0) != pose.size(0):
            raise ValueError("Expected labels [batch, target tokens]")
        return self.t5(
            inputs_embeds=self.project(pose, attention_mask),
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
            return_dict=True,
        )

    @torch.no_grad()
    def generate(self, pose, attention_mask, *, max_new_tokens=None, num_beams=None):
        """Generate token IDs using only pose and its frame mask. One beam is greedy."""
        was_training = self.training
        self.eval()
        try:
            return self.t5.generate(
                inputs_embeds=self.project(pose, attention_mask),
                attention_mask=attention_mask,
                max_new_tokens=self.settings.max_target_tokens
                if max_new_tokens is None
                else max_new_tokens,
                num_beams=self.settings.beams if num_beams is None else num_beams,
                do_sample=False,
                use_cache=True,
                return_dict_in_generate=False,
            )
        finally:
            self.train(was_training)


def build_model(config, models_dir=ROOT / "models"):
    """Read a complete local Step 8 checkpoint, with no network fallback."""
    folder = Path(models_dir) / config.model
    family, width = MODELS[config.model]
    if not (folder / "config.json").is_file():
        raise FileNotFoundError(f"Missing {folder / 'config.json'}. Check README Step 8.")
    raw = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if (raw.get("model_type"), raw.get("d_model")) != (family, width):
        raise ValueError(f"Unexpected family or width for {folder}")
    safe = (folder / "model.safetensors").is_file()
    if not safe and not (folder / "pytorch_model.bin").is_file():
        raise FileNotFoundError(f"Missing weights in {folder}. Check README Step 8.")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    t5, report = AutoModelForSeq2SeqLM.from_pretrained(
        folder,
        local_files_only=True,
        weights_only=True,
        use_safetensors=safe,
        output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if report.get(key):
            raise RuntimeError(f"Incomplete load from {folder} ({key}): {str(report[key])[:500]}")
    if len(tokenizer) > t5.config.vocab_size or (
        tokenizer.pad_token_id,
        tokenizer.eos_token_id,
    ) != (t5.config.pad_token_id, t5.config.eos_token_id):
        raise ValueError(f"Incompatible tokenizer for {folder}")
    # Check actual tensor sharing. Transformers 5.x can report a tie warning
    # when T5 v1.1 and mT5 load separate text embeddings and output weights.
    tied = t5.shared.weight is t5.lm_head.weight
    if tied != raw.get("tie_word_embeddings", True):
        raise RuntimeError("Actual vocabulary output weight sharing differs from config.json")
    pad = t5.config.pad_token_id
    if pad is None or getattr(t5.config, "decoder_start_token_id", pad) not in (None, pad):
        raise ValueError("Expected the T5 decoder to start with the pad token")
    for settings in (t5.config, t5.generation_config):
        settings.decoder_start_token_id = pad
        settings.pad_token_id = pad
    return PoseT5(t5, config), tokenizer
