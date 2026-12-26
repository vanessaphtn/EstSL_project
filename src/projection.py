"""Frame-wise pose projections. They operate on the last dimension of [B, T, D]."""

import torch.nn as nn

ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU, "tanh": nn.Tanh}
INITIALIZERS = {
    "pytorch": None,
    "xavier-uniform": nn.init.xavier_uniform_,
    "xavier-normal": nn.init.xavier_normal_,
}
NORMALIZATIONS = ("none", "hidden", "output", "both")


def build_projection(
    input_dim,
    output_dim,
    *,
    projection="linear",
    hidden_dims=(),
    activation=None,
    dropout=0.0,
    normalization="none",
    bias=False,
    init="xavier-uniform",
):
    """Build the trainable mapping into T5's embedding space.

    The hidden widths determine the number of linear transformations. With
    hidden_dims=(512, 1024) there are three linear layers including the output.
    Only the new layers are initialized here. T5 is never reinitialized.
    """
    hidden_dims = tuple(hidden_dims)
    if projection not in ("linear", "mlp"):
        raise ValueError("Choose linear or mlp")
    if min(input_dim, output_dim, *hidden_dims) < 1:
        raise ValueError("All layer widths must be positive")
    if projection == "linear" and hidden_dims:
        raise ValueError("Specify --projection mlp when supplying --hidden-dims")
    if projection == "mlp" and not hidden_dims:
        raise ValueError("An MLP needs at least one hidden width, e.g. --hidden-dims 512")
    if projection == "mlp" and activation is None:
        activation = "relu"
    if (
        activation is not None and activation not in ACTIVATIONS
    ) or normalization not in NORMALIZATIONS:
        raise ValueError("Unknown projection activation or normalization")
    if init not in INITIALIZERS or not 0 <= dropout < 1:
        raise ValueError("Check projection initialization and dropout (0 <= p < 1)")
    if not hidden_dims and (
        dropout or normalization in ("hidden", "both") or activation is not None
    ):
        raise ValueError("Hidden activation, dropout and hidden normalization require an MLP")

    def linear(n_in, n_out):
        layer = nn.Linear(n_in, n_out, bias=bias)
        initialize = INITIALIZERS[init]
        if initialize is not None:
            initialize(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        return layer

    layers = []
    width = input_dim
    for hidden in hidden_dims:
        layers.append(linear(width, hidden))
        if normalization in ("hidden", "both"):
            layers.append(nn.LayerNorm(hidden))
        layers.append(ACTIVATIONS[activation]())
        if dropout:
            layers.append(nn.Dropout(dropout))
        width = hidden
    layers.append(linear(width, output_dim))
    if normalization in ("output", "both"):
        layers.append(nn.LayerNorm(output_dim))
    return layers[0] if len(layers) == 1 else nn.Sequential(*layers)
