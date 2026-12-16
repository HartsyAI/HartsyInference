"""Writes the small Swin fixture of SwinOpsTests: transformers' own SwinLayer and SwinPatchMerging with random weights.

The grid is 7x9 with window 4, so it is padded on both axes, the shifted block wraps on both, and the patch merging pads an odd grid.
Run: python -I dump_swin_tiny.py --out tests/HartsyInference.Vision.Tests/Fixtures/swin_tiny.safetensors
"""

import argparse

import torch
import transformers
from safetensors.torch import save_file
from transformers import SwinConfig
from transformers.models.swin.modeling_swin import SwinLayer, SwinPatchMerging

HEIGHT, WIDTH, DIM, HEADS, WINDOW = 7, 9, 8, 2, 4


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    torch.manual_seed(7)
    torch.set_grad_enabled(False)
    config = SwinConfig(window_size=WINDOW, mlp_ratio=2.0, qkv_bias=True, hidden_act="gelu", drop_path_rate=0.0,
                        hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)
    tokens = torch.randn(1, HEIGHT * WIDTH, DIM)
    tensors = {"input": tokens}
    hidden = tokens
    for index, shift in enumerate((0, WINDOW // 2)):
        layer = SwinLayer(config, DIM, (HEIGHT, WIDTH), HEADS, shift_size=shift).eval()
        layer.attention.self.relative_position_bias_table.copy_(torch.randn_like(layer.attention.self.relative_position_bias_table))
        hidden = layer(hidden, (HEIGHT, WIDTH))[0]
        for name, value in layer.state_dict().items():
            if "relative_position_index" not in name:
                tensors[f"block{index}.{name}"] = value
        tensors[f"block{index}_out"] = hidden
    merging = SwinPatchMerging((HEIGHT, WIDTH), DIM).eval()
    tensors["merging.norm.weight"] = merging.norm.weight
    tensors["merging.norm.bias"] = merging.norm.bias
    tensors["merging.reduction.weight"] = merging.reduction.weight
    tensors["merging_out"] = merging(hidden, (HEIGHT, WIDTH))
    save_file({name: value.detach().clone().contiguous() for name, value in tensors.items()}, args.out,
              metadata={"torch": torch.__version__, "transformers": transformers.__version__})
    print(f"wrote {args.out}: {len(tensors)} tensors")


if __name__ == "__main__":
    main()
