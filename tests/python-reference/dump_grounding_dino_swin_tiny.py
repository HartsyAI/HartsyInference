"""Writes the fixture of GroundingDinoSwinBackboneTests: transformers' own SwinBackbone, the backbone class of its Grounding DINO, at a tiny size.

Four stages of two blocks with window 4 on a 37x50 image: the image is padded to the patch size, the 10x13 and 5x7 grids are padded to the window and by
the patch merging, and the later grids are no larger than a window.
Run: python -I dump_grounding_dino_swin_tiny.py --out tests/HartsyInference.Vision.Tests/Fixtures/grounding_dino_swin_tiny.safetensors
"""

import argparse

import torch
import transformers
from safetensors.torch import save_file
from transformers import SwinBackbone, SwinConfig

PREFIX = "model.backbone.conv_encoder.model"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    torch.manual_seed(11)
    torch.set_grad_enabled(False)
    config = SwinConfig(embed_dim=4, depths=[2, 2, 2, 2], num_heads=[1, 1, 2, 4], window_size=4, mlp_ratio=4.0, drop_path_rate=0.0,
                        out_features=["stage2", "stage3", "stage4"])
    model = SwinBackbone(config).eval()
    for name, parameter in model.named_parameters():
        parameter.copy_(torch.randn_like(parameter) * (0.3 if parameter.ndim > 1 else 0.5) + (1.0 if "norm" in name and name.endswith("weight") else 0.0))
    pixels = torch.randn(1, 3, 37, 50)
    maps = model(pixels).feature_maps
    tensors = {f"{PREFIX}.{name}": value for name, value in model.state_dict().items() if "relative_position_index" not in name}
    tensors["pixels"] = pixels
    for index, feature in enumerate(maps):
        tensors[f"stage{index + 2}_out"] = feature
        print(f"stage{index + 2}", tuple(feature.shape), float(feature.abs().max()))
    save_file({name: value.detach().clone().contiguous() for name, value in tensors.items()}, args.out,
              metadata={"torch": torch.__version__, "transformers": transformers.__version__})
    print(f"wrote {args.out}: {len(tensors)} tensors")


if __name__ == "__main__":
    main()
