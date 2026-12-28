# ActionMeshV2 · research constraints

[Paper](https://arxiv.org/abs/2612.29558) · [source at faa3d3c](https://github.com/facebookresearch/actionmeshv2/tree/faa3d3c092b989f65af71afe911b18751c54abd8) · [checkpoint tree at 72506f4](https://huggingface.co/facebook/ActionMeshV2/tree/72506f48bfa2f7179dd31c2f8cca6eafd29d113c)

The [FAIR Noncommercial Research License](https://huggingface.co/facebook/ActionMeshV2/blob/72506f48bfa2f7179dd31c2f8cca6eafd29d113c/LICENSE.txt)
restricts use of the materials and outputs to noncommercial research. It also covers derivative distribution.
Keep model files outside source control, NuGet and hosted inference.

## Published files

Each path is relative to the checkpoint tree. The Hugging Face repository is public and ungated.
The original safetensors files are the reference for numerical tests.

| Directory containing `model.safetensors` | Bytes | SHA-256 from Hugging Face LFS |
| --- | ---: | --- |
| `gaussians/coupler` | 2,017,370,136 | `e288b37b3160f7b1bc0c60bbc1639d02893874a328013d938db9494662babfd0` |
| `gaussians/decoupler` | 2,017,370,328 | `94fe05d6fda677c52671efe286c63972ce7614372199608ceb70bce5a2b1f1ac` |
| `mesh/coupler` | 2,017,763,544 | `b7b14eccb772613e21b7fc1457b417b5d0941d62a16600f827b00b4d792a25cb` |
| `mesh/decoupler` | 2,017,763,544 | `b60ead81f5a0acb18cc0fe50e96d26fafd263fa039eca965bc1fed0f4431d414` |
| `motion_diffusion_model` | 6,486,814,196 | `7320dc0d22ead951fffacf251db242cb2ab83f44f9e8b94554cd3d95ad7c6d95` |

## Inspect local checkpoints

The standalone, nonpackable `tools/ActionMeshV2` project checks the size and SHA-256 of each selected file before
opening its tensor map. It never downloads a checkpoint. Keep the original directory structure under the supplied
root. Two mesh files have identical lengths, so byte length alone cannot detect a swap.

```powershell
dotnet run --project tools/ActionMeshV2 -c Release -f net10.0 -- inspect E:\Models\HartsyInference\ActionMeshV2 mesh
```

Use `mesh` or `gaussians` for an encoder and decoder pair, or `motion` for the shared motion model. Verification
prints the digest and tensor and element counts for each file. A successful inspection establishes checkpoint
identity only. For offline tests, run `dotnet test tests/HartsyInference.ActionMeshV2.Tests -c Release`.

## Workflow boundaries

[The release](https://huggingface.co/facebook/ActionMeshV2) follows motion in a video. It separates the identity
of a first-frame 3D asset from 128 deformation nodes per frame. Both representations share the motion network.
A supplied asset is Y-up, aligned with the first frame. Asset creation from video also needs TripoSG for meshes
or TripoSplat for Gaussians. TripoSR in this engine is a different model. Text prompts, text encoders and
image-diffusion controls are outside this interface.

| Input and output | Upstream | ComfyUI custom node | SwarmUI core / diffusers |
| --- | --- | --- | --- |
| Video and GLB to animated mesh | Yes | Yes | No matching integration found |
| Video and PLY to animated Gaussians | Yes | No | No matching integration found |
| Video with first-frame asset generation | Yes | No | No matching integration found |

No matching built-in model was found in the [ComfyUI registry](https://github.com/Comfy-Org/ComfyUI/blob/b893c8950700d42762c6ce08dbd7acf659a384be/comfy/supported_models.py),
[diffusers](https://github.com/huggingface/diffusers/tree/0fe91f0368fa636e43701120873fd4270a2e0915/src/diffusers/pipelines),
[SwarmUI sorter](https://github.com/mcmonkeyprojects/SwarmUI/blob/2ee59f9850466876688d169b9af3083950544102/src/Text2Image/T2IModelClassSorter.cs)
or [Hartsy backend](https://github.com/HartsyAI/SwarmUI-HartsyInference-Backend/blob/cb18eacdf9985034245076052444ed8092d9bd8a/Generation/ModelSupport.cs).
The independent [AnimateMeshGlue node](https://github.com/UnlimitedEditing/ComfyUI-AnimateMeshGlue/tree/30e5bfc55eb4583e0d0dddbe80cc083a806f016c)
covers the supplied-mesh case. The [community GGUF](https://huggingface.co/gguf-org/action-mesh-v2-gguf)
and MLX conversions have no parity evidence here.

## Local C# prototype provenance

The ActionMeshV2 model-specific C# components implement the documented tensor layouts and trained checkpoint interface
with HartsyInference backend operations. The local replay harness was developed against the publisher's Python reference
at faa3d3c. The pinned [upstream software terms](ACTIONMESHV2_FAIR_LICENSE.txt) and the checkpoint terms both restrict
the research materials, their outputs, and distribution of derivatives to the FAIR noncommercial research terms.
Treat the model-specific implementation and fixtures as research material pending a separate distribution decision.
Keep the draft out of the general MIT NuGet packages, hosted inference and model distribution. The local fixture is
an upstream-generated trajectory from the supplied kangaroo example and is never checked into this repository.
