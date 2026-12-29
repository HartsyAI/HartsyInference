# CoWTracker2 research notes

The engine can describe sparse point tracks. The model is **unimplemented**. There is no download, registered model,
weight loader, inference route or parity claim here.

## Release and usage

- [Reference repository](https://github.com/facebookresearch/cowtracker2/tree/92daf71bb53d19567094cc565835834e59cce238)
- [Model card and file list](https://huggingface.co/facebook/cowtracker2/tree/ba58b873b63bee1ef8193b691232389fb743c4ba)
- `cowtracker2.safetensors` is listed as 3,883,348,916 bytes. The publisher's SHA-256 is
  `207ddcc0e8aca0edd618d631d7c1089db079dbadb60d41c1a19b76d73b9d8587`. These are repository metadata.
  No local checkpoint was used to obtain them.

Both the [repository licence](https://github.com/facebookresearch/cowtracker2/blob/92daf71bb53d19567094cc565835834e59cce238/LICENSE)
and the [weights licence](https://huggingface.co/facebook/cowtracker2/blob/ba58b873b63bee1ef8193b691232389fb743c4ba/LICENSE)
specify FAIR Noncommercial Research License terms. Use or distribution constitutes acceptance. Research materials
and their outputs are restricted to noncommercial research, with an acceptable use policy. Distribution of materials
or derivatives requires the same terms and a licence copy. Publications must acknowledge the research materials.
Keep any evaluation local to an authorised research environment. This note supplies no upstream code, weights or outputs.

## Point coordinates and confidence

Flatten prompts and their clicks in input order. Preserve each zero-based query index through time grouping.
Emit one `VisionTrackedPoint` per query per frame, including earlier frames and occlusions.
`VisionResult.PointTracks` and the API/CLI `pointTracks` use source pixels with top-left centre (0.5,0.5).
Subtract 0.5 before prediction and restore it after rescaling. Mask tracks stay in `Tracks`.
Keep visibility, position confidence and physical motion separate. Camera motion alone can move a point.

## Before enabling inference

- Compare headers, normalization, patch and special tokens, attention and feature taps with `VggtOmegaAggregator`.
- Check bidirectional explicit queries including support points before grid or masked-grid sampling.
- Capture an authorized moving-object clip with a stationary background, occlusion and multiple query times.
  Compare raw positions and three scores before thresholds. Check long windows and time cold and warm runs.
- Gate research use before loading. Reject unsupported prompts, preserve timestamps and release buffers on cancellation.
