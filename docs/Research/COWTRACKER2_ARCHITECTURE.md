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

## What the result needs to represent

A prompt can contain multiple clicks. The same object can have prompts in multiple frames. A sparse tracker returns
a position per input query per frame, including frames preceding the query. The source frame and object alone can
therefore never identify a click uniquely. Flatten prompts in input order, then their points, and preserve that
zero-based query index when a predictor groups work by query frame. Include each estimate even during occlusion.
Keep visibility, confidence in the location, and probability of physical motion separate. A stationary object can move
across the image during camera motion.

`VisionResult.PointTracks` carries those observations as `VisionTrackedPoint` records. Object-mask tracking continues to
use `Tracks`. An API result and the CLI frame sidecar both use `pointTracks` with coordinates in source pixels and
top-left centre at (0.5, 0.5). The published predictor uses (0, 0) there, so convert by subtracting 0.5 before the
predictor and adding it back after mapping predictions to source resolution. Apply that conversion once only.

## Open implementation work

1. Inspect checkpoint names, shapes and dtypes against the pinned predictor. Check whether the existing
   `VggtOmegaAggregator` can supply exactly the required features. Compare normalization, patch locations, special
   tokens, frame attention pattern and feature taps before reusing weights or the DPT feature path.
2. Validate explicit point queries first. The published predictor groups queries by time, processes clips in both
   directions and augments explicit queries with nearby support points. Grid and masked-grid modes have different
   sampling semantics. Avoid silently substituting one for the other.
3. Capture an authorised reference run on a short moving object with a static background, occlusion, and queries at
   distinct times. Compare positions in original pixels and all three score arrays before applying any threshold.
   Record cold load and warm inference time separately. Check long-window handling separately.
4. Gate any research model before loading it, reject unsupported prompts, preserve timestamps and release frame
   buffers on cancellation. A real-weight check is required before listing a runnable model or claiming parity.
