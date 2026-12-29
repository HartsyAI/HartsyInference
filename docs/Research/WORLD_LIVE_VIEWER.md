# World live viewer

`hartsy world --view` displays frames as the run writes PNGs and MP4. Hold a key to move.
Esc, Q or closing the window ends the run and saves generated frames. SANA-WM controls
the camera. Moving forward too close can smear the subject. Pull back with S.

## Running it

Use the [streaming release layout](SANA_WM_STREAMING.md) and a local seed image.

```bash
hartsy world -m sana-wm-streaming --model-path "./World/SanaWm/streaming/sana_dit/model.safetensors" --image "./seed.png" \
    --prompt "a sunlit garden" --intrinsics 800,800,640,352 --actions "s-24" --unbounded --view -o "./out"
```

The window needs a display (`DISPLAY` or `WAYLAND_DISPLAY`); without one, `--view` fails before the model loads. The window takes
keys only while it has focus, so click it after it opens. Esc or Q, or closing the window, ends the run.

## Cadence: how keys become actions

A control scheme declares how its session takes actions:

- **`OnChange`** (SANA-WM streaming). The held key set is sent when it changes, and the session applies it to every later
  chunk. Holding `w` sends one action; auto-repeat changes nothing.
- **`PerStep`** (Oasis, DIAMOND). A session that ends whenever its action queue drains needs one action per step. The stream sends
  the current held action before each step and asks again. Oasis re-seeds each step from its last frame, so control lags by one
  generated frame; DIAMOND renders one frame per action. Both stop after `--frames` frames under `--view`, since neither can run
  unbounded; the window stays open to show them.

Only keys the scheme declares are tracked. The window reports key names as they are pressed (`W`, `Space`, `LeftShift`, `Up`).

## Pacing and lag

Frames are played at the plan's frame rate. Playback starts after one second of frames (or the whole buffer if smaller), and a
rebuffer after an underrun resumes at a quarter second. A chunked stream buffers two seconds of video. A per-step stream buffers two
frames, because its buffer is its control lag. When the buffer is full the stream waits, so generation is held back rather than
letting control lag grow. The window shows the buffered seconds, the frames shown and generated, and the delivered frame rate
against the play rate. The delivered rate is measured up to the end of the stream, so a window left open after the run keeps the
run's figure. A full buffer can hide generation time from the consumer. When the delivered rate is below the play rate, the buffer drains and the window says it is waiting for
generation.

A key press reaches the picture after the buffered video plays out and the next chunk generates: at most the buffer plus one
chunk's generation time. On SANA-WM streaming a chunk is 24 frames, 1.5 seconds of video at 16 fps. Before the speed pass the
RTX 4090 delivered about 9 frames per second on this seed, because PNG encoding on the consumer thread set the pace; after it, about
14 frames per second, limited by generation.

## Limits, stated plainly

- Oasis batches each step: a key change reaches the picture a frame later, and the model sees only the last frame, not its
  history.
- DIAMOND's picture moves at the model's pace, not the frame rate.
- `--view` and `--interactive` cannot be combined. `--actions` is refused with `--view` for a per-step model; steer it with the keys.
- A per-step model under `--view` stops after `--frames` frames, since Oasis and DIAMOND cannot run unbounded.
- Avalonia on macOS wants the process's main thread, and the window runs on its own thread. Only Linux (X11 or Wayland) has been
  run here; Windows and macOS are unverified.
- A batch model with no live control (SANA-WM stage 1) plays its clip when the run completes, and the window says so.

## Adding a control scheme for a new world model

A new model adds a scheme and nothing else; the viewer reads the scheme from the catalog and never names a model.

1. Add a class in `src/HartsyInference.Engine/Worlds/` that implements `IWorldControlScheme`: a `Name`, the `Cadence`, the
   `Controls` list (key name and label for the legend), a one-line `Note`, and `ActionFor(heldKeys)`, which returns the action
   string the session takes. Pick `OnChange` if the session holds the last action, `PerStep` if it consumes one action per step.
   Expose it as a shared `Instance` the way `SanaWmControlScheme` does.
2. Declare it on the model's `WorldCapabilities` in `ModelCatalog`: `LiveControls = YourScheme.Instance`. Models without live
   control leave it null.
3. Test the mapping in `tests/HartsyInference.Engine.Tests/Worlds/WorldControlSchemeTests.cs`. Check every action string
   against the model's own action parser (for SANA-WM, `SanaWmAction.ParseKeys`), not only against a string you wrote.

Esc and Q are reserved for stopping a run; a scheme must not declare them. Key names compare case-insensitively.

## Evidence

Two live runs on the RTX 4090 (`CUDA_VISIBLE_DEVICES=0`, the 4090 under the default device order), both under the GPU lock,
both `sana-wm-streaming --unbounded --view` with the seed still framed from behind the character and the opening script `s-24`:

- Run 1: keys `w` (3 s), `a` (2 s) and `l` (2 s) sent with real X key events. The window showed the live frames, `Held` changed
  with each key, Esc stopped the run, and the CLI wrote 560 PNGs and an MP4 of 35.0 s at 16 fps, 1280x704. The process exited 0.
- Run 2, the same command: keys `w`, `a` and `l` again, with screenshots taken while each key was held. The HUD read `Held: W`
  and `Held: L` at those moments. The stream delivered about 10 frames per second against 16 to play, so the buffer ran down to
  a tenth of a second and the window showed "Waiting for generation". The run wrote 223 PNGs and a 13.9 s MP4, and Esc stopped it.

![Live window during run 2: w held, HUD reads Held: W](images/world-viewer-w-held.jpg)

![Live window during run 2: l held, playback waiting for generation](images/world-viewer-starved.jpg)
