"""Is the end-of-clip patch in the sampled latents? Usage: python latent_scan.py <latents.safetensors> [cell_x0 cell_x1 cell_y0 cell_y1]   (needs torch or numpy with safetensors; the venv has them)
The latents are [1, 32, T, H, W] (the sampler's output, before the VAE's scaling). Per latent frame: RMS, max |z| and where it is (channel, y, x). Then, for the patch's latent cell (default x 32-35, y 12-16:
the patch at x 520-555, y 195-265 of an 864x480 frame, 16 px per cell), the cell's RMS and max |z| per frame against the same-size cells elsewhere in that frame (percentile rank of the cell's RMS). The last column is the RMS of the step from the previous latent frame
(z[f] - z[f-1]) relative to the median step: the chunk boundaries of an 81-frame clip are at latent frames 5, 9, 13, 17 (steps 4-5, 8-9, 12-13, 16-17); a jump there that the other steps do not show would be the sampler."""
import sys
import numpy as np
from safetensors import safe_open

path = sys.argv[1]
x0, x1, y0, y1 = (int(v) for v in sys.argv[2:6]) if len(sys.argv) >= 6 else (32, 36, 12, 17)
with safe_open(path, framework="np") as f:
    z = f.get_tensor("latents")[0].astype(np.float32)          # [C, T, H, W]
c, t, h, w = z.shape
print(f"latents {z.shape}; patch cell x {x0}-{x1 - 1}, y {y0}-{y1 - 1}; overall RMS {np.sqrt((z ** 2).mean()):.3f}, max |z| {np.abs(z).max():.2f}")
steps = [float(np.sqrt(((z[:, i] - z[:, i - 1]) ** 2).mean())) for i in range(1, t)]
median_step = float(np.median(steps)) if steps else 1.0
print("frame   rms  max|z|  at (c, y, x)   | patch cell: rms  max|z|  rms percentile among same-size cells of the frame | step from previous frame (x median)")
for i in range(t):
    fr = z[:, i]
    k = int(np.abs(fr).argmax()); ci, yi, xi = np.unravel_index(k, fr.shape)
    step = f"{steps[i - 1] / median_step:5.2f}x" if i > 0 else "   - "
    cell = fr[:, y0:y1, x0:x1] if y1 <= h and x1 <= w else None
    if cell is None:
        print(f"{i:5d} {np.sqrt((fr ** 2).mean()):6.3f} {np.abs(fr).max():7.2f}  ({ci:2d},{yi:2d},{xi:2d})   | cell outside the grid | {step}"); continue
    ch, cw = y1 - y0, x1 - x0
    rms = [np.sqrt((fr[:, a:a + ch, b:b + cw] ** 2).mean()) for a in range(0, h - ch + 1) for b in range(0, w - cw + 1)]
    mine = np.sqrt((cell ** 2).mean())
    print(f"{i:5d} {np.sqrt((fr ** 2).mean()):6.3f} {np.abs(fr).max():7.2f}  ({ci:2d},{yi:2d},{xi:2d})   | {mine:6.3f} {np.abs(cell).max():7.2f}  {100.0 * np.mean(np.array(rms) <= mine):5.1f}%   | {step}")
