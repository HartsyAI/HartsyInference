"""Reference for SilentCipher (Sony Research, MIT code): runs the upstream networks (model.py, stft.py of SesameAILabs/silentcipher at
d46d7d0893a583d8968ab3a6626e2289faec9152, the fork Aratako/Irodori-TTS follows) with the sony/silentcipher weights (a1c4d021905e0dc5b24be5f68db5fc4dba410ee1,
44_1_khz/73999_iteration) through the same signal path as upstream's server.py `encode_wav` / `decode_wav` at 44.1 kHz, where no resampling happens
(server.py needs torchaudio, librosa and pydub, which this script does not import). Read model.py and stft.py of --src before running; they are executed.

    python -I -X utf8 silentcipher_ref.py dump --src DIR --ckpt DIR --wav clip44k.wav --out dump.safetensors
    python -I -X utf8 silentcipher_ref.py decode --src DIR --ckpt DIR --wav marked.wav     # prints the payload and confidence as upstream's decode_wav reads it
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml
from scipy import stats as st

PAYLOAD = [73, 82, 68, 84, 83]  # "IRDTS", the Irodori-TTS payload
AVERAGE_ENERGY_VCTK = 0.002837200844477648


def load_upstream(src: Path):
    pkg = types.ModuleType("sc")
    pkg.__path__ = [str(src)]
    sys.modules["sc"] = pkg
    mods = {}
    for name in ("model", "stft"):
        spec = importlib.util.spec_from_file_location(f"sc.{name}", src / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"sc.{name}"] = mod
        spec.loader.exec_module(mod)
        mods[name] = mod
    return mods["model"], mods["stft"]


def unwrap(sd):
    return {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}


def build(src: Path, ckpt: Path):
    model, stft = load_upstream(src)
    cfg = types.SimpleNamespace(**yaml.safe_load((ckpt / "hparams.yaml").read_text(encoding="utf-8")))
    enc = model.Encoder(n_layers=cfg.enc_n_layers, message_dim=cfg.message_dim, out_dim=32,
                        message_band_size=cfg.message_band_size, n_fft=cfg.N_FFT)
    dec_c = model.CarrierDecoder(config=cfg, conv_dim=96, n_layers=cfg.dec_c_n_layers, message_band_size=cfg.message_band_size)
    dec_m = model.MsgDecoder(message_dim=cfg.message_dim, message_band_size=cfg.message_band_size)
    for net, name in ((enc, "enc_c"), (dec_c, "dec_c"), (dec_m, "dec_m_0")):
        net.load_state_dict(unwrap(torch.load(ckpt / f"{name}.ckpt", map_location="cpu", weights_only=True)))
        pass  # upstream never calls eval(): BatchNorm runs on the statistics of each clip (see the engine's SilentCipherLayer)
    return cfg, enc, dec_c, dec_m, stft.STFT(cfg.N_FFT, cfg.HOP_LENGTH)


def letters(cfg, patch_len, symbols):
    index = np.concatenate((np.array(symbols) + 1, [0]))
    one_hot = np.identity(cfg.message_dim)[index]
    reps = patch_len // cfg.message_len
    msg = np.tile(one_hot.T, (1, reps))
    if patch_len % cfg.message_len:
        msg = np.concatenate([msg, one_hot.T[:, 0:patch_len % cfg.message_len]], axis=1)
    return msg


def two_bit_symbols(payload):
    bits = "".join("{0:08b}".format(b) for b in payload)
    return [int(bits[i * 2:i * 2 + 2], 2) for i in range(len(bits) // 2)]


def encode(cfg, enc, dec_c, stft, y, payload, steps):
    """server.py encode_wav at the model's own sample rate. `steps` collects the intermediate tensors."""
    with torch.no_grad():
        power = torch.mean(y ** 2)
        y = y * torch.sqrt(torch.tensor(AVERAGE_ENERGY_VCTK) / power)
        y = y.unsqueeze(0).unsqueeze(0)
        carrier, phase = stft.transform(y.squeeze(1))
        carrier, phase = carrier[:, None], phase[:, None]
        msgs = letters(cfg, carrier.shape[3], two_bit_symbols(payload))
        msg_enc = torch.tensor(msgs, dtype=torch.float32)[None, None]
        carrier_enc = enc(carrier)
        msg_enc = enc.transform_message(msg_enc)
        merged = torch.cat((carrier_enc, carrier.repeat(1, 32, 1, 1), msg_enc.repeat(1, 32, 1, 1)), dim=1)
        info = dec_c(merged, cfg.message_sdr)
        steps.update(carrier=carrier[0, 0], phase=phase[0, 0], pattern=info[0, 0, :cfg.message_band_size].clone())
        info = info * (torch.mean(carrier ** 2, dim=(2, 3), keepdim=True) ** 0.5)
        info = -info
        recon = torch.nn.functional.relu(info + carrier)
        steps["reconstructed"] = recon[0, 0]
        stft.num_samples = y.shape[2]
        out = stft.inverse(recon.squeeze(1), phase.squeeze(1))[0, 0]
        return out * torch.sqrt(power / torch.tensor(AVERAGE_ENERGY_VCTK))


def decode(cfg, dec_m, stft, y):
    """server.py decode_wav at the model's own sample rate, no phase-shift search. Returns (payload, confidence, symbols); payload is None when upstream finds no message."""
    with torch.no_grad():
        power = torch.mean(y ** 2)
        y = y * torch.sqrt(torch.tensor(AVERAGE_ENERGY_VCTK) / power)
        carrier, _ = stft.transform(y.unsqueeze(0).unsqueeze(0).squeeze(1))
        carrier = carrier[:, None]
        rec = dec_m(carrier)
        pred = torch.argmax(rec[0, 0], dim=0).numpy()
        symbols = pred.copy()
        pred = pred[0:int(rec.shape[3] / cfg.message_len) * cfg.message_len].reshape([-1, cfg.message_len])
        ord_values = st.mode(pred, keepdims=False).mode
        if not np.any(ord_values == 0):  # upstream raises here ("Could not find message"): nothing is embedded
            return None, 0.0, symbols
        end_char = np.min(np.nonzero(ord_values == 0)[0])
        confidence = float(np.mean((pred == ord_values[None]).astype(np.float32)))
        ord_values = np.concatenate([ord_values[end_char + 1:], ord_values[:end_char]], axis=0)
        try:
            bits = "".join(f"{v - 1:02b}" for v in ord_values)
            return [int(bits[i * 8:i * 8 + 8], 2) for i in range(len(bits) // 8)], confidence, symbols
        except ValueError:  # a zero symbol inside the row: upstream's decode_wav fails here ("Could not find message")
            return None, confidence, symbols


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["dump", "decode"])
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--wav", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--seconds", type=float, default=0.0, help="keep this many seconds of the clip (0 = all)")
    a = p.parse_args()

    cfg, enc, dec_c, dec_m, stft = build(a.src, a.ckpt)
    audio, sr = sf.read(a.wav, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio[:, 0]
    if sr != cfg.SR:
        raise SystemExit(f"{a.wav} is {sr} Hz; this reference runs at {cfg.SR} Hz (resampling needs torchaudio).")
    if a.seconds > 0:
        audio = audio[: int(a.seconds * sr)]
    y = torch.from_numpy(np.ascontiguousarray(audio))

    if a.mode == "decode":
        payload, conf, _ = decode(cfg, dec_m, stft, y)
        print(f"payload={payload} confidence={conf:.6f}")
        return

    from safetensors.numpy import save_file
    steps: dict = {}
    marked = encode(cfg, enc, dec_c, stft, y, PAYLOAD, steps)
    payload, conf, symbols = decode(cfg, dec_m, stft, marked)
    _, _, clean_symbols = decode(cfg, dec_m, stft, y)
    with torch.no_grad():  # the magnitude the detector sees for the marked audio (after the same power normalisation)
        normal = marked * torch.sqrt(torch.tensor(AVERAGE_ENERGY_VCTK) / torch.mean(marked ** 2))
        marked_carrier = stft.transform(normal.unsqueeze(0))[0][0]
    # torch.stft returns transposed views: save C-contiguous copies (safetensors writes the raw buffer in memory order).
    out = {k: np.ascontiguousarray(v.contiguous().numpy(), dtype=np.float32) for k, v in steps.items()}
    out.update(
        marked_carrier=np.ascontiguousarray(marked_carrier.contiguous().numpy(), dtype=np.float32),
        input=y.numpy().astype(np.float32),
        marked=marked.numpy().astype(np.float32),
        payload=np.array(PAYLOAD, dtype=np.int32),
        symbols_marked=symbols.astype(np.int32),
        symbols_clean=clean_symbols.astype(np.int32),
        decoded_payload=np.array(payload or [], dtype=np.int32),
        confidence=np.array([conf], dtype=np.float32),
        sample_rate=np.array([cfg.SR], dtype=np.int32),
    )
    save_file(out, str(a.out))
    sdr = 20 * np.log10(np.sqrt(np.mean(y.numpy() ** 2)) / np.sqrt(np.mean((y.numpy() - marked.numpy()) ** 2)))
    print(f"payload={payload} confidence={conf:.6f} sdr={sdr:.2f} dB frames={steps['carrier'].shape[1]}")


if __name__ == "__main__":
    main()
