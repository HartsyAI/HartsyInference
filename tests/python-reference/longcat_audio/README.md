# LongCat audio reference

Pin `meituan-longcat/LongCat-Video` at `58eb336edc5c8c63389838727e40b8c18434e54e`.
Use Transformers 4.41.0 for `_autoset_attn_implementation` and Torch ≥2.6 in an isolated environment.
Store little-endian F32 plus `meta.json` under `tests/python-reference/longcat_audio_reference_tensors/`.

| Script | Needs | Writes | C# test |
|---|---|---|---|
| `dump_host_math.py` | torch, numpy (no weights) | pooled/resampled features, windows, first/later groups for both layouts | `HostMath_*` |
| `dump_mel_128.py --wav clip.wav --whisper-dir D` | transformers, soundfile, `D/preprocessor_config.json` (no weights) | `speech16k`, `mel128_chunks` | `Mel128_MatchesHfWhisperFeatureExtractor` |
| `dump_whisper_features.py --whisper-dir D` | `D/model.safetensors` (3.09 GB), the files above | `ws_*` | `WhisperLargeV3Features_MatchTheReference` (also set `HARTSY_LONGCAT_WHISPER_SAFETENSORS`) |
| `dump_wav2vec2_v10.py --longcat-repo R --w2v-dir D` | `D/pytorch_model.bin` (380 MB) and `config.json`, a checkout of the pinned repo | `w2v_*`, `w2vr_*` | `Wav2Vec2V10Features_MatchTheReference` (also set `HARTSY_LONGCAT_W2V_CHECKPOINT` to the `.bin`; the engine reads the pickle itself) |
| `dump_driving_audio.py` | numpy, `pyloudnorm==0.1.1` (no weights), `speech16k.f32` | `prep_cut`, `prep_pad` and their loudness | `DrivingAudioPreparation_MatchesTheReference` |

Run host math then mel before the dependent scripts. Use pre-separated 16 kHz mono vocals. The reference seeds
Avatar 1.0 noise and saves the processed waveform and extractor inputs. Check `meta.json` for Torch vs NumPy STFT.
The 2026-11-24 CPU run used Python 3.11, Torch 2.6.0, NumPy 1.26.4 and Whisper's `tests/jfk.flac`.

For `LongCatAudioReferenceTests` set `HARTSY_LONGCAT_AUDIO_DIR`, `HARTSY_LONGCAT_WHISPER_SAFETENSORS` and
`HARTSY_LONGCAT_W2V_CHECKPOINT` as required.
