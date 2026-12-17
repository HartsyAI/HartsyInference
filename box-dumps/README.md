Reference dumps for the Irodori-TTS parts 1 and 2 CUDA checks. The input of all three is a synthetic speech-like signal (a pitch-gliding harmonic source through moving formant resonators, seeded: no recording of any person); the outputs are the upstream torch 2.6 CPU float32 results for it.
- sc_dump.safetensors: sony/silentcipher 44_1_khz/73999_iteration through SesameAILabs/silentcipher @ d46d7d08 (tests/python-reference/silentcipher/silentcipher_ref.py), 5.0 s at 44.1 kHz.
- ja1.safetensors, ja1_pad.safetensors: Aratako/Semantic-DACVAE-Japanese-32dim @ 2ad9673b through facebookresearch/dacvae @ 414c2078 (tests/python-reference/irodori/dump_dacvae.py), 4.0 s and 3.9 s at 48 kHz.
Files only; this branch has no pull request and is deleted when the checks are done.
