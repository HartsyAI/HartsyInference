# Haru-122B real-run inputs

[Haru122bRealRunTests](../../Audio/Haru122bRealRunTests.cs) needs `HARU122B_DIR` (release) and `HARU122B_INPUT`
(WAV). Use absolute paths. Set `HARU122B_OUT` for `reply.wav`, `text.txt` and `run.json`.
The synthetic mono PCM16 24 kHz inputs came from this engine's Kokoro-82M (Apache-2.0, CPU, seed 0).
Use them for execution, timing and memory checks. They lack telephone noise.

## Short probes

| file | language | text | length |
|---|---|---|---|
| `ja_breakfast_24k.wav` | Japanese (voice `jf_alpha`) | こんにちは。今日はいい天気ですね。おすすめの朝ごはんを教えてください。 | 5.5 s |
| `en_breakfast_24k.wav` | English (voice `af_heart`) | Hello. It is a nice day today. Can you suggest a good breakfast? | 4.3 s |

These ran with a one-line card and no voice reference. Japanese pruning can affect English replies.

## Persona and reference

| file | what | text | length |
|---|---|---|---|
| `ja_ask_24k.wav` | the user's question (voice `jf_alpha`) | こんにちは、ハルさん。久しぶりですね。最近はずっと忙しくて、朝ごはんをちゃんと食べていないんです。何か、おすすめの簡単な朝ごはんはありますか。できれば、五分くらいで作れるものがいいです。 | 13.8 s |
| `ja_reference_24k.wav` | the model's voice reference (voice `jf_gongitsune`, a different voice from the user's) | 子どものころ、私は海の近くの小さな町で育ちました。毎朝、祖母が焼きたてのパンを用意してくれて、縁側で温かいお茶を飲みながら、船が戻ってくるのを眺めていました。静かで幸せな時間でした。 | 20.0 s |
| `card_ja.txt` | the character card in upstream's Japanese template (`render_card`: lead line, persona, name, gender, backchannel, other name, relationship, situation) | Haru, a 29-year-old nurse; the user is an old friend, "Sam"; a phone call | |
| `card_none.txt` | an empty card, for the "reference only" run | | |

Set `HARU122B_INPUT` to `ja_ask_24k.wav`, `HARU_REFERENCE` to `ja_reference_24k.wav`,
`HARU122B_CARD_FILE` to `card_ja.txt` and `HARU122B_FRAMES=300`. Keep speaker and reference distinct.

For English use `en_ask_24k.wav` (af_heart, 10.1 s), `en_reference_24k.wav` (af_bella, 12.5 s)
and `card_en.txt`. Set `HARU122B_TEMPERATURE=0.7` and record `HARU122B_SEED`. Greedy runs were nearly mute.
[Original English scripts](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tests/HartsyInference.Engine.Tests/Fixtures/Haru122b/README.md#L31-L32).
