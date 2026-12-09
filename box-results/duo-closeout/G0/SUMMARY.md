# G0 (no GPU) at PIN adfb3a57d

- Build (Release net10.0): CLI exit 0, API exit 0, DuoLiveClient exit 0. Worktree HEAD adfb3a57d. PIN contains e5be475: yes.
- Stand-in portrait: PNG 768x1024 RGB, sha256 35b82b9f... OK (1,351,885 bytes).
- Input checks: no MISSING lines; R12 has no merged/; RI8 manifest Q7 (mlp.fc2, lora 05332963); ffmpeg present.
- Settings: vram.dropResidentFilePages value from default (unset, so default applies); diagnostics.logLevel Info from settings file.
- RD, J2OUT, M1, RI8 filled (see g0-fill.log, g0-items.log).
- Run folders: run-g2-dry (2 blocks), run-g2 (20 blocks, 28 MB), run-g3c (20 blocks causal, 14 MB). G2 and G3c share body19 and video19 rows (cmp OK).
- Option checks: 5 of 5 exit 1 with the ffmpeg refusal message (g0-options.log).
- Not settled or not checked: fincore absent; J6's literal command line not found; items 9-11, 13-15, 17-19 (see g0-items.log).
- No GPU was used. No frames or videos produced.
