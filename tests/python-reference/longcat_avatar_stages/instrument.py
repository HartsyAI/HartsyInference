"""Copies the pinned reference into a scratch folder and adds a stage call after each inline expression of the avatar block.

  python instrument.py <pristine reference root> <new scratch root>
"""
import os
import shutil
import sys

source, target = sys.argv[1], sys.argv[2]
shutil.copytree(os.path.join(source, "longcat_video"), os.path.join(target, "longcat_video"))
path = os.path.join(target, "longcat_video", "modules", "avatar", "longcat_video_dit_avatar.py")
lines = open(path, encoding="utf-8").read().split("\n")
# line number at 58eb336: (text that must be on it, stage calls to add after it)
points = {
    136: ("x_m = modulate_fp32(self.mod_norm_attn", [("attn_in", "x_m")]),
    152: ("x = x + (gate_msa * x_s", [("after_self_f32", "x")]),
    153: ("x = x.to(x_dtype)", [("after_self", "x")]),
    159: ("x = x + self.cross_attn(self.pre_crs_attn_norm(x)", [("after_cross", "x")]),
    174: ("audio_output_noise = modulate_fp32(", [("audio_cross_attn_modulated", "audio_output_noise")]),
    178: ("x = x + audio_add_x", [("after_audio_f32", "x")]),
    179: ("x = x.to(x_dtype)", [("after_audio", "x")]),
    182: ("x_m = modulate_fp32(self.mod_norm_ffn", [("ffn_in", "x_m")]),
    185: ("x = x + (gate_mlp * x_s", [("out_f32", "x")]),
    186: ("x = x.to(x_dtype)", [("out", "x")]),
}
for number in sorted(points, reverse=True):
    text, calls = points[number]
    line = lines[number - 1]
    assert text in line, (number, line)
    indent = line[: len(line) - len(line.lstrip())]
    lines[number:number] = [f'{indent}__import__("builtins").lc_stage("{name}", {value}[0])' for name, value in calls]
open(path, "w", encoding="utf-8", newline="\n").write("\n".join(lines))
print("instrumented", path)
