#!/usr/bin/env python3
"""Renders Ergo's chat_template.jinja with the Jinja environment transformers uses for chat templates (jinja2 >= 3.1.6, ImmutableSandboxedEnvironment with
trim_blocks, lstrip_blocks and loopcontrols, the `tojson` override, `raise_exception`, `dict` as TemplateDict, TemplateNamespace) and writes the cases with their
rendered text as fixtures for the C# template engine.

  py -3.12 -I tools/ergo-reference/make_template_fixtures.py --template <chat_template.jinja> --out tests/HartsyInference.LLM.Tests/Fixtures/Ergo/template.cases.json
"""
import argparse
import json

import jinja2
import jinja2.ext
import jinja2.utils
from jinja2.sandbox import ImmutableSandboxedEnvironment


def environment():
    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    class TemplateDict:
        def __call__(self, *args, **kwargs):
            return dict(*args, **kwargs)

        def fromkeys(self, *args, **kwargs):
            return dict.fromkeys(*args, **kwargs)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["dict"] = TemplateDict()
    return env


def tool(name, description=None, parameters="absent"):
    function = {"name": name}
    if description is not None:
        function["description"] = description
    if parameters != "absent":
        function["parameters"] = parameters
    return {"type": "function", "function": function}


WEATHER = tool("get_weather", "Gets the weather for a city", {
    "type": "object", "properties": {"city": {"type": "string", "description": "café 日本"}, "unit": {"enum": ["c", "f"]}}, "required": ["city"]})
CLOCK = tool("clock")
NO_TYPE = tool("search", "Search", {"properties": {"q": {"type": "string"}}})
KEYS_FIRST = tool("zeta", "Key order", {"required": ["b"], "properties": {"b": {"type": "string"}, "a": {"type": "string"}}, "type": "object"})


def call(name, arguments, id=None):
    c = {"type": "function", "function": {"name": name, "arguments": arguments}}
    if id is not None:
        c["id"] = id
    return c


CASES = [
    ("user only", [{"role": "user", "content": "hello"}], None, True, None),
    ("user only no generation prompt", [{"role": "user", "content": "hello"}], None, False, None),
    ("explicit system", [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}], None, True, None),
    ("developer role", [{"role": "developer", "content": "Rules."}, {"role": "user", "content": "hi"}], None, True, None),
    ("thinking off", [{"role": "user", "content": "hello"}], None, True, False),
    ("thinking on", [{"role": "user", "content": "hello"}], None, True, True),
    ("history with reasoning", [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "reasoning_content": "Add them.", "content": "4"},
        {"role": "user", "content": "and 3+3?"}], None, True, None),
    ("assistant without reasoning field", [
        {"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "q2"}], None, True, None),
    ("assistant with null content", [
        {"role": "user", "content": "q"}, {"role": "assistant", "content": None}, {"role": "user", "content": "q2"}], None, True, None),
    ("tools with default system", [{"role": "user", "content": "weather?"}], [WEATHER], True, None),
    ("tools with explicit system", [{"role": "system", "content": "Use tools."}, {"role": "user", "content": "weather?"}], [WEATHER, CLOCK], True, None),
    ("tool schema defaults and key order", [{"role": "user", "content": "x"}], [NO_TYPE, KEYS_FIRST, CLOCK], True, None),
    ("tool call with ids and result", [
        {"role": "user", "content": "weather in Paris?"},
        {"role": "assistant", "content": "", "tool_calls": [call("get_weather", {"city": "Paris"}, "c1")]},
        {"role": "tool", "tool_call_id": "c1", "content": "sunny"}], [WEATHER], True, None),
    ("tool call arguments as string", [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "", "tool_calls": [call("get_weather", "{\"city\": \"Rome\"}", "c1")]},
        {"role": "tool", "tool_call_id": "c1", "content": "rain"}], [WEATHER], True, None),
    ("two calls results reversed", [
        {"role": "user", "content": "both"},
        {"role": "assistant", "content": "", "tool_calls": [call("get_weather", {"city": "A"}, "a"), call("clock", {}, "b")]},
        {"role": "tool", "tool_call_id": "b", "content": "12:00"},
        {"role": "tool", "tool_call_id": "a", "content": "cold"}], [WEATHER, CLOCK], True, None),
    ("calls without ids", [
        {"role": "user", "content": "both"},
        {"role": "assistant", "content": "ok", "tool_calls": [call("get_weather", {"city": "A"}), call("clock", {})]},
        {"role": "tool", "content": "first"},
        {"role": "tool", "content": "second"},
        {"role": "user", "content": "thanks"}], [WEATHER, CLOCK], True, None),
    ("results that match no call", [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "", "tool_calls": [call("clock", {}, "k")]},
        {"role": "tool", "tool_call_id": "zzz", "content": "orphan"},
        {"role": "tool", "tool_call_id": "k", "content": "12:00"}], [CLOCK], True, None),
    ("function role and unicode", [
        {"role": "user", "content": "café 日本 \U0001F600"},
        {"role": "assistant", "content": "", "tool_calls": [call("clock", {"zone": "日本"}, "c")]},
        {"role": "function", "tool_call_id": "c", "content": "ü"}], [CLOCK], True, None),
    ("content as text parts", [{"role": "user", "content": [{"type": "text", "text": "part one "}, "part two"]}], None, True, None),
    ("non text part", [{"role": "user", "content": [{"type": "image_url", "image_url": "x"}]}], None, True, None),
    ("unsupported role", [{"role": "narrator", "content": "x"}], None, True, None),
    ("tool parameters not an object", [{"role": "user", "content": "x"}], [tool("bad", "d", [1, 2])], True, None),
    ("tool with null parameters", [{"role": "user", "content": "x"}], [tool("nullp", "d", None)], True, None),
    ("control literal in user text", [{"role": "user", "content": "before <ctrl0> after <ctrl100>"}], None, True, None),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(args.template, encoding="utf-8") as f:
        source = f.read()
    template = environment().from_string(source)
    rows = []
    for name, messages, tools, add_generation_prompt, enable_thinking in CASES:
        context = {"messages": messages, "tools": tools, "documents": None, "add_generation_prompt": add_generation_prompt,
                   "bos_token": "<bos>", "eos_token": "<ctrl100>"}
        if enable_thinking is not None:
            context["enable_thinking"] = enable_thinking
        row = {"name": name, "messages": messages, "tools": tools, "add_generation_prompt": add_generation_prompt}
        if enable_thinking is not None:
            row["enable_thinking"] = enable_thinking
        try:
            row["rendered"] = template.render(**context)
        except jinja2.exceptions.TemplateError as error:
            row["error"] = str(error)
        rows.append(row)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"jinja2_version": jinja2.__version__, "cases": rows}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
