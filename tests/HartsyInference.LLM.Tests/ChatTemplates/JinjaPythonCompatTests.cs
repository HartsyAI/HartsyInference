using HartsyInference.LLM.ChatTemplates;

namespace HartsyInference.LLM.Tests.ChatTemplates;

/// <summary>The Jinja constructs Ergo's template needs, each against what Jinja 3.1.6 with transformers' environment renders for the same one-line template.</summary>
public sealed class JinjaPythonCompatTests
{
    private static Dictionary<string, object?> Context() => new()
    {
        ["items"] = Values.ParseJson("""[{"id":"a","role":"user","n":1},{"id":"B","role":"system","n":2},{"role":"tool","n":3},{"id":"b","role":"user","n":4}]"""),
        ["d"] = Values.ParseJson("""{"x":1,"y":[1,2],"z":"café"}"""),
        ["fl"] = Values.ParseJson("[1.0,0.1,0.00001,1e16,123456789.125,1.5e-7,100.0,2.5,-3.0e20,1e15,0.0001]"),
        ["one"] = Values.ParseJson("1.0"),
        ["nested"] = Values.ParseJson("""{"a":[1,2,{"b":null}],"c":{},"d":[],"e":"x"}"""),
    };

    private static string Render(string template) => new JinjaEngine(template, hfWhitespace: true).Render(Context());

    [Theory]
    [InlineData("{{ dict(d, w=2, **{'x': 9}) | tojson }}", "{\"x\": 9, \"y\": [1, 2], \"z\": \"café\", \"w\": 2}")]
    [InlineData("{{ dict([['a',1],['b',2]]) | tojson }}", "{\"a\": 1, \"b\": 2}")]
    [InlineData("{{ dict() | tojson }}", "{}")]
    [InlineData("{% macro m(a, b=1, c=2) %}{{ a }}{{ b }}{{ c }}{% endmacro %}{{ m(1, **{'c': 5}) }}", "115")]
    [InlineData("{% set ns = namespace(**{'k': 3}) %}{{ ns.k }}", "3")]
    public void DictAndMappingSpreadArguments(string template, string expected) => Assert.Equal(expected, Render(template));

    [Theory]
    [InlineData("{{ items | selectattr('role', 'in', ['system','tool']) | map(attribute='n') | list | tojson }}", "[2, 3]")]
    [InlineData("{{ items | selectattr('id', 'defined') | map(attribute='id') | list | tojson }}", "[\"a\", \"B\", \"b\"]")]
    [InlineData("{{ items | selectattr('id', 'undefined') | map(attribute='n') | list | tojson }}", "[3]")]
    [InlineData("{{ items | rejectattr('role', 'eq', 'user') | map(attribute='n') | list | tojson }}", "[2, 3]")]
    [InlineData("{{ items | selectattr('n') | list | length }}", "4")]
    [InlineData("{{ items | selectattr('n', 'gt', 2) | map(attribute='n') | list | tojson }}", "[3, 4]")]
    public void SelectAndRejectByAttribute(string template, string expected) => Assert.Equal(expected, Render(template));

    [Theory]
    [InlineData("{{ items | map(attribute='id', default='-') | list | tojson }}", "[\"a\", \"B\", \"-\", \"b\"]")]
    [InlineData("{{ items | map(attribute='role') | unique | list | tojson }}", "[\"user\", \"system\", \"tool\"]")]
    [InlineData("{{ items | selectattr('id', 'defined') | map(attribute='id') | unique | list | tojson }}", "[\"a\", \"B\"]")]
    [InlineData("{{ items | selectattr('id', 'defined') | map(attribute='id') | unique(case_sensitive=true) | list | tojson }}", "[\"a\", \"B\", \"b\"]")]
    [InlineData("{{ items | unique(attribute='role') | map(attribute='n') | list | tojson }}", "[1, 2, 3]")]
    [InlineData("{{ ['Ab', 'ab', 'c'] | map('upper') | list | tojson }}", "[\"AB\", \"AB\", \"C\"]")]
    public void MapAndUnique(string template, string expected) => Assert.Equal(expected, Render(template));

    [Theory]
    [InlineData("{{ d | tojson(ensure_ascii=true) }}", "{\"x\": 1, \"y\": [1, 2], \"z\": \"caf\\u00e9\"}")]
    [InlineData("{{ d | tojson(separators=(',', ':')) }}", "{\"x\":1,\"y\":[1,2],\"z\":\"café\"}")]
    [InlineData("{{ {'b': 1, 'a': 2} | tojson(sort_keys=true) }}", "{\"a\": 2, \"b\": 1}")]
    [InlineData("{{ {'b': 1, 'a': 2} | tojson(separators=(',', ':'), sort_keys=false) }}", "{\"b\":1,\"a\":2}")]
    [InlineData("{{ 'tab\\tq\"\\\\ \u0008\u000c\u001f\u007f' | tojson }}", "\"tab\\tq\\\"\\\\ \\b\\f\\u001f\u007f\"")]
    public void ToJsonOptions(string template, string expected) => Assert.Equal(expected, Render(template));

    [Theory]
    [InlineData("{{ fl | tojson }}", "[1.0, 0.1, 1e-05, 1e+16, 123456789.125, 1.5e-07, 100.0, 2.5, -3e+20, 1000000000000000.0, 0.0001]")]
    [InlineData("{{ one }}", "1.0")]
    [InlineData("{{ fl | map('string') | join(' ') }}", "1.0 0.1 1e-05 1e+16 123456789.125 1.5e-07 100.0 2.5 -3e+20 1000000000000000.0 0.0001")]
    [InlineData("{{ nested | tojson(indent=2) }}", "{\n  \"a\": [\n    1,\n    2,\n    {\n      \"b\": null\n    }\n  ],\n  \"c\": {},\n  \"d\": [],\n  \"e\": \"x\"\n}")]
    [InlineData("{{ nested | tojson(indent=2, separators=(',',':')) }}", "{\n  \"a\":[\n    1,\n    2,\n    {\n      \"b\":null\n    }\n  ],\n  \"c\":{},\n  \"d\":[],\n  \"e\":\"x\"\n}")]
    [InlineData("{{ nested | tojson(indent=0) }}", "{\n\"a\": [\n1,\n2,\n{\n\"b\": null\n}\n],\n\"c\": {},\n\"d\": [],\n\"e\": \"x\"\n}")]
    [InlineData("{{ 'a\u007fb' | tojson(ensure_ascii=true) }}", "\"a\\u007fb\"")]
    [InlineData("{{ 'a\u007fb' | tojson }}", "\"a\u007fb\"")]
    public void IndentFloatsAndDelMatchPython(string template, string expected) => Assert.Equal(expected, Render(template));

    [Fact]
    public void UnknownToJsonArgumentsAndSelectTests_AreRefusedByName()
    {
        Assert.Throws<NotSupportedException>(() => Render("{{ d | tojson(bogus=1) }}"));
        Assert.Throws<NotSupportedException>(() => Render("{{ items | selectattr('n', 'bogus') | list }}"));
    }
}
