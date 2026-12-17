using System.Text.Json;
using HartsyInference.ModelAssets.Json;
using Xunit;

namespace HartsyInference.ModelAssets.Tests.Json;

/// <summary><see cref="PythonJson.FloatRepr"/> against CPython 3.12's <c>repr(float)</c>, written out as literals: the printer Clef, Nemotron
/// Decision and Fibo 2.0 prompts are tokenized from, so one differing digit is a different prompt.</summary>
public sealed class PythonJsonFloatReprTests
{
    /// <summary>Zeros, the switch to scientific form at 1e-4 and 1e16, the subnormal and largest doubles, and a few short and long values.</summary>
    private static readonly (ulong Bits, string Repr)[] Edges =
    [
        (0x0000000000000000UL, "0.0"),
        (0x8000000000000000UL, "-0.0"),
        (0x4341C37937E08000UL, "1e+16"),
        (0xC341C37937E08000UL, "-1e+16"),
        (0x3F1A36E2EB1C432DUL, "0.0001"),
        (0x3EE4F8B588E368F1UL, "1e-05"),
        (0x437B69B4BA630F35UL, "1.2345678901234568e+17"),
        (0x3FB999999999999AUL, "0.1"),
        (0x0000000000000001UL, "5e-324"),
        (0x7FEFFFFFFFFFFFFFUL, "1.7976931348623157e+308"),
        (0x4341C37937E07FFFUL, "9999999999999998.0"),
        (0x430C6BF526340000UL, "1000000000000000.0"),
        (0x3F1A36E2EB1C432CUL, "9.999999999999999e-05"),
        (0x3FF8000000000000UL, "1.5"),
        (0xC004000000000000UL, "-2.5"),
        (0x4059000000000000UL, "100.0"),
        (0x4480F0CF064DD592UL, "1e+22"),
        (0x0000000000000003UL, "1.5e-323"),
        (0x3FD5555555555555UL, "0.3333333333333333"),
    ];

    /// <summary>100 values from <c>random.Random(20261216)</c>: sign, a mantissa in [1, 10) and a decimal exponent in -300..300.</summary>
    private static readonly (ulong Bits, string Repr)[] Random =
    [
        (0x11FCA7AB3D63FC01UL, "4.954535729016903e-222"),
        (0x71EFF1335C179CF0UL, "6.655968235004847e+240"),
        (0xEB50DB4F3C83CAC9UL, "-8.659025008149507e+208"),
        (0x36D637D88D7A347EUL, "1.556712839312528e-44"),
        (0x0C628565BFA67B40UL, "5.173685100147005e-249"),
        (0x7BDEDE1373340946UL, "4.700208235719458e+288"),
        (0x08ABFC90913F54C8UL, "6.780843160440929e-267"),
        (0xFC49495C0671792EUL, "-4.928509435635781e+290"),
        (0xCB0242B861AADCE8UL, "-2.186275611277765e+53"),
        (0x2AB5350BE459F72AUL, "5.917865412328386e-103"),
        (0xF9D5FB87FE12994AUL, "-7.793525306513e+278"),
        (0x17CE5C8A3BCF9B87UL, "5.1989519601622954e-194"),
        (0xF013921E052E4807UL, "-7.595993848506812e+231"),
        (0xCEDE699DC9C0BC82UL, "-8.395992073195163e+71"),
        (0x0CA197F33FA85D37UL, "7.863342470979652e-248"),
        (0x4020C5AB4BAD5A3AUL, "8.386072506819904"),
        (0x9F515FC15300414EUL, "-7.90902938062863e-158"),
        (0xA168ABC36CCF1090UL, "-9.647127604946105e-148"),
        (0x60503A8C8A76EB4AUL, "8.703655447495863e+155"),
        (0xE074EBCEEEF067E0UL, "-4.488103090256002e+156"),
        (0xF32C14D9E704B4AEUL, "-6.135726519399109e+246"),
        (0x23E094EE5EDD5D8FUL, "7.129230362555602e-136"),
        (0xBFDFFE610105B4E3UL, "-0.4999010572417559"),
        (0xEDFBC3254AAAC999UL, "-6.272087056340915e+221"),
        (0x3AC0D3392BB2875CUL, "1.0872960286674816e-25"),
        (0x19325BDD8F690E4DUL, "2.6371095232442245e-187"),
        (0x834A52E5374F808EUL, "-8.243335505634107e-293"),
        (0x7E36C18882924502UL, "9.524702469847798e+299"),
        (0x0FE0581F191DB491UL, "3.289861926679813e-232"),
        (0x65411A00B161B75AUL, "5.544003415455423e+179"),
        (0xE478F09E6AC50605UL, "-9.869439594881276e+175"),
        (0x7E6A6563952F8CACUL, "8.838623621096534e+300"),
        (0x280360A5D0EEDDC3UL, "6.147380560076015e-116"),
        (0x1E076E22761F2BCFUL, "5.085909345950045e-164"),
        (0x58FC3AEB118B3E98UL, "4.556081234134417e+120"),
        (0xD9FD853961FBB9F2UL, "-3.122342582962563e+125"),
        (0x7B145ED75CE2D171UL, "7.572809697510354e+284"),
        (0x66A47516D69ED7B7UL, "2.781617052449189e+186"),
        (0x2BC367CF9945DAF6UL, "7.097681572664217e-98"),
        (0x2566430F6846F2DAUL, "1.6058136239193864e-128"),
        (0x383674BBA24449BAUL, "6.599221778254565e-38"),
        (0x26600A4CDF5D645FUL, "7.582676542740002e-124"),
        (0xE0F048A8236D3253UL, "-8.942807931802095e+158"),
        (0xE39C75D529DC3817UL, "-6.874114682516501e+171"),
        (0x6582697C78D652BDUL, "9.550138890985533e+180"),
        (0x03E91D3C339B924DUL, "8.053293557300985e-290"),
        (0x69042BEFB0DF5110UL, "7.53924886022599e+197"),
        (0x43A06E1F5158ED4AUL, "5.919590931448886e+17"),
        (0x44622AF55802D68BUL, "2.681094963318973e+21"),
        (0xF04D5DDFC8F47286UL, "-9.118465350907115e+232"),
        (0xD57BB6FDDD8CAB89UL, "-6.207410261864188e+103"),
        (0xC304149E60ABFBFEUL, "-706521249185663.8"),
        (0x0AEB25D60958321BUL, "4.520102619629783e-256"),
        (0xC6CE08AAE46844C7UL, "-1.2183180039776311e+33"),
        (0xC4804B11B52608E0UL, "-9.617830687416441e+21"),
        (0x79611888FBE218D0UL, "4.735179889016213e+276"),
        (0xEA7C690484CEACA5UL, "-8.907416197736573e+204"),
        (0x3CCB1CB5DEF0BA28UL, "7.525133330105215e-16"),
        (0xA653203FDC07E42BUL, "-4.520696648984957e-124"),
        (0x27F8E838B2959511UL, "3.950800597007539e-116"),
        (0x83D37C8E079D84F7UL, "-3.12434490617098e-290"),
        (0x45B96B883C7CE3A3UL, "7.867123665877922e+27"),
        (0x1D15EC7654D55BBEUL, "1.452298547634096e-168"),
        (0xAF83A66B2B083409UL, "-8.28619826342676e-80"),
        (0x45796E509C2A1A43UL, "4.919054847334845e+26"),
        (0x7228EA9782A9566FUL, "8.307137194102642e+241"),
        (0xDA00FC34A5D6A27DUL, "-3.593009127614302e+125"),
        (0xE04EFBACE503582BUL, "-8.308310930969022e+155"),
        (0xE70380D6816C2280UL, "-1.697206980616927e+188"),
        (0xA4D2839F1DA5DB92UL, "-2.6083483929583023e-131"),
        (0x330E6274CFAC12BAUL, "9.232607336931697e-63"),
        (0xC85EFAF7EEE0347BUL, "-4.216826139550111e+40"),
        (0x852942D88ACA57CAUL, "-8.493890192832172e-284"),
        (0x056BEE3211E5D595UL, "1.5026299349796185e-282"),
        (0xB838B0DBB1F710F3UL, "-7.255989343722913e-38"),
        (0x36F273F3BA6A4B7DUL, "5.171614665417848e-44"),
        (0x8B8E2605A60DFBBEUL, "-5.140196313267055e-253"),
        (0x1485AF8CC276E70EUL, "8.245316082069507e-210"),
        (0x4271678AFA58DB10UL, "1196025685389.6914"),
        (0x90139F74AF4D6693UL, "-3.15984630318958e-231"),
        (0x2ED1E52F8B843E47UL, "3.684674583617619e-83"),
        (0x36F266006C3EEFD9UL, "5.156342251168229e-44"),
        (0x0FF3BD3F66130A76UL, "7.946464817265832e-232"),
        (0x9208FC8D31D36D67UL, "-8.640505334497668e-222"),
        (0x6883D4BCC49CDEBEUL, "2.8952891006291274e+195"),
        (0xD0A5C6749492487AUL, "-3.227389181011053e+80"),
        (0x4B6199E76F15BBF6UL, "1.3486870794894977e+55"),
        (0x3840A8C8F6A24E83UL, "9.791466192672703e-38"),
        (0xBD6B90B4347C826EUL, "-7.834515176472906e-13"),
        (0x390D36BEC580C585UL, "7.032978188159315e-34"),
        (0x2FE5AFE3CAB21D21UL, "5.852912135333268e-78"),
        (0x2BEB0E76CF01233CUL, "3.9584305640270676e-97"),
        (0xD8E183D4A6F1DA26UL, "-1.413375391491868e+120"),
        (0x2696B9A630625F12UL, "8.594276871328666e-123"),
        (0x6C76893597FC7B94UL, "3.03468252274629e+214"),
        (0x0D61C4CA0741280EUL, "3.25288993364511e-244"),
        (0x22D2F4411228F662UL, "6.217354287370257e-141"),
        (0x47736FC31C41273DUL, "1.6147271362272495e+36"),
        (0x03890A07AC393FE6UL, "1.254568286712731e-291"),
        (0x39E85EAD443B9E25UL, "9.612203604493589e-30"),
    ];

    /// <summary>Powers of two, where the rounding interval is twice as wide above the value as below it. The first 46 are every one whose
    /// nearest shortest decimal does not read back while its neighbour on the wide side does (a search that only tries correctly rounded
    /// n-digit forms prints 17 digits there); the last two are the ones where .NET's "R" format returns 16 digits that do not read back.</summary>
    private static readonly (ulong Bits, string Repr)[] PowersOfTwo =
    [
        (0x0060000000000000UL, "7.120236347223045e-307"),
        (0x0100000000000000UL, "7.291122019556398e-304"),
        (0x0420000000000000UL, "8.209073602596753e-289"),
        (0x0660000000000000UL, "5.641232424577593e-278"),
        (0x0D70000000000000UL, "5.858190679279809e-244"),
        (0x0E80000000000000UL, "7.678447687145631e-239"),
        (0x0EB0000000000000UL, "6.142758149716505e-238"),
        (0x0F50000000000000UL, "6.290184345309701e-235"),
        (0x13E0000000000000UL, "5.940911144672375e-213"),
        (0x1480000000000000UL, "6.083493012144512e-210"),
        (0x1690000000000000UL, "5.225680706521042e-200"),
        (0x1730000000000000UL, "5.351097043477547e-197"),
        (0x1DA0000000000000UL, "5.426657103235053e-166"),
        (0x2020000000000000UL, "5.966672584960166e-154"),
        (0x20F0000000000000UL, "4.887898181599368e-150"),
        (0x2160000000000000UL, "6.256509672447191e-148"),
        (0x2800000000000000UL, "5.075883674631299e-116"),
        (0x2910000000000000UL, "6.653062250012736e-111"),
        (0x2D70000000000000UL, "7.854549544476363e-90"),
        (0x3730000000000000UL, "7.174648137343064e-43"),
        (0x39E0000000000000UL, "6.310887241768095e-30"),
        (0x3B20000000000000UL, "6.617444900424222e-24"),
        (0x3D30000000000000UL, "5.684341886080802e-14"),
        (0x3E70000000000000UL, "5.960464477539063e-08"),
        (0x4580000000000000UL, "6.189700196426902e+26"),
        (0x4790000000000000UL, "5.316911983139664e+36"),
        (0x4830000000000000UL, "5.444517870735016e+39"),
        (0x4AB0000000000000UL, "5.986310706507379e+51"),
        (0x4B50000000000000UL, "6.129982163463556e+54"),
        (0x5120000000000000UL, "6.070840288205404e+82"),
        (0x5300000000000000UL, "6.518515124270356e+91"),
        (0x5580000000000000UL, "7.167183174968974e+103"),
        (0x5790000000000000UL, "6.156563468186638e+113"),
        (0x58D0000000000000UL, "6.455624695217272e+119"),
        (0x5940000000000000UL, "8.263199609878108e+121"),
        (0x5E00000000000000UL, "6.243497100631985e+144"),
        (0x6150000000000000UL, "5.623642243178996e+160"),
        (0x61F0000000000000UL, "5.758609657015292e+163"),
        (0x6290000000000000UL, "5.896816288783659e+166"),
        (0x63D0000000000000UL, "6.183260036827614e+172"),
        (0x6510000000000000UL, "6.483618076376552e+178"),
        (0x6C50000000000000UL, "5.386379163185535e+213"),
        (0x7220000000000000UL, "5.334411546303884e+241"),
        (0x75E0000000000000UL, "6.150157786156811e+259"),
        (0x77F0000000000000UL, "5.282945311356653e+269"),
        (0x7CF0000000000000UL, "6.386688990511104e+293"),
        (0x3E60000000000000UL, "2.9802322387695312e-08"),
        (0x0410000000000000UL, "4.1045368012983762e-289"),
    ];

    [Fact]
    public void FloatRepr_MatchesPythonRepr()
    {
        List<string> wrong = [];
        foreach ((ulong bits, string repr) in Edges.Concat(Random).Concat(PowersOfTwo))
        {
            string got = PythonJson.FloatRepr(BitConverter.UInt64BitsToDouble(bits));
            if (got != repr)
            {
                wrong.Add($"0x{bits:X16}: {got} != {repr}");
            }
        }

        Assert.True(wrong.Count == 0, string.Join("\n", wrong));
        Assert.Equal(167, Edges.Length + Random.Length + PowersOfTwo.Length);
    }

    /// <summary>Named cases from <see cref="PowersOfTwo"/>, expected strings from CPython 3.12 <c>repr(2.0 ** k)</c>.</summary>
    [Theory]
    [InlineData(0x3E70000000000000UL, "5.960464477539063e-08")] // 2^-24: the nearest 16 digits miss, the wide-side neighbour reads back
    [InlineData(0x3D30000000000000UL, "5.684341886080802e-14")] // 2^-44
    [InlineData(0x0060000000000000UL, "7.120236347223045e-307")] // 2^-1017
    [InlineData(0x77F0000000000000UL, "5.282945311356653e+269")] // 2^896
    [InlineData(0x3E60000000000000UL, "2.9802322387695312e-08")] // 2^-25: 16 digits cannot read back, 17 are needed
    [InlineData(0xBE60000000000000UL, "-2.9802322387695312e-08")] // -2^-25
    [InlineData(0x0410000000000000UL, "4.1045368012983762e-289")] // 2^-958
    public void FloatRepr_PowersOfTwo_MatchCPython(ulong bits, string repr) => Assert.Equal(repr, PythonJson.FloatRepr(BitConverter.UInt64BitsToDouble(bits)));

    [Fact]
    public void NonFiniteValues_UseJsonDumpsSpellings()
    {
        Assert.Equal("NaN", PythonJson.FloatRepr(double.NaN));
        Assert.Equal("Infinity", PythonJson.FloatRepr(double.PositiveInfinity));
        Assert.Equal("-Infinity", PythonJson.FloatRepr(double.NegativeInfinity));
    }

    [Fact]
    public void JsonElementForms_PrintFloatsAsRepr_AndKeepIntegerDigits()
    {
        using JsonDocument doc = JsonDocument.Parse("""{"b":1e16,"a":1e-05,"c":[0.1,1E2],"d":12345678901234567890,"e":"caf\u00e9"}""");

        Assert.Equal("""{"a":1e-05,"b":1e+16,"c":[0.1,100.0],"d":12345678901234567890,"e":"café"}""", PythonJson.Render(doc.RootElement));
        Assert.Equal("""{"b": 1e+16, "a": 1e-05, "c": [0.1, 100.0], "d": 12345678901234567890, "e": "café"}""", PythonJson.Dumps(doc.RootElement));
    }

    [Fact]
    public void RejectDuplicateKeys_NamesThePath()
    {
        using JsonDocument doc = JsonDocument.Parse("""{"state":{"x":[{"k":1,"k":2}]}}""");

        ArgumentException ex = Assert.Throws<ArgumentException>(() => PythonJson.RejectDuplicateKeys(doc.RootElement));

        Assert.Equal("request.state.x[0] names the key 'k' twice; a JSON object must not repeat a key", ex.Message);
    }
}
