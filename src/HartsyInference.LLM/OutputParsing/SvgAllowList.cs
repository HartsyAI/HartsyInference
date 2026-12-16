namespace HartsyInference.LLM.OutputParsing;

/// <summary>The SVG elements and attributes that survive <see cref="SvgOutput"/>: static drawing only. No script, animation, link, foreign
/// content or stylesheet import is on it, and a name that is not on it is removed.</summary>
internal static class SvgAllowList
{
    public static readonly HashSet<string> Elements = new(StringComparer.Ordinal)
    {
        "svg", "g", "defs", "symbol", "use", "title", "desc", "path", "rect", "circle", "ellipse", "line", "polyline", "polygon",
        "text", "tspan", "textPath", "image", "linearGradient", "radialGradient", "stop", "pattern", "clipPath", "mask", "marker", "style",
        "filter", "feBlend", "feColorMatrix", "feComponentTransfer", "feComposite", "feConvolveMatrix", "feDiffuseLighting",
        "feDisplacementMap", "feDistantLight", "feDropShadow", "feFlood", "feFuncA", "feFuncB", "feFuncG", "feFuncR", "feGaussianBlur",
        "feImage", "feMerge", "feMergeNode", "feMorphology", "feOffset", "fePointLight", "feSpecularLighting", "feSpotLight", "feTile",
        "feTurbulence",
    };

    /// <summary>Elements whose character data is kept.</summary>
    public static readonly HashSet<string> TextElements = new(StringComparer.Ordinal) { "text", "tspan", "textPath", "title", "desc", "style" };

    /// <summary>Elements that may carry a <c>data:image</c> reference besides a fragment one.</summary>
    public static readonly HashSet<string> ImageElements = new(StringComparer.Ordinal) { "image", "feImage" };

    /// <summary>Attributes without a namespace.</summary>
    public static readonly HashSet<string> Attributes = new(StringComparer.Ordinal)
    {
        "id", "class", "style", "version", "baseProfile", "viewBox", "preserveAspectRatio", "x", "y", "width", "height", "cx", "cy", "r", "rx", "ry",
        "x1", "y1", "x2", "y2", "d", "points", "pathLength", "transform", "transform-origin", "mask-type", "dx", "dy", "rotate", "textLength", "lengthAdjust", "startOffset",
        "method", "spacing", "fill", "fill-opacity", "fill-rule", "stroke", "stroke-width", "stroke-linecap", "stroke-linejoin",
        "stroke-miterlimit", "stroke-dasharray", "stroke-dashoffset", "stroke-opacity", "opacity", "color", "display", "visibility", "overflow",
        "clip-path", "clip-rule", "mask", "filter", "marker-start", "marker-mid", "marker-end", "font-family", "font-size", "font-style",
        "font-weight", "font-variant", "font-stretch", "letter-spacing", "word-spacing", "text-anchor", "text-decoration", "dominant-baseline",
        "alignment-baseline", "baseline-shift", "direction", "writing-mode", "unicode-bidi", "stop-color", "stop-opacity", "flood-color",
        "flood-opacity", "lighting-color", "color-interpolation", "color-interpolation-filters", "shape-rendering", "image-rendering",
        "text-rendering", "paint-order", "vector-effect", "mix-blend-mode", "isolation", "gradientUnits", "gradientTransform", "spreadMethod",
        "fx", "fy", "fr", "offset", "patternUnits", "patternContentUnits", "patternTransform", "clipPathUnits", "maskUnits", "maskContentUnits",
        "markerUnits", "markerWidth", "markerHeight", "refX", "refY", "orient", "filterUnits", "primitiveUnits", "in", "in2", "result", "mode",
        "type", "values", "stdDeviation", "k1", "k2", "k3", "k4", "operator", "scale", "xChannelSelector", "yChannelSelector", "radius",
        "baseFrequency", "numOctaves", "seed", "stitchTiles", "surfaceScale", "diffuseConstant", "specularConstant", "specularExponent",
        "kernelMatrix", "order", "divisor", "bias", "targetX", "targetY", "edgeMode", "kernelUnitLength", "preserveAlpha", "azimuth", "elevation",
        "z", "pointsAtX", "pointsAtY", "pointsAtZ", "limitingConeAngle", "tableValues", "slope", "intercept", "amplitude", "exponent", "media",
    };
}
