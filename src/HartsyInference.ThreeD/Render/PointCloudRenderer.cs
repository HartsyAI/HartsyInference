using System.Numerics;
using HartsyInference.ThreeD.Geometry;

namespace HartsyInference.ThreeD.Render;

/// <summary>Draws a point cloud as flat-coloured, depth-tested dots. A cloud without colours is drawn light grey.</summary>
public static class PointCloudRenderer
{
    /// <summary>Draws <paramref name="cloud"/> through the same perspective camera as <see cref="MeshRenderer"/>.</summary>
    /// <exception cref="ArgumentOutOfRangeException">An option is out of range.</exception>
    /// <exception cref="ArgumentException">The cloud has no points.</exception>
    public static MeshRender Render(PointCloud cloud, MeshRenderOptions options, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(cloud);
        ArgumentNullException.ThrowIfNull(options);
        options.Validate();
        if (cloud.Count == 0)
            throw new ArgumentException("The point cloud has no points.", nameof(cloud));

        Vector3[] points = new Vector3[cloud.Count];
        Vector3 min = new(float.PositiveInfinity), max = new(float.NegativeInfinity);
        for (int i = 0; i < points.Length; i++)
        {
            points[i] = OrbitCamera.ToYUp(Position(cloud, i), options.Up);
            min = Vector3.Min(min, points[i]);
            max = Vector3.Max(max, points[i]);
        }
        SampleBuffer buffer = new(options);
        OrbitCamera camera = new(min, max, options, buffer.Width, buffer.Height);
        float radius = options.PointSize * options.Samples * 0.5f;
        int reach = (int)MathF.Ceiling(radius);
        for (int i = 0; i < points.Length; i++)
        {
            if ((i & 0xFFFF) == 0)
                cancel.ThrowIfCancellationRequested();
            (float x, float y, float w) = camera.Project(points[i]);
            if (w > 0)
                DrawDot(buffer, x, y, w, GetColour(cloud, i), radius, reach, wrapX: false);
        }
        return new MeshRender(buffer.Resolve(options), []);
    }

    /// <summary>Renders a 2:1 panorama from a camera whose local +X is right, +Y is up and +Z is forward.</summary>
    /// <remarks>The given pose controls the axes. Only the output size, samples, background and point size are used
    /// from <paramref name="options"/>. Point size is in output pixels and stays constant over the panorama.</remarks>
    /// <param name="cloud">World-space point positions and per-point RGB colours.</param>
    /// <param name="cameraPosition">Camera origin in world space.</param>
    /// <param name="cameraToWorld">Rotation from camera axes to world axes.</param>
    /// <param name="options">Panorama output options with width equal to twice the height.</param>
    /// <param name="cancel">Cancellation checked during projection.</param>
    public static TextureImage RenderEquirectangular(
        PointCloud cloud, Vector3 cameraPosition, Quaternion cameraToWorld,
        MeshRenderOptions options, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(cloud);
        ArgumentNullException.ThrowIfNull(options);
        options.Validate();
        if (options.Width != 2 * options.Height)
            throw new ArgumentException("An equirectangular panorama must have a 2:1 aspect ratio.", nameof(options));
        if (cloud.Positions.Length == 0 || cloud.Positions.Length % 3 != 0)
            throw new ArgumentException("The point cloud must contain complete XYZ positions.", nameof(cloud));
        if (cloud.Colors is { } colors && colors.Length != cloud.Positions.Length)
            throw new ArgumentException("The point cloud must contain an RGB triple for each position.", nameof(cloud));
        if (!float.IsFinite(cameraPosition.X) || !float.IsFinite(cameraPosition.Y) || !float.IsFinite(cameraPosition.Z))
            throw new ArgumentException("The camera position must be finite.", nameof(cameraPosition));

        float rotationLength = cameraToWorld.LengthSquared();
        if (!(rotationLength > 0f) || !float.IsFinite(rotationLength))
            throw new ArgumentException("The camera rotation must be a finite nonzero quaternion.", nameof(cameraToWorld));

        cancel.ThrowIfCancellationRequested();
        Quaternion worldToCameraRotation = Quaternion.Conjugate(Quaternion.Normalize(cameraToWorld));
        Matrix4x4 worldToCamera = Matrix4x4.CreateFromQuaternion(worldToCameraRotation);
        SampleBuffer buffer = new(options);
        float radius = options.PointSize * options.Samples * 0.5f;
        int reach = (int)MathF.Ceiling(radius);
        float pixelsPerRadian = buffer.Height / MathF.PI;
        for (int i = 0; i < cloud.Count; i++)
        {
            if ((i & 0xFFFF) == 0)
                cancel.ThrowIfCancellationRequested();
            Vector3 local = Vector3.Transform(Position(cloud, i) - cameraPosition, worldToCamera);
            float depth = local.LengthSquared();
            if (!(depth > 0f) || !float.IsFinite(depth))
                continue;
            float longitude = MathF.Atan2(local.X, local.Z);
            float latitude = MathF.Atan2(local.Y, MathF.Sqrt(local.X * local.X + local.Z * local.Z));
            float x = Math.Clamp(longitude * pixelsPerRadian + buffer.Width * 0.5f, 0f, buffer.Width);
            float y = Math.Clamp(buffer.Height * 0.5f - latitude * pixelsPerRadian, 0f, buffer.Height);
            DrawDot(buffer, x, y, depth, GetColour(cloud, i), radius, reach, wrapX: true);
        }
        cancel.ThrowIfCancellationRequested();
        return buffer.Resolve(options);
    }

    private static Vector3 Position(PointCloud cloud, int i) =>
        new(cloud.Positions[i * 3], cloud.Positions[i * 3 + 1], cloud.Positions[i * 3 + 2]);

    private static (byte R, byte G, byte B) GetColour(PointCloud cloud, int i)
    {
        if (cloud.Colors is not { } colours)
            return (200, 200, 200);
        return (ColourByte(colours[i * 3]), ColourByte(colours[i * 3 + 1]), ColourByte(colours[i * 3 + 2]));
    }

    private static byte ColourByte(float value) => (byte)MathF.Round(Math.Clamp(value, 0f, 1f) * 255f);

    private static void DrawDot(SampleBuffer buffer, float x, float y, float depth, (byte R, byte G, byte B) colour,
        float radius, int reach, bool wrapX)
    {
        int cx = (int)MathF.Floor(x), cy = (int)MathF.Floor(y);
        float radiusSquared = radius * radius + 0.25f;
        for (int py = Math.Max(cy - reach, 0); py <= Math.Min(cy + reach, buffer.Height - 1); py++)
        {
            for (int px = cx - reach; px <= cx + reach; px++)
            {
                int dstX = px;
                if ((uint)px >= (uint)buffer.Width)
                {
                    if (!wrapX)
                        continue;
                    dstX = px < 0 ? px + buffer.Width : px - buffer.Width;
                }
                float ox = px + 0.5f - x, oy = py + 0.5f - y;
                if (ox * ox + oy * oy <= radiusSquared)
                    buffer.TryWrite(dstX, py, depth, colour.R, colour.G, colour.B);
            }
        }
    }
}
