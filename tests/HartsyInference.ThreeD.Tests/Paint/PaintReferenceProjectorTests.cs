using HartsyInference.ThreeD.Geometry;
using HartsyInference.ThreeD.Paint;

namespace HartsyInference.ThreeD.Tests.Paint;

/// <summary>Unit lane, synthetic meshes and pictures: fitting the reference picture to the front view and laying it over the generated view.</summary>
public sealed class PaintReferenceProjectorTests
{
    // The XY square at z = 0, facing +z: its front view is the upright square, original +x to the right.
    private static Mesh Plane() => new()
    {
        Vertices = [-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0],
        Indices = [0, 1, 2, 0, 2, 3],
    };

    // A picture of side `size` whose subject is the square [from, to) on both axes, coloured by quadrant: red top left, green top right, blue bottom left, white bottom right.
    private static (byte[] Rgb, byte[] Alpha) Quadrants(int size, int from, int to)
    {
        byte[] rgb = new byte[size * size * 3], alpha = new byte[size * size];
        int middle = (from + to) / 2;
        for (int y = 0; y < size; y++)
            for (int x = 0; x < size; x++)
            {
                int p = y * size + x;
                if (x < from || x >= to || y < from || y >= to)
                {
                    rgb[p * 3] = rgb[p * 3 + 1] = rgb[p * 3 + 2] = 255;
                    continue;
                }
                alpha[p] = 255;
                (byte r, byte g, byte b) = (y < middle, x < middle) switch
                {
                    (true, true) => ((byte)255, (byte)0, (byte)0),
                    (true, false) => ((byte)0, (byte)255, (byte)0),
                    (false, true) => ((byte)0, (byte)0, (byte)255),
                    _ => ((byte)255, (byte)255, (byte)255),
                };
                (rgb[p * 3], rgb[p * 3 + 1], rgb[p * 3 + 2]) = (r, g, b);
            }
        return (rgb, alpha);
    }

    private static (float R, float G, float B) At(PaintReferenceProjection projection, double u, double v)
    {
        int p = (int)(v * projection.Resolution) * projection.Resolution + (int)(u * projection.Resolution);
        Assert.True(projection.Covered[p], $"pixel at ({u}, {v}) is not covered");
        return (projection.Image[p * 3], projection.Image[p * 3 + 1], projection.Image[p * 3 + 2]);
    }

    [Fact]
    public void Project_FitsTheSubjectToTheSilhouetteUprightAndUnmirrored()
    {
        PaintViewRenderer renderer = new(PaintMeshFrame.Create(Plane()));
        (byte[] rgb, byte[] alpha) = Quadrants(300, 60, 240);

        PaintReferenceProjection projection = PaintReferenceProjector.Project(renderer, rgb, alpha, 300, 300, 256)!;

        Assert.True(projection.Fit > 0.95, $"fit {projection.Fit}");
        // The square fills the view's middle; probe a point well inside each quadrant.
        PaintViewRenderer probe = renderer;
        int[] faces = probe.Rasterize(0, 0, 256).FaceIds;
        int first = Array.FindIndex(faces, f => f > 0), last = Array.FindLastIndex(faces, f => f > 0);
        double top = first / 256 / 256.0, bottom = last / 256 / 256.0, left = first % 256 / 256.0, right = last % 256 / 256.0;
        double q1 = 0.25, q3 = 0.75;
        Assert.Equal((1f, 0f, 0f), At(projection, left + (right - left) * q1, top + (bottom - top) * q1));
        Assert.Equal((0f, 1f, 0f), At(projection, left + (right - left) * q3, top + (bottom - top) * q1));
        Assert.Equal((0f, 0f, 1f), At(projection, left + (right - left) * q1, top + (bottom - top) * q3));
    }

    [Fact]
    public void Project_ReportsAPoorFitWhenTheSubjectDoesNotMatchTheSilhouette()
    {
        PaintViewRenderer renderer = new(PaintMeshFrame.Create(Plane()));
        // A tall thin bar against a square mesh.
        int size = 300;
        byte[] rgb = new byte[size * size * 3], alpha = new byte[size * size];
        for (int y = 20; y < 280; y++)
            for (int x = 140; x < 160; x++)
                alpha[y * size + x] = 255;

        PaintReferenceProjection projection = PaintReferenceProjector.Project(renderer, rgb, alpha, size, size, 128)!;

        Assert.True(projection.Fit < PaintReferenceProjector.MinimumFit, $"fit {projection.Fit}");
    }

    [Fact]
    public void Project_ReturnsNullWithoutASubject()
    {
        PaintViewRenderer renderer = new(PaintMeshFrame.Create(Plane()));

        Assert.Null(PaintReferenceProjector.Project(renderer, new byte[64 * 64 * 3], new byte[64 * 64], 64, 64, 64));
    }

    // A quad from (x0, y0) to (x1, y1) at depth z, facing +z, with UVs over [u0, u1] x [0, 1], appended to the given lists.
    private static void Quad(List<float> vertices, List<int> indices, List<float> uvs, float x0, float y0, float x1, float y1, float z, float u0, float u1)
    {
        int b = vertices.Count / 3;
        vertices.AddRange([x0, y0, z, x1, y0, z, x1, y1, z, x0, y1, z]);
        uvs.AddRange([u0, 1, u1, 1, u1, 0, u0, 0]);
        indices.AddRange([b, b + 1, b + 2, b, b + 2, b + 3]);
    }

    private sealed record Scene(PaintViewRenderer Renderer, PaintTexelSurface Surface, PaintReferenceProjection Placement, byte[] Rgb, byte[] Alpha, int Size);

    // A scene whose front silhouette is the square [-1, 1]^2 (the subject's outline), so the placement fit is exact; the picture is Quadrants(300, 60, 240).
    private static Scene Build(Action<List<float>, List<int>, List<float>> extra)
    {
        List<float> vertices = [], uvs = [];
        List<int> indices = [];
        Quad(vertices, indices, uvs, -1, -1, 1, 1, 0, 0, 0.5f);
        extra(vertices, indices, uvs);
        Mesh mesh = new() { Vertices = [.. vertices], Indices = [.. indices], Uvs = [.. uvs] };
        PaintMeshFrame frame = PaintMeshFrame.Create(mesh);
        PaintViewRenderer renderer = new(frame);
        PaintTexelSurface surface = PaintTexelSurface.Create(frame, mesh.Uvs!, 128, 128);
        (byte[] rgb, byte[] alpha) = Quadrants(300, 60, 240);
        PaintReferenceProjection placement = PaintReferenceProjector.Project(renderer, rgb, alpha, 300, 300, 256)!;
        return new Scene(renderer, surface, placement, rgb, alpha, 128);
    }

    private static int Apply(Scene scene, float[] texture, bool[] known) =>
        PaintReferenceProjector.ApplyToTexels(scene.Placement, scene.Renderer, scene.Surface, texture, known, scene.Rgb, scene.Alpha, 300, 300, 3e-3);

    [Theory]
    [InlineData(0.45f)]
    [InlineData(0.21f)]
    public void GrazingReferenceDoesNotStretchAcrossPaintOrHoles(float cosine)
    {
        Scene scene = Build((vertices, _, _) =>
        {
            for (int v = 0; v < vertices.Count; v += 3)
            {
                vertices[v + 2] = vertices[v] * MathF.Sqrt(1f - cosine * cosine);
                vertices[v] *= cosine;
            }
        });
        float[] texture = Enumerable.Repeat(0.5f, scene.Size * scene.Size * 3).ToArray();
        bool[] known = Enumerable.Range(0, scene.Size * scene.Size).Select(i => i % 2 == 0).ToArray();

        Assert.Equal(0, Apply(scene, texture, known));
        Assert.All(texture, value => Assert.Equal(0.5f, value));
    }

    [Theory]
    [InlineData(0.004f)]
    [InlineData(0.02f)]
    public void OverlappingLayersRespectVisibleTriangleEvenInsideDepthTolerance(float separation)
    {
        Scene scene = Build((vertices, indices, uvs) => Quad(vertices, indices, uvs, -1, -1, 1, 1, separation, 0.5f, 1));
        bool[] known = new bool[scene.Size * scene.Size];
        Apply(scene, new float[known.Length * 3], known);
        int middle = scene.Size / 2 * scene.Size + scene.Size / 4;
        Assert.False(known[middle]);
        Assert.True(known[middle + scene.Size / 2]);

        // Generated albedo and material views must agree on the visible layer too.
        PaintViewBake view = PaintBackProjector.Project(scene.Renderer, scene.Surface, new float[256 * 256], 256, 1, 0, 0,
            new PaintBakeOptions { UnreliableBoundaryScale = 0 });
        Assert.Equal(0f, view.Weights[Array.IndexOf(scene.Surface.Texels, middle)]);
        Assert.True(view.Weights[Array.IndexOf(scene.Surface.Texels, middle + scene.Size / 2)] > 0);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ForegroundEdgeBetweenPixelCentresHidesOnlyCoveredTexels(bool reversed)
    {
        Scene scene = Build((vertices, indices, uvs) =>
        {
            // Back texel 18 projects just inside this edge at x = -0.421875. Its raster pixel
            // centre lands just outside at both 256 (generated) and 2048 (reference).
            Quad(vertices, indices, uvs, -0.4223f, -0.7f, 0.4f, 0.7f, 0.2f, 0.5f, 1);
            if (reversed)
                indices.Reverse();
        });
        int covered = scene.Size / 2 * scene.Size + 18;
        bool[] known = new bool[scene.Size * scene.Size];
        Apply(scene, new float[known.Length * 3], known);
        Assert.True(known[covered - 1]);
        Assert.False(known[covered]);

        // Only direct references support both windings.
        if (!reversed)
        {
            PaintViewBake view = PaintBackProjector.Project(scene.Renderer, scene.Surface, new float[256 * 256], 256, 1, 0, 0,
                new PaintBakeOptions { UnreliableBoundaryScale = 0 });
            Assert.True(view.Weights[Array.IndexOf(scene.Surface.Texels, covered - 1)] > 0);
            Assert.Equal(0f, view.Weights[Array.IndexOf(scene.Surface.Texels, covered)]);
        }
    }

    [Theory]
    [InlineData(0.45f)]
    [InlineData(0.21f)]
    public void SideCameraKeepsStripeWidthWhenFrontWouldStretchIt(float cosine)
    {
        float sine = MathF.Sqrt(1f - cosine * cosine);
        Scene scene = Build((vertices, _, _) =>
        {
            for (int v = 0; v < vertices.Count; v += 3)
            {
                vertices[v + 2] = -vertices[v] * sine;
                vertices[v] *= cosine;
            }
        });
        // The object is two units wide. Its centred stripe is half a unit, projected by the side camera.
        const int size = 300;
        double half = 0.25 * sine * scene.Renderer.Frame.Scale * size / PaintCamera.OrthoScale;
        byte[] rgb = new byte[size * size * 3];
        for (int p = 0; p < size * size; p++)
            if (Math.Abs(p % size + 0.5 - size / 2) < half)
                rgb[p * 3] = 255;
        PaintReferencePicture side = new(scene.Placement with { Azimuth = 90, Scale = size, OffsetX = 0, OffsetY = 0 },
            rgb, Enumerable.Repeat((byte)255, size * size).ToArray(), size, size);
        PaintReferencePicture front = new(scene.Placement, scene.Rgb, scene.Alpha, size, size);
        float[] texture = new float[scene.Size * scene.Size * 3];
        bool[] known = new bool[scene.Size * scene.Size];
        PaintReferenceProjector.ApplyToTexels([front, side], scene.Renderer, scene.Surface, texture, known, 3e-3);
        int start = scene.Size / 2 * scene.Size;
        int width = Enumerable.Range(start, scene.Size / 2).Count(t => texture[t * 3] > 0.5f);
        Assert.InRange(width, 15, 17);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void HeadOnViewWinsEvenWhenTheFootprintIsFullyCovered(bool reverse)
    {
        PaintTexelSurface surface = PaintTexelSurface.FromTexels(1, 1, [0], [0, 0, 0]);
        PaintTextureMerger merger = new(surface, 1);
        PaintViewBake headOn = new(1, 1);
        headOn.Weights[0] = headOn.Colors[0] = 1f;
        PaintViewBake grazing = new(1, 1);
        grazing.Weights[0] = 0.3f;
        merger.Add(reverse ? headOn : grazing, 1);
        merger.Add(reverse ? grazing : headOn, 1);
        Assert.InRange(merger.Finish().Texture[0], 0.99f, 1f);
    }

    [Fact]
    public void ApplyToTexels_ReplacesThePaintedColourWithThePicturesOwnOnAFrontFacingSurface()
    {
        Scene scene = Build((_, _, _) => { });
        float[] texture = Enumerable.Repeat(0.5f, scene.Size * scene.Size * 3).ToArray();
        bool[] known = Enumerable.Repeat(true, scene.Size * scene.Size).ToArray();

        int written = Apply(scene, texture, known);

        Assert.True(written > scene.Surface.Count / 2, $"{written} of {scene.Surface.Count}");
        // Away from the quadrant borders every texel is one of the picture's four colours, with nothing of the painted grey mixed in.
        int[] pure = new int[4];
        (float, float, float)[] colours = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)];
        foreach (int texel in scene.Surface.Texels)
        {
            (float r, float g, float b) = (texture[texel * 3], texture[texel * 3 + 1], texture[texel * 3 + 2]);
            for (int k = 0; k < 4; k++)
                if (Math.Abs(r - colours[k].Item1) < 1e-3 && Math.Abs(g - colours[k].Item2) < 1e-3 && Math.Abs(b - colours[k].Item3) < 1e-3)
                    pure[k]++;
        }
        Assert.All(pure, count => Assert.True(count > scene.Surface.Count / 8, string.Join(", ", pure)));
    }

    [Fact]
    public void ApplyToTexels_LeavesSurfacesHiddenBehindANearerOneAlone()
    {
        // A smaller quad in front of the square's centre, on the other half of the atlas.
        Scene scene = Build((vertices, indices, uvs) => Quad(vertices, indices, uvs, -0.4f, -0.4f, 0.4f, 0.4f, 0.5f, 0.5f, 1));
        float[] texture = new float[scene.Size * scene.Size * 3];
        bool[] known = new bool[scene.Size * scene.Size];

        Apply(scene, texture, known);

        // The back square's texels behind the front quad (UV centre of its half) took nothing; its corners did.
        int behind = scene.Size / 2 * scene.Size + scene.Size / 4, corner = 4 * scene.Size + 4;
        Assert.False(known[behind]);
        Assert.True(known[corner]);
        Assert.True(known[scene.Size / 2 * scene.Size + scene.Size * 3 / 4]);
    }

    [Fact]
    public void ApplyToTexels_GivesANearerPartTheDrawnEdgeWhereTheMeshPutItLowerThanDrawn()
    {
        // A brim over a face: the picture's subject is the square [60, 240) with the brim colour above row 140 and the face colour below; the mesh's
        // brim, in front of the face, reaches down to row 144.
        const int size = 300, atlas = 256;
        byte[] rgb = new byte[size * size * 3], alpha = new byte[size * size];
        (byte R, byte G, byte B) brim = (60, 50, 110), face = (230, 180, 150);
        for (int y = 60; y < 240; y++)
            for (int x = 60; x < 240; x++)
            {
                int p = y * size + x;
                alpha[p] = 255;
                (rgb[p * 3], rgb[p * 3 + 1], rgb[p * 3 + 2]) = y < 140 ? brim : face;
            }
        List<float> vertices = [], uvs = [];
        List<int> indices = [];
        float edge = 1 - (144 - 60) / 180f * 2;
        Quad(vertices, indices, uvs, -1, -1, 1, 1, 0, 0, 0.5f);
        Quad(vertices, indices, uvs, -1, edge, 1, 1, 0.3f, 0.5f, 1);
        Mesh mesh = new() { Vertices = [.. vertices], Indices = [.. indices], Uvs = [.. uvs] };
        PaintMeshFrame frame = PaintMeshFrame.Create(mesh);
        PaintViewRenderer renderer = new(frame);
        PaintTexelSurface surface = PaintTexelSurface.Create(frame, mesh.Uvs!, atlas, atlas);
        PaintReferenceProjection placement = PaintReferenceProjector.Project(renderer, rgb, alpha, size, size, 256)!;
        float[] texture = new float[atlas * atlas * 3];
        bool[] known = new bool[atlas * atlas];

        PaintReferenceProjector.ApplyToTexels(placement, renderer, surface, texture, known, rgb, alpha, size, size, 3e-3);

        // The brim's texels just above its lower edge (drawn as face) take the brim colour; the face below the brim keeps the face colour.
        int rim = (int)(atlas * 0.985) * atlas + atlas * 3 / 4, chin = atlas * 3 / 4 * atlas + atlas / 4;
        Assert.True(known[rim] && known[chin]);
        Assert.Equal(brim.R / 255f, texture[rim * 3], 0.08f);
        Assert.Equal(brim.B / 255f, texture[rim * 3 + 2], 0.08f);
        Assert.Equal(face.R / 255f, texture[chin * 3], 0.02f);
    }

    [Fact]
    public void ApplyToTexels_LeavesTheSurfaceBehindANearerPartInPlaceWhenItHasStepsOfItsOwn()
    {
        // A brim drawn down to row 139 but meshed down to row 144, over a narrow face (columns [132, 168)) in front of a farther backdrop, so the
        // face has steps of its own next to the brim. The face's red rises one level per picture row, so any shift on it shows.
        const int size = 300, atlas = 256;
        byte[] rgb = new byte[size * size * 3], alpha = new byte[size * size];
        for (int y = 60; y < 240; y++)
            for (int x = 60; x < 240; x++)
            {
                int p = y * size + x;
                alpha[p] = 255;
                (rgb[p * 3], rgb[p * 3 + 1], rgb[p * 3 + 2]) = y < 140 ? ((byte)60, (byte)50, (byte)110)
                    : x >= 132 && x < 168 ? ((byte)(100 + y - 140), (byte)170, (byte)140) : ((byte)40, (byte)140, (byte)60);
            }
        List<float> vertices = [], uvs = [];
        List<int> indices = [];
        float edge = 1 - (144 - 60) / 180f * 2;
        Quad(vertices, indices, uvs, -1, -1, 1, 1, -0.3f, 0, 1 / 3f);
        Quad(vertices, indices, uvs, -0.2f, -1, 0.2f, 1, 0, 1 / 3f, 2 / 3f);
        Quad(vertices, indices, uvs, -1, edge, 1, 1, 0.3f, 2 / 3f, 1);
        Mesh mesh = new() { Vertices = [.. vertices], Indices = [.. indices], Uvs = [.. uvs] };
        PaintMeshFrame frame = PaintMeshFrame.Create(mesh);
        PaintViewRenderer renderer = new(frame);
        PaintTexelSurface surface = PaintTexelSurface.Create(frame, mesh.Uvs!, atlas, atlas);
        PaintReferenceProjection placement = PaintReferenceProjector.Project(renderer, rgb, alpha, size, size, 256)!;
        float[] texture = new float[atlas * atlas * 3];
        bool[] known = new bool[atlas * atlas];

        PaintReferenceProjector.ApplyToTexels(placement, renderer, surface, texture, known, rgb, alpha, size, size, 3e-3);

        // The brim's rim takes the brim colour; the face's texels in the rows just under the brim (clear of the bicubic ringing at its sides) read
        // the picture's row they sit on.
        int rim = (int)(atlas * 0.985) * atlas + atlas * 5 / 6;
        Assert.True(known[rim]);
        Assert.Equal(110 / 255f, texture[rim * 3 + 2], 0.08f);
        int checkedTexels = 0;
        for (int t = 0; t < atlas; t++)
            for (int c = atlas / 3 + 6; c < atlas * 2 / 3 - 6; c++)
            {
                double y = 1 - (t + 0.5) / atlas * 2, row = 60 + (1 - y) / 2 * 180 - 0.5;
                if (row < 145 || row > 152 || !known[t * atlas + c])
                    continue;
                checkedTexels++;
                Assert.Equal((100 + row - 140) / 255, texture[(t * atlas + c) * 3], 0.75 / 255);
            }
        Assert.True(checkedTexels > 50);
    }

    [Fact]
    public void ApplyToTexels_SkipsSurfacesTurnedAwayFromTheFront()
    {
        // A strip turned 85 degrees about the vertical axis beside the square: the front picture would be a streak on it.
        Scene scene = Build((vertices, indices, uvs) =>
        {
            int b = vertices.Count / 3;
            float dx = MathF.Cos(85f * MathF.PI / 180f) * 0.8f, dz = MathF.Sin(85f * MathF.PI / 180f) * 0.8f;
            vertices.AddRange([1.05f, -1, 0, 1.05f + dx, -1, -dz, 1.05f + dx, 1, -dz, 1.05f, 1, 0]);
            uvs.AddRange([0.5f, 1, 1, 1, 1, 0, 0.5f, 0]);
            indices.AddRange([b, b + 1, b + 2, b, b + 2, b + 3]);
        });
        float[] texture = new float[scene.Size * scene.Size * 3];
        bool[] known = new bool[scene.Size * scene.Size];

        Apply(scene, texture, known);

        for (int y = 8; y < scene.Size - 8; y++)
            for (int x = scene.Size / 2 + 8; x < scene.Size - 8; x++)
                Assert.False(known[y * scene.Size + x], $"texel ({x}, {y}) of the turned strip took the picture");
    }

    [Fact]
    public void ApplyToTexels_BakesEachPictureOntoTheSideItsCameraSees()
    {
        // A box's four sides, each with its own quarter of the atlas; the front faces +z, so the subject's left is +x. Four pictures of one flat colour
        // each, taken from azimuth 0, 90, 180 and 270.
        const int size = 300, atlas = 128;
        float[][] sides =
        [
            [-0.5f, -0.5f, 0.5f, 0.5f, -0.5f, 0.5f, 0.5f, 0.5f, 0.5f, -0.5f, 0.5f, 0.5f],
            [0.5f, -0.5f, 0.5f, 0.5f, -0.5f, -0.5f, 0.5f, 0.5f, -0.5f, 0.5f, 0.5f, 0.5f],
            [0.5f, -0.5f, -0.5f, -0.5f, -0.5f, -0.5f, -0.5f, 0.5f, -0.5f, 0.5f, 0.5f, -0.5f],
            [-0.5f, -0.5f, -0.5f, -0.5f, -0.5f, 0.5f, -0.5f, 0.5f, 0.5f, -0.5f, 0.5f, -0.5f],
        ];
        List<float> vertices = [], uvs = [];
        List<int> indices = [];
        for (int k = 0; k < 4; k++)
        {
            int b = vertices.Count / 3;
            vertices.AddRange(sides[k]);
            uvs.AddRange([k / 4f, 1, (k + 1) / 4f, 1, (k + 1) / 4f, 0, k / 4f, 0]);
            indices.AddRange([b, b + 1, b + 2, b, b + 2, b + 3]);
        }
        Mesh mesh = new() { Vertices = [.. vertices], Indices = [.. indices], Uvs = [.. uvs] };
        PaintMeshFrame frame = PaintMeshFrame.Create(mesh);
        PaintViewRenderer renderer = new(frame);
        PaintTexelSurface surface = PaintTexelSurface.Create(frame, mesh.Uvs!, atlas, atlas);
        (byte R, byte G, byte B)[] colours = [(220, 40, 40), (40, 200, 40), (40, 40, 220), (220, 200, 40)];
        double[] azimuths = [0, 90, 180, 270];
        List<PaintReferencePicture> pictures = [];
        for (int k = 0; k < 4; k++)
        {
            byte[] rgb = new byte[size * size * 3], alpha = new byte[size * size];
            for (int y = 60; y < 240; y++)
                for (int x = 60; x < 240; x++)
                {
                    int p = y * size + x;
                    alpha[p] = 255;
                    (rgb[p * 3], rgb[p * 3 + 1], rgb[p * 3 + 2]) = colours[k];
                }
            PaintReferenceProjection placement = PaintReferenceProjector.Project(renderer, rgb, alpha, size, size, 256, 0, azimuths[k])!;
            Assert.True(placement.Fit > 0.9, $"picture at {azimuths[k]} degrees fits {placement.Fit:F3}");
            pictures.Add(new PaintReferencePicture(placement, rgb, alpha, size, size));
        }
        float[] texture = new float[atlas * atlas * 3];
        bool[] known = new bool[atlas * atlas];

        PaintReferenceProjector.ApplyToTexels(pictures, renderer, surface, texture, known, 3e-3);

        // Front (+z) takes the azimuth-0 picture, the subject's left (+x) the azimuth-90 one, the back the 180 one and the right (-x) the 270 one.
        for (int k = 0; k < 4; k++)
        {
            int texel = atlas / 2 * atlas + (int)((k + 0.5) / 4 * atlas);
            Assert.True(known[texel], $"side {k} took no picture");
            Assert.Equal(colours[k].R / 255f, texture[texel * 3], 0.02f);
            Assert.Equal(colours[k].G / 255f, texture[texel * 3 + 1], 0.02f);
            Assert.Equal(colours[k].B / 255f, texture[texel * 3 + 2], 0.02f);
        }
    }

    [Fact]
    public void ApplyToTexels_TheFirstPictureKeepsASurfaceBothCamerasSeeSquarely()
    {
        // A front face (+z), a 45-degree bevel and the subject's left side (+x), each with its own third of the atlas. The bevel faces the front camera and
        // the azimuth-90 camera equally (about 0.7) and both pictures are at full weight there; it must take the first picture (the caller's own) alone,
        // not half of each: blending two differently drawn pictures there laid a side drawing's ear over the front picture's face.
        const int size = 300, atlas = 96;
        float[][] faces =
        [
            [-0.5f, -0.5f, 0.5f, 0.2f, -0.5f, 0.5f, 0.2f, 0.5f, 0.5f, -0.5f, 0.5f, 0.5f],
            [0.2f, -0.5f, 0.5f, 0.5f, -0.5f, 0.2f, 0.5f, 0.5f, 0.2f, 0.2f, 0.5f, 0.5f],
            [0.5f, -0.5f, 0.2f, 0.5f, -0.5f, -0.5f, 0.5f, 0.5f, -0.5f, 0.5f, 0.5f, 0.2f],
        ];
        List<float> vertices = [], uvs = [];
        List<int> indices = [];
        for (int k = 0; k < 3; k++)
        {
            int b = vertices.Count / 3;
            vertices.AddRange(faces[k]);
            uvs.AddRange([k / 3f, 1, (k + 1) / 3f, 1, (k + 1) / 3f, 0, k / 3f, 0]);
            indices.AddRange([b, b + 1, b + 2, b, b + 2, b + 3]);
        }
        Mesh mesh = new() { Vertices = [.. vertices], Indices = [.. indices], Uvs = [.. uvs] };
        PaintMeshFrame frame = PaintMeshFrame.Create(mesh);
        PaintViewRenderer renderer = new(frame);
        PaintTexelSurface surface = PaintTexelSurface.Create(frame, mesh.Uvs!, atlas, atlas);
        (byte R, byte G, byte B)[] colours = [(220, 40, 40), (40, 200, 40)];
        double[] azimuths = [0, 90];
        List<PaintReferencePicture> pictures = [];
        for (int k = 0; k < 2; k++)
        {
            byte[] rgb = new byte[size * size * 3], alpha = new byte[size * size];
            for (int y = 60; y < 240; y++)
                for (int x = 60; x < 240; x++)
                {
                    int p = y * size + x;
                    alpha[p] = 255;
                    (rgb[p * 3], rgb[p * 3 + 1], rgb[p * 3 + 2]) = colours[k];
                }
            PaintReferenceProjection placement = PaintReferenceProjector.Project(renderer, rgb, alpha, size, size, 256, 0, azimuths[k])!;
            Assert.True(placement.Fit > 0.9, $"picture at {azimuths[k]} degrees fits {placement.Fit:F3}");
            pictures.Add(new PaintReferencePicture(placement, rgb, alpha, size, size));
        }
        float[] texture = new float[atlas * atlas * 3];
        bool[] known = new bool[atlas * atlas];

        PaintReferenceProjector.ApplyToTexels(pictures, renderer, surface, texture, known, 3e-3);

        // The front takes the front picture, the bevel the front picture too, and the side the side picture.
        int[] expected = [0, 0, 1];
        for (int k = 0; k < 3; k++)
        {
            int texel = atlas / 2 * atlas + (int)((k + 0.5) / 3 * atlas);
            Assert.True(known[texel], $"face {k} took no picture");
            Assert.Equal(colours[expected[k]].R / 255f, texture[texel * 3], 0.02f);
            Assert.Equal(colours[expected[k]].G / 255f, texture[texel * 3 + 1], 0.02f);
            Assert.Equal(colours[expected[k]].B / 255f, texture[texel * 3 + 2], 0.02f);
        }
    }

    [Fact]
    public void ApplyToTexels_ASurfaceTheFirstCameraSeesObliquelyTakesThePictureThatSeesItSquarely()
    {
        // A front face (+z), a face turned 70 degrees toward the subject's left (front facing about 0.34, left facing about 0.94) and the left side. The front
        // picture still reaches the turned face at partial weight; it must take the left picture alone, which sees it squarely: letting the front lead there
        // put the front picture's fur collar on the Orc's head, cut off where the collar ends.
        const int size = 300, atlas = 96;
        float[][] faces =
        [
            [-0.5f, -0.5f, 0.5f, 0.2f, -0.5f, 0.5f, 0.2f, 0.5f, 0.5f, -0.5f, 0.5f, 0.5f],
            [0.2f, -0.5f, 0.5f, 0.5f, -0.5f, -0.324f, 0.5f, 0.5f, -0.324f, 0.2f, 0.5f, 0.5f],
            [0.5f, -0.5f, -0.324f, 0.5f, -0.5f, -0.5f, 0.5f, 0.5f, -0.5f, 0.5f, 0.5f, -0.324f],
        ];
        List<float> vertices = [], uvs = [];
        List<int> indices = [];
        for (int k = 0; k < 3; k++)
        {
            int b = vertices.Count / 3;
            vertices.AddRange(faces[k]);
            uvs.AddRange([k / 3f, 1, (k + 1) / 3f, 1, (k + 1) / 3f, 0, k / 3f, 0]);
            indices.AddRange([b, b + 1, b + 2, b, b + 2, b + 3]);
        }
        Mesh mesh = new() { Vertices = [.. vertices], Indices = [.. indices], Uvs = [.. uvs] };
        PaintMeshFrame frame = PaintMeshFrame.Create(mesh);
        PaintViewRenderer renderer = new(frame);
        PaintTexelSurface surface = PaintTexelSurface.Create(frame, mesh.Uvs!, atlas, atlas);
        (byte R, byte G, byte B)[] colours = [(220, 40, 40), (40, 200, 40)];
        double[] azimuths = [0, 90];
        List<PaintReferencePicture> pictures = [];
        for (int k = 0; k < 2; k++)
        {
            byte[] rgb = new byte[size * size * 3], alpha = new byte[size * size];
            for (int y = 60; y < 240; y++)
                for (int x = 60; x < 240; x++)
                {
                    int p = y * size + x;
                    alpha[p] = 255;
                    (rgb[p * 3], rgb[p * 3 + 1], rgb[p * 3 + 2]) = colours[k];
                }
            PaintReferenceProjection placement = PaintReferenceProjector.Project(renderer, rgb, alpha, size, size, 256, 0, azimuths[k])!;
            Assert.True(placement.Fit > 0.9, $"picture at {azimuths[k]} degrees fits {placement.Fit:F3}");
            pictures.Add(new PaintReferencePicture(placement, rgb, alpha, size, size));
        }
        float[] texture = new float[atlas * atlas * 3];
        bool[] known = new bool[atlas * atlas];

        PaintReferenceProjector.ApplyToTexels(pictures, renderer, surface, texture, known, 3e-3);

        // The front takes the front picture; the turned face and the side take the side picture.
        int[] expected = [0, 1, 1];
        for (int k = 0; k < 3; k++)
        {
            int texel = atlas / 2 * atlas + (int)((k + 0.5) / 3 * atlas);
            Assert.True(known[texel], $"face {k} took no picture");
            Assert.Equal(colours[expected[k]].R / 255f, texture[texel * 3], 0.02f);
            Assert.Equal(colours[expected[k]].G / 255f, texture[texel * 3 + 1], 0.02f);
            Assert.Equal(colours[expected[k]].B / 255f, texture[texel * 3 + 2], 0.02f);
        }
    }
}
