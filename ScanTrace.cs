using OpenCvSharp;

namespace CaliperDemo;

internal readonly record struct CaliperWindow(Point2f Center, Point2f Inward, CaliperOptions Options);
internal sealed record CaliperExample(CaliperWindow Window, double[] Profile, double[] Response,
    int KernelRadius, IReadOnlyList<CaliperEdge> Selected);

// 每次尝试使用独立记录，区域图和测点图取自最终通过验证的同一个候选。
internal sealed class ScanAttempt
{
    public List<CaliperWindow> Windows { get; } = [];
    public List<CaliperEdge> Hits { get; } = [];
    public CaliperExample? Example { get; set; }
}

internal sealed class ScanTrace(Mat source, string directory, string inputPath)
{
    private static readonly Scalar Yellow = new(0, 215, 255);
    private static readonly Scalar Green = new(45, 225, 50);
    private static readonly Scalar Cyan = new(255, 235, 0);
    private static readonly Scalar Red = new(55, 65, 255);
    private Size coarseSize;

    public void Save(string stage, Mat image)
    {
        string path = Path.Combine(directory, stage + ".png");
        if (string.Equals(path, inputPath, StringComparison.OrdinalIgnoreCase))
            throw new InvalidOperationException("Choose an output directory that does not overwrite the input image.");
        Directory.CreateDirectory(directory);
        if (!Cv2.ImWrite(path, image))
            throw new IOException($"Could not write {path}");
    }

    public void SetCoarseSize(Size size) => coarseSize = size;

    public void SaveCandidates(IEnumerable<Point2f[]> candidates)
    {
        using var overlay = source.Clone();
        foreach (Point2f[] quad in candidates)
            DrawPolygon(overlay, quad, Yellow);
        Save("08-candidate-quads", overlay);
    }

    public void SaveDetection(Point[] contour, Point[] hull, Point2f[] seed,
        ScanAttempt attempt, DocumentDetection detection)
    {
        Point2f Original(Point p) => new(
            (float)((p.X + 0.5) * source.Cols / coarseSize.Width - 0.5),
            (float)((p.Y + 0.5) * source.Rows / coarseSize.Height - 0.5));
        using (var overlay = source.Clone())
        {
            DrawPolygon(overlay, contour.Select(Original).ToArray(), Yellow);
            Save("09-selected-contour", overlay);
        }
        using (var overlay = source.Clone())
        {
            DrawPolygon(overlay, hull.Select(Original).ToArray(), Cyan);
            Save("10-convex-hull", overlay);
        }
        using (var overlay = source.Clone())
        {
            DrawPolygon(overlay, seed, Yellow);
            Save("11-selected-quad", overlay);
            foreach (CaliperWindow window in attempt.Windows)
                DrawWindow(overlay, window, Cyan);
            if (attempt.Example is { } example)
                DrawWindow(overlay, example.Window, Red);
            Save("12-caliper-windows", overlay);
        }
        if (attempt.Example is { } sample)
            SaveProfile(sample);

        CaliperEdge[] inliers = detection.SideInliers.SelectMany(side => side).ToArray();
        using (var overlay = source.Clone())
        {
            foreach (CaliperEdge hit in attempt.Hits)
                Cv2.Circle(overlay, Pixel(hit.Position), 4, Yellow, -1, LineTypes.AntiAlias);
            Save("14-caliper-hits", overlay);
            foreach (CaliperEdge hit in attempt.Hits.Except(inliers))
                Cv2.Circle(overlay, Pixel(hit.Position), 5, Red, -1, LineTypes.AntiAlias);
            foreach (CaliperEdge hit in inliers)
                Cv2.Circle(overlay, Pixel(hit.Position), 4, Green, -1, LineTypes.AntiAlias);
            Save("15-fit-inliers", overlay);
            DrawPolygon(overlay, detection.Corners, Cyan);
            Save("16-fitted-lines", overlay);
        }
    }

    private static void DrawWindow(Mat image, CaliperWindow window, Scalar color)
    {
        Point2f u = window.Inward * (float)(1 / Math.Sqrt(
            (double)window.Inward.X * window.Inward.X + (double)window.Inward.Y * window.Inward.Y));
        Point2f along = u * window.Options.SearchHalfLength;
        Point2f across = new Point2f(-u.Y, u.X) * window.Options.ProjectionHalfWidth;
        Point2f c = window.Center;
        DrawPolygon(image, [c - along - across, c + along - across, c + along + across, c - along + across], color);
        Cv2.ArrowedLine(image, Pixel(c - along), Pixel(c + along), color, 1, LineTypes.AntiAlias, 0, 0.18);
    }

    private void SaveProfile(CaliperExample example)
    {
        using var chart = new Mat(560, 920, MatType.CV_8UC3, Scalar.All(28));
        Scalar text = Scalar.All(235);
        Cv2.PutText(chart, "Top edge / highlighted caliper", new Point(44, 35),
            HersheyFonts.HersheySimplex, 0.8, text, 1, LineTypes.AntiAlias);
        int halfLength = example.Window.Options.SearchHalfLength;
        int X(double index) => 72 + (int)Math.Round(800 * index / (2 * halfLength));

        void Plot(double[] values, int first, int last, int top, string label, Scalar color, double min, double max)
        {
            const int height = 150;
            int Y(double value) => top + (int)Math.Round(height * (max - value) / (max - min));
            Cv2.PutText(chart, label, new Point(72, top - 12),
                HersheyFonts.HersheySimplex, 0.55, text, 1, LineTypes.AntiAlias);
            Cv2.Rectangle(chart, new Point(X(0), top), new Point(X(2 * halfLength), top + height), Scalar.All(115));
            if (min < 0)
            {
                Cv2.Line(chart, new Point(X(0), Y(0)), new Point(X(2 * halfLength), Y(0)), Scalar.All(95));
                int threshold = Y(example.Window.Options.MinAmplitude);
                Cv2.Line(chart, new Point(X(0), threshold), new Point(X(2 * halfLength), threshold), Yellow);
            }
            for (int i = first + 1; i <= last; i++)
                Cv2.Line(chart, new Point(X(i - 1), Y(values[i - 1])), new Point(X(i), Y(values[i])),
                    color, 2, LineTypes.AntiAlias);
            foreach (CaliperEdge hit in example.Selected)
            {
                int x = X(halfLength + hit.Offset);
                Cv2.Line(chart, new Point(x, top), new Point(x, top + height), Red, 1, LineTypes.AntiAlias);
            }
        }

        Plot(example.Profile, 0, example.Profile.Length - 1, 86, "Mean gray level (0 to 255)", Cyan, 0, 255);
        double peak = Math.Max(example.Window.Options.MinAmplitude,
            example.Response.Max(Math.Abs));
        Plot(example.Response, example.KernelRadius, example.Response.Length - 1 - example.KernelRadius,
            310, "Gaussian derivative / yellow: minimum amplitude", Green, -1.15 * peak, 1.15 * peak);
        Cv2.PutText(chart, $"{-halfLength} px (outside)", new Point(72, 486),
            HersheyFonts.HersheySimplex, 0.5, text, 1, LineTypes.AntiAlias);
        Cv2.PutText(chart, $"+{halfLength} px (inside)", new Point(725, 486),
            HersheyFonts.HersheySimplex, 0.5, text, 1, LineTypes.AntiAlias);
        string edgeLabel = example.Selected.Count == 0 ? "No edge selected" :
            FormattableString.Invariant($"Red: selected edge at {example.Selected[0].Offset:F2} px");
        Cv2.PutText(chart, edgeLabel, new Point(72, 526),
            HersheyFonts.HersheySimplex, 0.55, Red, 1, LineTypes.AntiAlias);
        Save("13-caliper-profile", chart);
    }

    private static void DrawPolygon(Mat image, Point2f[] points, Scalar color)
    {
        for (int i = 0; i < points.Length; i++)
            Cv2.Line(image, Pixel(points[i]), Pixel(points[(i + 1) % points.Length]), color, 2, LineTypes.AntiAlias);
    }

    private static Point Pixel(Point2f p) => new((int)Math.Round(p.X), (int)Math.Round(p.Y));
}
