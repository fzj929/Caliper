using OpenCvSharp;

namespace CaliperDemo;

/// <summary>角点按左上、右上、右下、左下排列。SideInliers[i] 对应从角点 i 出发的顺时针纸边。</summary>
public sealed record DocumentDetection(Point2f[] Corners, CaliperEdge[][] SideInliers);

public static class DocumentScanner
{
    private const int ProbeCount = 32;
    private sealed record Candidate(Point2f[] Corners, double Area, Point[] Contour, Point[] Hull);

    public static DocumentDetection Detect(Mat gray) => Detect(gray, null);

    internal static DocumentDetection Detect(Mat gray, ScanTrace? trace)
    {
        if (gray.Empty() || gray.Type() != MatType.CV_8UC1)
            throw new ArgumentException("Expected a non-empty 8-bit grayscale image.", nameof(gray));

        // 粗轮廓只负责给每条边提供大致位置和方向，最终坐标来自原图上的四条拟合线。
        foreach (Candidate candidate in FindCandidates(gray, trace))
        {
            Point2f[] seed = candidate.Corners;
            ScanAttempt? attempt = trace is null ? null : new ScanAttempt();
            var lines = new Line2D[4];
            var inliers = new CaliperEdge[4][];
            bool measured = true;
            for (int side = 0; side < 4; side++)
            {
                if (!TryMeasureSide(gray, seed[side], seed[(side + 1) % 4],
                        out lines[side], out inliers[side], attempt, side == 0))
                {
                    measured = false;
                    break;
                }
            }
            if (!measured)
                continue;

            // 前一条边和当前边的交点就是当前角点。例如左边与上边相交得到左上角。
            var corners = new Point2f[4];
            for (int i = 0; i < 4; i++)
                corners[i] = Intersect(lines[(i + 3) % 4], lines[i]);
            if (corners.Any(p => !float.IsFinite(p.X) || !float.IsFinite(p.Y) ||
                                 p.X < 0 || p.X >= gray.Cols || p.Y < 0 || p.Y >= gray.Rows))
                continue;
            // 同向转角要求结果仍是顺时针凸四边形，同时拒绝偏离候选太远的交点。
            if (Enumerable.Range(0, 4).Any(i =>
                    Cross(corners[(i + 1) % 4] - corners[i], corners[(i + 2) % 4] - corners[(i + 1) % 4]) <= 0 ||
                    Length(corners[i] - seed[i]) > 0.07 * Math.Min(gray.Cols, gray.Rows)))
                continue;
            var detection = new DocumentDetection(corners, inliers);
            if (attempt is not null)
                trace!.SaveDetection(candidate.Contour, candidate.Hull, seed, attempt, detection);
            return detection;
        }
        throw new InvalidOperationException("No quadrilateral had four supported document edges.");
    }

    public static Mat Rectify(Mat image, DocumentDetection detection, double? widthToHeight = null)
    {
        // 目标矩形的像素尺寸默认取两组对边的平均值。指定宽高比时保持近似像素面积。
        Point2f[] p = detection.Corners;
        double width = 0.5 * (Length(p[1] - p[0]) + Length(p[2] - p[3]));
        double height = 0.5 * (Length(p[3] - p[0]) + Length(p[2] - p[1]));
        if (widthToHeight is double ratio)
        {
            if (!double.IsFinite(ratio) || ratio <= 0)
                throw new ArgumentOutOfRangeException(nameof(widthToHeight));
            double area = width * height;
            width = Math.Sqrt(area * ratio);
            height = Math.Sqrt(area / ratio);
            if (Math.Min(width, height) < 2 || Math.Max(width, height) > 32766)
                throw new ArgumentOutOfRangeException(nameof(widthToHeight), "Output dimensions must be 2–32766 pixels.");
        }
        int w = Math.Max(2, (int)Math.Round(width)), h = Math.Max(2, (int)Math.Round(height));
        // 四对对应点确定单应矩阵。目标矩形的末列和末行下标分别为 w-1 和 h-1。
        Point2f[] rectangle = [new(0, 0), new(w - 1, 0), new(w - 1, h - 1), new(0, h - 1)];
        using var homography = Cv2.GetPerspectiveTransform(p, rectangle);
        var result = new Mat();
        try
        {
            Cv2.WarpPerspective(image, result, homography, new Size(w, h), InterpolationFlags.Cubic);
            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }

    private static Candidate[] FindCandidates(Mat gray, ScanTrace? trace)
    {
        // 在缩小图上找粗轮廓，减少全图搜索开销。
        double scale = Math.Min(1, 1000.0 / Math.Max(gray.Cols, gray.Rows));
        using var search = new Mat();
        Cv2.Resize(gray, search, new Size(Math.Max(1, (int)Math.Round(gray.Cols * scale)),
                                        Math.Max(1, (int)Math.Round(gray.Rows * scale))), 0, 0, InterpolationFlags.Area);
        trace?.Save("03-resized-gray", search);
        using var smooth = new Mat();
        Cv2.GaussianBlur(search, smooth, new Size(5, 5), 0);
        trace?.Save("04-gaussian-blur", smooth);
        // Otsu 提供亮区域候选，Canny 提供由边缘围成的候选。闭运算帮助连接小断口。
        using var bright = new Mat();
        Cv2.Threshold(smooth, bright, 0, 255, ThresholdTypes.Binary | ThresholdTypes.Otsu);
        trace?.Save("05-otsu", bright);
        using var edges = new Mat();
        Cv2.Canny(smooth, edges, 35, 100);
        trace?.Save("06-canny", edges);
        using var kernel = Cv2.GetStructuringElement(MorphShapes.Rect, new Size(5, 5));
        Cv2.MorphologyEx(edges, edges, MorphTypes.Close, kernel);
        trace?.Save("07-canny-closed", edges);
        trace?.SetCoarseSize(search.Size());

        double imageArea = (double)search.Cols * search.Rows;
        var candidates = new List<Candidate>();
        foreach (Mat mask in new[] { bright, edges })
        foreach (Point[] contour in Cv2.FindContoursAsArray(mask, RetrievalModes.List, ContourApproximationModes.ApproxSimple))
        {
            double area = Cv2.ContourArea(contour);
            if (area < 0.06 * imageArea || area > 0.94 * imageArea)
                continue;
            // 凸包可跨过小凹口。用不同简化容差尝试保留四个顶点。
            Point[] hull = Cv2.ConvexHull(contour);
            double perimeter = Cv2.ArcLength(hull, true);
            foreach (double epsilon in new[] { 0.012, 0.02, 0.035 })
            {
                Point[] quad = Cv2.ApproxPolyDP(hull, epsilon * perimeter, true);
                if (quad.Length != 4 || area < 0.75 * Cv2.ContourArea(quad) ||
                    quad.Any(p => p.X <= 1 || p.Y <= 1 || p.X >= search.Cols - 2 || p.Y >= search.Rows - 2))
                    continue;
                // 用像素中心映射坐标，并按实际尺寸分别恢复 X、Y，补偿缩放时的尺寸取整。
                var ordered = quad.Select(p => new Point2f(
                    (float)((p.X + 0.5) * gray.Cols / search.Cols - 0.5),
                    (float)((p.Y + 0.5) * gray.Rows / search.Rows - 0.5))).ToArray();
                if (Cross(ordered[1] - ordered[0], ordered[2] - ordered[1]) < 0)
                    Array.Reverse(ordered);
                // 图像 Y 向下。边中点最高的边作为输出上边，之后按顺时针排列。
                int top = Enumerable.Range(0, 4).MinBy(i => ordered[i].Y + ordered[(i + 1) % 4].Y);
                candidates.Add(new Candidate(
                    Enumerable.Range(0, 4).Select(i => ordered[(top + i) % 4]).ToArray(), area, contour, hull));
                break;
            }
        }
        trace?.SaveCandidates(candidates.Select(c => c.Corners));
        return candidates.OrderByDescending(c => c.Area).ToArray();
    }

    private static bool TryMeasureSide(Mat gray, Point2f start, Point2f end,
        out Line2D line, out CaliperEdge[] inliers, ScanAttempt? attempt, bool topSide)
    {
        Point2f side = end - start;
        double length = Length(side);
        // 顶点按图像坐标顺时针排列，因此 (-dy, dx) 指向纸内。
        // 搜索从纸外扫向纸内，在亮纸暗背景场景下应寻找正响应。
        var inward = new Point2f(-side.Y, side.X);
        var options = new CaliperOptions(
            SearchHalfLength: Math.Clamp((int)Math.Round(length * 0.045), 12, 100),
            ProjectionHalfWidth: Math.Clamp((int)Math.Round(length * 0.012), 3, 16),
            Sigma: 1.5, MinAmplitude: 3, Polarity: EdgePolarity.DarkToLight,
            Selection: EdgeSelection.Strongest);
        var caliper = new Caliper(options);
        var hits = new List<CaliperEdge>();
        // 只布置在边的 8% 到 92%，避免卡尺在角点附近同时采到相邻纸边。
        for (int i = 0; i < ProbeCount; i++)
        {
            float t = 0.08f + 0.84f * i / (ProbeCount - 1);
            Point2f center = start + side * t;
            var window = new CaliperWindow(center, inward, options);
            attempt?.Windows.Add(window);
            Action<double[], double[], int, IReadOnlyList<CaliperEdge>>? capture = null;
            if (attempt is not null && topSide && i == ProbeCount / 2)
                capture = (profile, response, radius, selected) =>
                    attempt.Example = new CaliperExample(window, profile, response, radius, selected);
            hits.AddRange(caliper.Measure(gray, center, inward, capture));
        }
        attempt?.Hits.AddRange(hits);

        // 枚举测点对来提出候选直线。优先选支持点最多的线，支持点数相同则选平方误差更小的线。
        double tolerance = Math.Clamp(length * 0.006, 2, 8);
        line = null!;
        inliers = [];
        double bestError = double.PositiveInfinity;
        for (int i = 0; i < hits.Count - 1; i++)
        for (int j = i + 1; j < hits.Count; j++)
        {
            Point2f origin = hits[i].Position;
            Point2f axis = hits[j].Position - origin;
            double span = Length(axis);
            // 点对要有足够间距，且方向接近粗边，防止局部纹理决定整条边。
            if (span < 0.25 * length || Math.Abs(Cross(axis, side)) > 0.2 * length * span)
                continue;

            var support = new List<CaliperEdge>();
            double error = 0;
            foreach (CaliperEdge hit in hits)
            {
                // 叉积绝对值是平行四边形面积，除以底边长就是点到直线的垂距。
                double distance = Math.Abs(Cross(axis, hit.Position - origin)) / span;
                if (distance <= tolerance)
                {
                    support.Add(hit);
                    error += distance * distance;
                }
            }
            if (support.Count > inliers.Length || (support.Count == inliers.Length && error < bestError))
            {
                inliers = support.ToArray();
                bestError = error;
            }
        }
        // 同时要求点数和覆盖长度，随后用全部内点做最小二乘拟合。
        if (inliers.Length < ProbeCount / 2 ||
            Length(inliers[^1].Position - inliers[0].Position) < 0.55 * length)
            return false;
        line = Cv2.FitLine(inliers.Select(e => e.Position), DistanceTypes.L2, 0, 0.01, 0.01);
        return true;
    }

    private static Point2f Intersect(Line2D a, Line2D b)
    {
        double determinant = a.Vx * b.Vy - a.Vy * b.Vx;
        // 两条边接近平行时，交点会对微小测量误差非常敏感，拒绝这组结果。
        if (Math.Abs(determinant) < 0.1)
            return new Point2f(float.NaN, float.NaN);
        double t = ((b.X1 - a.X1) * b.Vy - (b.Y1 - a.Y1) * b.Vx) / determinant;
        return new Point2f((float)(a.X1 + t * a.Vx), (float)(a.Y1 + t * a.Vy));
    }

    private static double Cross(Point2f a, Point2f b) => (double)a.X * b.Y - (double)a.Y * b.X;
    private static double Length(Point2f p) => Math.Sqrt((double)p.X * p.X + (double)p.Y * p.Y);
}
