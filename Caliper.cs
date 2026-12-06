using OpenCvSharp;

namespace CaliperDemo;

public enum EdgePolarity { Any, DarkToLight, LightToDark }
public enum EdgeSelection { All, First, Last, Strongest }

/// <summary>旋转矩形卡尺的采样范围和边缘筛选条件。</summary>
/// <param name="SearchHalfLength">沿搜索方向的半长，单位为像素。</param>
/// <param name="ProjectionHalfWidth">垂直于搜索方向的平均范围半宽，单位为像素。</param>
/// <param name="Sigma">一维高斯导数的标准差，单位为像素。值越大，响应越平滑。</param>
/// <param name="MinAmplitude">边缘响应绝对值的下限，单位约为灰度级/像素。</param>
/// <param name="Polarity">沿搜索方向允许的亮暗变化类型。</param>
/// <param name="Selection">多个合格边缘的返回规则。首末按搜索顺序，最强按幅值绝对值。</param>
public sealed record CaliperOptions(
    int SearchHalfLength = 20,
    int ProjectionHalfWidth = 5,
    double Sigma = 1.3,
    double MinAmplitude = 4,
    EdgePolarity Polarity = EdgePolarity.Any,
    EdgeSelection Selection = EdgeSelection.All);

/// <summary>一次边缘测量。Position 为原图坐标，Offset 为相对中心的有符号距离，Amplitude 的正值表示暗到亮。</summary>
public readonly record struct CaliperEdge(Point2f Position, double Offset, double Amplitude);

public sealed class Caliper
{
    private readonly CaliperOptions options;
    private readonly double[] weights;

    public Caliper(CaliperOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (options.SearchHalfLength is < 2 or > 4096 ||
            options.ProjectionHalfWidth is < 0 or > 4096 ||
            !double.IsFinite(options.Sigma) || options.Sigma < 0.4 ||
            options.Sigma > (options.SearchHalfLength - 1) / 3.0 ||
            !double.IsFinite(options.MinAmplitude) || options.MinAmplitude <= 0 ||
            !Enum.IsDefined(options.Polarity) || !Enum.IsDefined(options.Selection))
            throw new ArgumentOutOfRangeException(nameof(options), "Invalid caliper settings.");

        this.options = options;
        // 高斯一阶导数是反对称的，只存储一侧权重。使用约 3σ 的截断半径。
        int radius = (int)Math.Ceiling(3 * options.Sigma);
        weights = new double[radius + 1];
        double slopeResponse = 0;
        for (int k = 1; k <= radius; k++)
        {
            double z = k / options.Sigma;
            weights[k] = k * Math.Exp(-0.5 * z * z);
            slopeResponse += 2 * k * weights[k];
        }
        // 归一化后，每像素恰好增加一个灰度级的理想斜坡会产生 +1 的响应。
        for (int k = 1; k <= radius; k++)
            weights[k] /= slopeResponse;
    }

    /// <summary>在灰度图上沿 direction 从负偏移扫向正偏移。卡尺窗口越界时返回空集合。</summary>
    public IReadOnlyList<CaliperEdge> Measure(Mat gray, Point2f center, Point2f direction) =>
        Measure(gray, center, direction, null);

    internal IReadOnlyList<CaliperEdge> Measure(Mat gray, Point2f center, Point2f direction,
        Action<double[], double[], int, IReadOnlyList<CaliperEdge>>? capture)
    {
        ArgumentNullException.ThrowIfNull(gray);
        if (gray.Empty() || gray.Type() != MatType.CV_8UC1)
            throw new ArgumentException("Expected a non-empty 8-bit grayscale image.", nameof(gray));
        double length = Math.Sqrt((double)direction.X * direction.X + (double)direction.Y * direction.Y);
        if (!double.IsFinite(length) || length <= 0 || !float.IsFinite(center.X) || !float.IsFinite(center.Y))
            throw new ArgumentException("The center and nonzero direction must be finite.");

        // 搜索轴 u = (dx, dy)，横向平均轴 v = (-dy, dx)。两轴都按一像素为步长。
        double dx = direction.X / length, dy = direction.Y / length;
        int halfLength = options.SearchHalfLength, halfWidth = options.ProjectionHalfWidth;
        double extentX = Math.Abs(dx) * halfLength + Math.Abs(dy) * halfWidth;
        double extentY = Math.Abs(dy) * halfLength + Math.Abs(dx) * halfWidth;
        if (center.X - extentX < 0 || center.X + extentX > gray.Cols - 1 ||
            center.Y - extentY < 0 || center.Y + extentY > gray.Rows - 1)
            return [];

        // 先沿 v 对灰度取均值，每个搜索位置 s 只留下一个灰度值。
        // 横向平均有助于减弱局部噪声，但太宽会把弯曲或倾斜的边缘摊开。
        var profile = new double[2 * halfLength + 1];
        var pixels = gray.GetGenericIndexer<byte>();
        for (int s = -halfLength; s <= halfLength; s++)
        {
            double sum = 0;
            for (int t = -halfWidth; t <= halfWidth; t++)
            {
                // 旋转后采样点通常落在像素之间，用四个相邻像素做双线性插值。
                double x = Math.Clamp(center.X + dx * s - dy * t, 0, gray.Cols - 1);
                double y = Math.Clamp(center.Y + dy * s + dx * t, 0, gray.Rows - 1);
                int x0 = (int)x, y0 = (int)y;
                int x1 = Math.Min(x0 + 1, gray.Cols - 1), y1 = Math.Min(y0 + 1, gray.Rows - 1);
                double fx = x - x0, fy = y - y0;
                double top = (1 - fx) * pixels[y0, x0] + fx * pixels[y0, x1];
                double bottom = (1 - fx) * pixels[y1, x0] + fx * pixels[y1, x1];
                sum += (1 - fy) * top + fy * bottom;
            }
            profile[s + halfLength] = sum / (2 * halfWidth + 1);
        }

        // 按对称位置的灰度差计算高斯导数响应。后方更亮则为正，后方更暗则为负。
        // 只计算导数核能完整覆盖的位置，避免窗口端点的填充值制造假边。
        int radius = weights.Length - 1;
        var response = new double[profile.Length];
        for (int i = radius; i < profile.Length - radius; i++)
            for (int k = 1; k <= radius; k++)
                response[i] += weights[k] * (profile[i + k] - profile[i - k]);

        var edges = new List<CaliperEdge>();
        for (int i = radius + 1; i < response.Length - radius - 1; i++)
        {
            double signed = response[i];
            double peak = Math.Abs(signed);
            if (peak < options.MinAmplitude ||
                (options.Polarity == EdgePolarity.DarkToLight && signed < 0) ||
                (options.Polarity == EdgePolarity.LightToDark && signed > 0))
                continue;
            // 按当前峰的符号翻转三个响应值，把负边的谷也当成峰来拟合。
            // 相邻样本相等时保留先遇到的一侧，避免重复返回同一个峰。
            double sign = Math.Sign(signed);
            double left = sign * response[i - 1], right = sign * response[i + 1];
            if (peak <= left || peak < right)
                continue;

            // 对峰及其左右两个样本拟合抛物线。顶点 delta 是相对样本 i 的小数偏移。
            // i 是数组下标，减去 halfLength 后才是相对卡尺中心的偏移。
            double delta = 0.5 * (left - right) / (left - 2 * peak + right);
            double offset = i - halfLength + delta;
            double amplitude = sign * (peak + 0.25 * (right - left) * delta);
            edges.Add(new CaliperEdge(
                new Point2f((float)(center.X + dx * offset), (float)(center.Y + dy * offset)),
                offset, amplitude));
        }

        IReadOnlyList<CaliperEdge> selected = edges.Count <= 1 ? edges : options.Selection switch
        {
            EdgeSelection.First => [edges[0]],
            EdgeSelection.Last => [edges[^1]],
            EdgeSelection.Strongest => [edges.MaxBy(edge => Math.Abs(edge.Amplitude))],
            _ => edges
        };
        capture?.Invoke(profile, response, radius, selected);
        return selected;
    }
}
