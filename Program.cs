using System.Globalization;
using CaliperDemo;
using OpenCvSharp;

double? ratio = null;
if (args.Length == 3)
{
    if (!double.TryParse(args[2], NumberStyles.Float, CultureInfo.InvariantCulture, out double parsed) ||
        !double.IsFinite(parsed) || parsed <= 0)
    {
        Console.Error.WriteLine("Width-to-height ratio must be a positive number.");
        return 2;
    }
    ratio = parsed;
}
if (args.Length > 3)
{
    Console.Error.WriteLine("Usage: dotnet run -- [image.jpg] [output-directory] [width-to-height]");
    return 2;
}

try
{
    string inputPath = Path.GetFullPath(args.Length >= 1 ? args[0] : "image.jpg");
    string outputDirectory = Path.GetFullPath(args.Length >= 2 ? args[1] : "output");
    string overlayPath = Path.Combine(outputDirectory, "document-edges.png");
    string rectifiedPath = Path.Combine(outputDirectory, "document-rectified.png");
    if (new[] { overlayPath, rectifiedPath }.Contains(inputPath, StringComparer.OrdinalIgnoreCase))
        throw new InvalidOperationException("Choose an output directory that does not overwrite the input image.");

    using var source = Cv2.ImRead(inputPath, ImreadModes.Color);
    if (source.Empty())
        throw new IOException($"Could not read {inputPath}");
    // 灰度图用于找边，透视变换使用原始彩色图，以保留文档颜色。
    using var gray = new Mat();
    Cv2.CvtColor(source, gray, ColorConversionCodes.BGR2GRAY);
    string stepsDirectory = Path.Combine(outputDirectory, "steps");
    var trace = new ScanTrace(source, stepsDirectory, inputPath);
    trace.Save("01-source", source);
    trace.Save("02-gray", gray);
    DocumentDetection detection = DocumentScanner.Detect(gray, trace);
    using var rectified = DocumentScanner.Rectify(source, detection, ratio);
    using var overlay = source.Clone();
    // OpenCV 的绘图接口接受定点坐标。保留 4 位小数位，减少标注时的像素取整误差。
    const int shift = 4;
    Point Pixel(Point2f p) => new((int)Math.Round(p.X * (1 << shift)), (int)Math.Round(p.Y * (1 << shift)));

    string[] names = ["TL", "TR", "BR", "BL"];
    for (int i = 0; i < 4; i++)
    {
        Point2f corner = detection.Corners[i];
        Cv2.Line(overlay, Pixel(corner), Pixel(detection.Corners[(i + 1) % 4]),
            new Scalar(35, 230, 50), 2, LineTypes.AntiAlias, shift);
        foreach (CaliperEdge hit in detection.SideInliers[i])
            Cv2.Circle(overlay, Pixel(hit.Position), 3 << shift, new Scalar(0, 205, 255), -1, LineTypes.AntiAlias, shift);
        Console.WriteLine(FormattableString.Invariant(
            $"{names[i]} ({corner.X:F2}, {corner.Y:F2})   edge inliers: {detection.SideInliers[i].Length}"));
    }
    for (int i = 0; i < 4; i++)
    {
        Point2f corner = detection.Corners[i];
        Cv2.Circle(overlay, Pixel(corner), 6 << shift, new Scalar(40, 40, 255), -1, LineTypes.AntiAlias, shift);
        Cv2.PutText(overlay, names[i], new Point((int)corner.X + 10, (int)corner.Y - 10),
            HersheyFonts.HersheySimplex, 0.75, new Scalar(40, 40, 255), 2, LineTypes.AntiAlias);
    }

    Directory.CreateDirectory(outputDirectory);
    if (!Cv2.ImWrite(overlayPath, overlay) || !Cv2.ImWrite(rectifiedPath, rectified))
        throw new IOException($"Could not write the output images in {outputDirectory}");
    trace.Save("17-corners", overlay);
    trace.Save("18-rectified", rectified);
    Console.WriteLine($"Steps: {stepsDirectory}");
    Console.WriteLine(overlayPath);
    Console.WriteLine($"{rectifiedPath} ({rectified.Cols} x {rectified.Rows})");
    return 0;
}
catch (Exception ex) when (ex is IOException or InvalidOperationException or OpenCVException or ArgumentException)
{
    Console.Error.WriteLine(ex.Message);
    return 1;
}
