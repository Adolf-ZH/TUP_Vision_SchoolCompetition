#include "pellet/detector.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

using namespace cv;
using namespace std;

// 绿色弹丸检测
namespace pellet {
namespace {
// 下面是内部几何阈值。它们与公开配置一起控制候选筛选，
// 均由示例场景调试得到，并不是物理尺寸或通用概率。
const int RAY_COUNT = 72;          // 检查圆周时的采样方向数
const double MIN_ROUNDNESS = 0.85; // 孤立轮廓的最小圆度
const double MIN_ARC_AREA = 0.42;  // 可见绿色面积占包围圆面积的下限
const double MAX_ARC_AREA = 0.80;  // 可见绿色面积占包围圆面积的上限

bool isFraction(double value) { return std::isfinite(value) && value >= 0 && value <= 1; }

bool hasMoreSupport(const Detection &first, const Detection &second) {
    return first.support > second.support;
}

bool comesBefore(const Detection &first, const Detection &second) {
    if (first.center.y != second.center.y) {
        return first.center.y < second.center.y;
    }
    return first.center.x < second.center.x;
}
// 从候选中心沿 72 个方向向外扫描掩膜。
// 每个方向第一次遇到非绿色像素时，若距离在候选半径的 0.75～1.3 倍之间，
// 就认为这个方向支持“这里是一个圆”。返回支持方向数 / 总方向数。
// 出界的方向不会加分，因此靠近图像边缘的球可能得到偏低的值。
float boundarySupport(const Mat &mask, const Detection &c) {
    int supported = 0;
    for (int ray = 0; ray < RAY_COUNT; ++ray) {
        const double angle = ray * 2 * CV_PI / RAY_COUNT;
        // 从半径的一半开始扫描，避免中心附近的噪点直接成为边界。
        for (double ratio = 0.5; ratio < 1.56; ratio += 0.03) {
            const int x = cvRound(c.center.x + std::cos(angle) * ratio * c.radius);
            const int y = cvRound(c.center.y + std::sin(angle) * ratio * c.radius);
            // 射线走出了照片，此方向缺少可用的边界。
            if (x < 0 || x >= mask.cols || y < 0 || y >= mask.rows)
                break;
            if (mask.at<unsigned char>(y, x) == 0) {
                if (ratio > 0.75 && ratio < 1.3)
                    ++supported;
                break;
            }
        }
    }
    return static_cast<float>(supported) / RAY_COUNT;
}
// 只统计第一轮已经确认的小球，避免新补出的候选相互支持。
// limit 是中心之间的最大像素距离，并非两个圆是否相交的判断。
int countNeighbours(const Detection &ball, const vector<Detection> &confirmed, double limit) {
    int count = 0;
    for (const Detection &other : confirmed) {
        if (norm(ball.center - other.center) < limit) {
            ++count;
        }
    }
    return count;
}
// 候选中心过近时只保留一个，防止距离峰和霍夫圆重复计数。
// factor 乘以两个候选中较大的半径，作为去重距离阈值。
bool overlaps(const Detection &c, const vector<Detection> &kept, double factor) {
    for (const Detection &other : kept) {
        double distance = norm(c.center - other.center);
        if (distance < factor * std::max(c.radius, other.radius)) {
            return true;
        }
    }
    return false;
}
// 只检查包含候选中心的轮廓，不让旁边的绿色物体影响判断。
// 若轮廓碰到局部窗口边缘，或面积明显大于单球，说明可能是粘连区域；
// 此时整体圆度不能代表单颗球，交给后面的邻域和霍夫圆步骤处理。
// 其余孤立区域用凸包的 4π×面积/周长² 计算圆度，以排除绿色方块。
bool isolatedShape(const Mat &mask, const Detection &c) {
    const int extent = cvCeil(c.radius * 1.6);
    const Rect roi = Rect(cvRound(c.center.x) - extent, cvRound(c.center.y) - extent,
                          2 * extent + 1, 2 * extent + 1) &
                     Rect(0, 0, mask.cols, mask.rows);
    vector<vector<Point>> contours;
    findContours(mask(roi), contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    const Point2f local = c.center - Point2f(float(roi.x), float(roi.y));
    for (const vector<Point> &contour : contours) {
        if (pointPolygonTest(contour, local, false) < 0)
            continue;
        const Rect bounds = boundingRect(contour);
        if (bounds.x == 0 || bounds.y == 0 || bounds.br().x >= roi.width ||
            bounds.br().y >= roi.height)
            return true;
        const double area = contourArea(contour);
        if (area > 1.55 * CV_PI * c.radius * c.radius)
            return true;
        vector<Point> hull;
        convexHull(contour, hull);
        const double perimeter = arcLength(hull, true);
        return perimeter > 0 &&
               4 * CV_PI * contourArea(hull) / (perimeter * perimeter) >= MIN_ROUNDNESS;
    }
    return false;
}
// 只检查半径 0.8R 的中心圆盘，减少球边阴影和邻球对颜色判断的影响。
// 绿色占比要求中心确实落在目标上；饱和度中位数和亮度标准差用于
// 抑制包装印刷、强纹理等恰好呈圆形的干扰物。
bool plausibleColor(const Mat &hsv, const Mat &mask, const Detection &c, const Config &cfg) {
    const float r = c.radius * 0.8f;
    const Rect roi = Rect(cvFloor(c.center.x - r), cvFloor(c.center.y - r), cvCeil(2 * r) + 1,
                          cvCeil(2 * r) + 1) &
                     Rect(0, 0, mask.cols, mask.rows);
    if (roi.empty())
        return false;
    vector<unsigned char> saturation;
    double sum = 0, sqsum = 0;
    int green = 0, count = 0;
    for (int y = roi.y; y < roi.br().y; ++y) {
        for (int x = roi.x; x < roi.br().x; ++x) {
            if (norm(Point2f(float(x), float(y)) - c.center) >= r)
                continue;
            const Vec3b pixel = hsv.at<Vec3b>(y, x);
            saturation.push_back(pixel[1]);
            sum += pixel[2];
            sqsum += double(pixel[2]) * pixel[2];
            green += mask.at<unsigned char>(y, x) != 0;
            ++count;
        }
    }
    if (!count || double(green) / count < cfg.color_fraction)
        return false;
    // 只需要中位数，不必将所有像素排序；nth_element 可直接定位中间值。
    std::nth_element(saturation.begin(), saturation.begin() + saturation.size() / 2,
                     saturation.end());
    const double stddev = std::sqrt(std::max(0., sqsum / count - (sum / count) * (sum / count)));
    return saturation[saturation.size() / 2] <= cfg.max_saturation &&
           stddev <= cfg.max_value_stddev;
}
// 距离变换值表示绿色像素到最近非绿色像素的距离。
// 一个圆形区域的中心通常是局部峰，峰值近似其半径。
// 膨胀图提供局部最大值；连通域把同一块平坦峰顶合并成一个候选。
vector<Detection> distancePeaks(const Mat &distance, const Mat &mask, const Config &cfg) {
    const int longest = std::max(mask.rows, mask.cols);
    const int kernel = std::max(5, (int(longest * 0.012) / 2) * 2 + 1);
    Mat dilated, maxima, labels, stats, centers;
    dilate(distance, dilated, Mat::ones(kernel, kernel, CV_8U));
    maxima = (distance >= dilated - 0.001) &
             (distance > std::max(2., longest * cfg.min_radius_fraction));
    const int n = connectedComponentsWithStats(maxima, labels, stats, centers);
    vector<Detection> peaks;
    for (int i = 1; i < n; ++i) {
        Detection c;
        c.center = {float(centers.at<double>(i, 0)), float(centers.at<double>(i, 1))};
        c.radius = distance.at<float>(cvRound(c.center.y), cvRound(c.center.x));
        c.support = boundarySupport(mask, c);
        c.source = "distance";
        if (c.support >= cfg.relaxed_support && isolatedShape(mask, c))
            peaks.push_back(c);
    }
    // 先保留圆周支持率高的候选，再按中心距离去掉重复峰。
    std::stable_sort(peaks.begin(), peaks.end(), hasMoreSupport);
    vector<Detection> kept;
    for (const Detection &c : peaks) {
        if (!overlaps(c, kept, 1.15)) {
            kept.push_back(c);
        }
    }
    return kept;
}
// 数一数每个可靠候选附近有多少个相似半径，选出邻居最多的那个。
// 这样大绿球即使形成峰，也不易把小球的目标尺度带偏。
// 没有可靠种子时返回 0，表示自动模式无法估计目标尺度。
float dominantRadius(const vector<Detection> &seeds) {
    float best = 0;
    std::size_t best_count = 0;
    for (const Detection &c : seeds) {
        std::size_t count = 0;
        for (const Detection &other : seeds) {
            if (other.radius >= 0.8 * c.radius && other.radius <= 1.25 * c.radius) {
                ++count;
            }
        }
        if (count > best_count) {
            best_count = count;
            best = c.radius;
        }
    }
    return best;
}
// 先用 HSV 做宽范围颜色分割，再用 BGR 的 G-R、G-B 差值筛选。
// HSV 图还会被后续的候选中心颜色检查使用，避免重复转换。
Mat getGreenMask(const Mat &bgr, const Config &cfg, Mat &hsv, Mat &hsv_mask, Mat &color_mask) {
    Mat mask;
    cvtColor(bgr, hsv, COLOR_BGR2HSV);
    inRange(hsv, Scalar(cfg.hue_min, cfg.saturation_min, cfg.value_min),
            Scalar(cfg.hue_max, 255, 255), mask);
    // 保存颜色筛选的两个阶段，便于观察误检是在哪一道筛选中产生的。
    hsv_mask = mask.clone();
    for (int y = 0; y < bgr.rows; ++y)
        for (int x = 0; x < bgr.cols; ++x) {
            const Vec3b pixel = bgr.at<Vec3b>(y, x);
            if (int(pixel[1]) - pixel[2] < cfg.green_red_min ||
                int(pixel[1]) - pixel[0] < cfg.green_blue_min)
                mask.at<unsigned char>(y, x) = 0;
        }
    color_mask = mask.clone();
    // 核大小随图像长边缩放并保持奇数；闭运算填小孔，中值滤波去散点。
    const int k = std::max(5, (int(std::max(bgr.rows, bgr.cols) * 0.003) / 2) * 2 + 1);
    morphologyEx(mask, mask, MORPH_CLOSE, getStructuringElement(MORPH_ELLIPSE, {k, k}));
    medianBlur(mask, mask, 5);
    return mask;
}

// 将某一步已经选出的候选画在原图副本上。
// 黄色圈表示拟合半径，红点表示中心；左上角的数字是当前步骤的候选数量。
Mat showCandidates(const Mat &bgr, const vector<Detection> &candidates, const string &stage) {
    Mat image = bgr.clone();
    for (const Detection &candidate : candidates) {
        const Point center(cvRound(candidate.center.x), cvRound(candidate.center.y));
        circle(image, center, cvRound(candidate.radius), {0, 220, 255}, 2, LINE_AA);
        circle(image, center, 3, {0, 0, 255}, FILLED, LINE_AA);
    }
    rectangle(image, {0, 0}, {std::min(460, image.cols), std::min(40, image.rows)}, {30, 30, 30},
              FILLED);
    putText(image, stage + ": " + to_string(candidates.size()), {8, 27}, FONT_HERSHEY_SIMPLEX, 0.7,
            {255, 255, 255}, 2, LINE_AA);
    return image;
}

// 距离峰难以分开互相接触的小球，所以再用霍夫圆寻找圆形边缘。
// 灰度图保留阴影形成的球间边缘；掩膜图补充灰度对比度弱的球。
// 两路候选均经过相同的去重、颜色、形状和圆周支持率检查。
void findRoundPellets(const Mat &bgr, const Mat &hsv, const Config &cfg,
                      const vector<Detection> &strong, Result &result) {
    // 在灰度图中寻找圆，两颗绿球交界处的阴影也可以形成边缘。
    Mat gray;
    cvtColor(bgr, gray, COLOR_BGR2GRAY);
    GaussianBlur(gray, gray, {5, 5}, 1);
    vector<Vec3f> circles;
    const int rmin = std::max(2, cvRound(0.8 * result.estimated_radius));
    const int rmax = std::max(rmin + 1, cvRound(1.25 * result.estimated_radius));
    HoughCircles(gray, circles, HOUGH_GRADIENT, 1, std::max(2., 1.25 * result.estimated_radius), 55,
                 cfg.hough_votes, rmin, rmax);
    // 用灰度霍夫圆的面积总和粗略判断是否密集；它不是严格的像素占有率，
    // 因为圆可能重叠，所以只用作启发式开关。
    double occupied = 0;
    for (const Vec3f &circle_data : circles) {
        occupied += CV_PI * circle_data[2] * circle_data[2];
    }
    result.densely_packed = occupied / (double(bgr.rows) * bgr.cols) > cfg.dense_occupancy;
    // 再从绿色掩膜找一遍圆，补充灰度反差较弱的目标。
    Mat smooth_mask;
    GaussianBlur(result.mask, smooth_mask, {5, 5}, 1);
    vector<Vec3f> mask_circles;
    HoughCircles(smooth_mask, mask_circles, HOUGH_GRADIENT, 1,
                 std::max(2., 1.25 * result.estimated_radius), 55, cfg.hough_votes, rmin, rmax);
    circles.insert(circles.end(), mask_circles.begin(), mask_circles.end());
    for (const Vec3f &circle_data : circles) {
        Detection c{{circle_data[0], circle_data[1]}, circle_data[2], 0, "hough"};
        if (overlaps(c, result.balls, 1.1) || !plausibleColor(hsv, result.mask, c, cfg) ||
            !isolatedShape(result.mask, c))
            continue;
        c.support = boundarySupport(result.mask, c);
        int neighbours = countNeighbours(c, strong, 4 * result.estimated_radius);
        // 密集区域或可靠邻球较多时，接触边界通常不完整，因此放宽门槛。
        const double required =
            (result.densely_packed || neighbours >= 2) ? cfg.dense_support : cfg.seed_support;
        if (c.support >= required)
            result.balls.push_back(c);
    }
}

// 对密集场景尝试从部分可见轮廓恢复小球。
// 最小外接圆给出候选尺寸；面积覆盖率和外圈弧长限制用于排除
// 完整大块绿色区域及细碎噪点。该步骤只在密集场景启用。
void findCoveredPellets(Result &result) {
    vector<vector<Point>> contours;
    findContours(result.mask, contours, RETR_EXTERNAL, CHAIN_APPROX_NONE);
    for (const vector<Point> &contour : contours) {
        Detection c;
        minEnclosingCircle(contour, c.center, c.radius);
        if (c.radius < 0.85 * result.estimated_radius ||
            c.radius > 1.18 * result.estimated_radius || overlaps(c, result.balls, 1.1))
            continue;
        const double coverage = contourArea(contour) / (CV_PI * c.radius * c.radius);
        if (coverage < MIN_ARC_AREA || coverage > MAX_ARC_AREA)
            continue;
        // 统计靠近拟合圆外圈的轮廓点，要求有足够长的可见弧。
        int arc = 0;
        for (const Point &point : contour) {
            const double distance = norm(Point2f(point) - c.center);
            if (distance >= 0.84 * c.radius)
                ++arc;
        }
        if (arc < 0.29 * 2 * CV_PI * c.radius)
            continue;
        c.support = boundarySupport(result.mask, c);
        c.source = "visible_arc";
        result.balls.push_back(c);
    }
}

// 在原图副本上绘制结果，不改变调用者传入的图片。
// 先按从上到下、从左到右排序，使每次运行的编号更容易比较。
void drawResult(Result &result, const Mat &bgr) {
    result.annotated = bgr.clone();
    std::sort(result.balls.begin(), result.balls.end(), comesBefore);
    int id = 0;
    for (const Detection &ball : result.balls) {
        const int r = cvCeil(ball.radius);
        const Point center(cvRound(ball.center.x), cvRound(ball.center.y));
        const Rect box =
            Rect(center.x - r, center.y - r, 2 * r + 1, 2 * r + 1) & Rect(0, 0, bgr.cols, bgr.rows);
        rectangle(result.annotated, box, {0, 0, 255}, 2);
        // 黄色圆圈表示按球心和半径拟合的外形。
        circle(result.annotated, center, r, {0, 220, 255}, 1, LINE_AA);
        putText(result.annotated, to_string(++id), {box.x, std::max(15, box.y - 3)},
                FONT_HERSHEY_SIMPLEX, 0.5, {0, 0, 0}, 3, LINE_AA);
        putText(result.annotated, to_string(id), {box.x, std::max(15, box.y - 3)},
                FONT_HERSHEY_SIMPLEX, 0.5, {255, 255, 255}, 1, LINE_AA);
    }
    rectangle(result.annotated, {0, 0}, {std::min(310, bgr.cols), std::min(40, bgr.rows)},
              {30, 30, 30}, FILLED);
    putText(result.annotated, "Green pellets: " + to_string(id), {8, 27}, FONT_HERSHEY_SIMPLEX, 0.7,
            {0, 255, 0}, 2, LINE_AA);
}
} // namespace
void Config::validate() const {
    // 文件里的坏参数应在运行前报错；支持率和占比必须在 0～1 范围。
    if (hue_min < 0 || hue_max > 179 || hue_min > hue_max || saturation_min < 0 ||
        saturation_min > 255 || value_min < 0 || value_min > 255 || green_red_min < 0 ||
        green_red_min > 255 || green_blue_min < 0 || green_blue_min > 255 ||
        !std::isfinite(radius) || radius < 0 || !std::isfinite(min_radius_fraction) ||
        min_radius_fraction <= 0 || min_radius_fraction > 0.25 || !isFraction(seed_support) ||
        !isFraction(relaxed_support) || relaxed_support > seed_support ||
        !isFraction(dense_support) || !isFraction(color_fraction) ||
        !std::isfinite(min_radius_ratio) || min_radius_ratio <= 0 || min_radius_ratio > 1 ||
        !std::isfinite(max_radius_ratio) || max_radius_ratio < 1 || max_radius_ratio > 3 ||
        !std::isfinite(hough_votes) || hough_votes <= 0 || !isFraction(dense_occupancy) ||
        !std::isfinite(max_saturation) || max_saturation < 0 || max_saturation > 255 ||
        !std::isfinite(max_value_stddev) || max_value_stddev <= 0)
        throw invalid_argument("Invalid detector configuration");
}
Config Config::load(const string &path) {
    Config c;
    FileStorage fs(path, FileStorage::READ);
    if (!fs.isOpened())
        throw runtime_error("Cannot open configuration: " + path);
    // 从默认配置开始，只覆盖文件中实际填写的参数。
    // OpenCV FileStorage 的空节点表示该字段未提供，不等于数值 0。
    if (!fs["hue_min"].empty()) {
        fs["hue_min"] >> c.hue_min;
    }
    if (!fs["hue_max"].empty()) {
        fs["hue_max"] >> c.hue_max;
    }
    if (!fs["saturation_min"].empty()) {
        fs["saturation_min"] >> c.saturation_min;
    }
    if (!fs["value_min"].empty()) {
        fs["value_min"] >> c.value_min;
    }
    if (!fs["green_red_min"].empty()) {
        fs["green_red_min"] >> c.green_red_min;
    }
    if (!fs["green_blue_min"].empty()) {
        fs["green_blue_min"] >> c.green_blue_min;
    }
    if (!fs["radius"].empty()) {
        fs["radius"] >> c.radius;
    }
    if (!fs["min_radius_fraction"].empty()) {
        fs["min_radius_fraction"] >> c.min_radius_fraction;
    }
    if (!fs["seed_support"].empty()) {
        fs["seed_support"] >> c.seed_support;
    }
    if (!fs["relaxed_support"].empty()) {
        fs["relaxed_support"] >> c.relaxed_support;
    }
    if (!fs["min_radius_ratio"].empty()) {
        fs["min_radius_ratio"] >> c.min_radius_ratio;
    }
    if (!fs["max_radius_ratio"].empty()) {
        fs["max_radius_ratio"] >> c.max_radius_ratio;
    }
    if (!fs["hough_votes"].empty()) {
        fs["hough_votes"] >> c.hough_votes;
    }
    if (!fs["dense_occupancy"].empty()) {
        fs["dense_occupancy"] >> c.dense_occupancy;
    }
    if (!fs["dense_support"].empty()) {
        fs["dense_support"] >> c.dense_support;
    }
    if (!fs["color_fraction"].empty()) {
        fs["color_fraction"] >> c.color_fraction;
    }
    if (!fs["max_saturation"].empty()) {
        fs["max_saturation"] >> c.max_saturation;
    }
    if (!fs["max_value_stddev"].empty()) {
        fs["max_value_stddev"] >> c.max_value_stddev;
    }
    c.validate();
    return c;
}
Detector::Detector(Config config) : config_(config) { config_.validate(); }
Result Detector::run(const Mat &bgr) const {
    if (bgr.empty() || bgr.type() != CV_8UC3 || bgr.rows < 16 || bgr.cols < 16)
        throw invalid_argument("Expected a nonempty BGR8 image of at least 16x16");
    const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    Result result;
    Mat hsv;
    result.mask = getGreenMask(bgr, config_, hsv, result.hsv_mask, result.color_mask);
    // 第一步：绿色掩膜与距离变换。高支持率的距离峰用于确定尺度。
    distanceTransform(result.mask, result.distance, DIST_L2, 5);
    GaussianBlur(result.distance, result.distance, {0, 0}, 1);
    const vector<Detection> peaks = distancePeaks(result.distance, result.mask, config_);
    result.peak_view = showCandidates(bgr, peaks, "Distance peaks");
    vector<Detection> seeds;
    for (const Detection &c : peaks) {
        if (c.support >= config_.seed_support) {
            seeds.push_back(c);
        }
    }
    if (config_.radius > 0) {
        // 手动半径适用于固定拍摄距离；自动半径需要足够多的可靠种子。
        result.estimated_radius = config_.radius;
    } else {
        result.estimated_radius = dominantRadius(seeds);
    }
    if (result.estimated_radius > 0) {
        // 第二步：先接受尺寸合适的可靠峰，再补充接触球和霍夫圆候选。
        for (const Detection &c : seeds) {
            if (c.radius >= result.estimated_radius * config_.min_radius_ratio &&
                c.radius <= result.estimated_radius * config_.max_radius_ratio)
                result.balls.push_back(c);
        }
        result.seed_view = showCandidates(bgr, result.balls, "Reliable seeds");
        // 粘连处的边界可能不完整，用附近已经确认的小球辅助判断。
        // strong 在补全前复制，避免后加候选互相提高可信度。
        const vector<Detection> strong = result.balls;
        for (const Detection &c : peaks) {
            if (c.support >= config_.seed_support ||
                c.radius < result.estimated_radius * config_.min_radius_ratio ||
                c.radius > result.estimated_radius * config_.max_radius_ratio ||
                overlaps(c, result.balls, 1.1))
                continue;
            int neighbours = countNeighbours(c, strong, 4 * result.estimated_radius);
            if (neighbours >= 2 && plausibleColor(hsv, result.mask, c, config_))
                result.balls.push_back(c);
        }
        result.neighbor_view = showCandidates(bgr, result.balls, "Neighbour completion");
        findRoundPellets(bgr, hsv, config_, strong, result);
        result.hough_view = showCandidates(bgr, result.balls, "Hough completion");
        if (result.densely_packed) {
            // 第三步：只在密集场景尝试从部分可见弧恢复遮挡目标。
            findCoveredPellets(result);
        }
    }
    // 即使没有估计出目标半径，也输出空候选图，让每张图片有相同的步骤文件。
    if (result.seed_view.empty()) {
        result.seed_view = showCandidates(bgr, result.balls, "Reliable seeds");
        result.neighbor_view = showCandidates(bgr, result.balls, "Neighbour completion");
        result.hough_view = showCandidates(bgr, result.balls, "Hough completion");
    }
    result.covered_view = showCandidates(bgr, result.balls, "Visible arc completion");
    drawResult(result, bgr);
    result.milliseconds =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return result;
}
} // namespace pellet
