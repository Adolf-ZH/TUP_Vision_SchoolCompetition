#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <vector>

// 对外只暴露配置、单个目标和整张图片的结果。
// 调用者不需要了解距离变换、霍夫圆等内部步骤。
namespace pellet {
struct Config {
    // OpenCV 的 HSV 范围：H 为 0～179，S 和 V 为 0～255。
    // 只有同时满足这三组阈值的像素才会先进入绿色掩膜。
    int hue_min = 26;
    int hue_max = 58;
    int saturation_min = 38;
    int value_min = 40;
    // 在 BGR 原图中，G 分量至少要比 R、B 分量高出这些值。
    // 这一步用于排除 HSV 阈值偶尔选中的灰色或偏青背景。
    int green_red_min = 2;
    int green_blue_min = 5;
    // 单位是原图像素，不是毫米；0 表示从可靠候选自动估计。
    double radius = 0;
    // 距离峰最小半径 = 图像长边像素数 × 该比例。
    double min_radius_fraction = 0.009;
    // 圆周支持率为 0～1：可靠种子要求较高，邻域补全允许较低。
    double seed_support = 0.64;
    double relaxed_support = 0.50;
    // 候选半径相对估计小球半径的允许范围，用于排除尺寸干扰物。
    double min_radius_ratio = 0.65;
    double max_radius_ratio = 1.4;
    // 霍夫圆投票阈值。降低后通常会找到更多候选，也可能增加误检。
    double hough_votes = 12;
    // 画面被圆占据的比例超过此值时，启用密集场景补全。
    double dense_occupancy = 0.42;
    double dense_support = 0.20;
    // 补全候选中心区域的最低绿色像素占比。
    double color_fraction = 0.82;
    // 补全候选中心区域的饱和度中位数、亮度标准差上限。
    double max_saturation = 130;
    double max_value_stddev = 21;
    // 拒绝越界、非有限值以及相互矛盾的配置。
    void validate() const;
    // 从 OpenCV YAML 读取已填写字段；未填写的字段沿用上面的默认值。
    static Config load(const std::string &path);
};
struct Detection {
    cv::Point2f center; // 原图坐标，允许亚像素小数
    float radius = 0;   // 拟合圆半径，单位为原图像素
    float support = 0;  // 72 个方向中，边界落在预期半径附近的比例
    std::string source; // distance、hough 或 visible_arc
};
struct Result {
    std::vector<Detection> balls; // 按位置排序后的目标
    // 以下图片用于展示检测流程，每张都与原图同宽高。
    cv::Mat hsv_mask;            // 第一次 HSV 阈值筛选
    cv::Mat color_mask;          // 再加 BGR 绿色优势筛选
    cv::Mat mask;                // 8 位单通道绿色掩膜
    cv::Mat distance;            // 32 位浮点距离变换图
    cv::Mat peak_view;           // 距离峰候选
    cv::Mat seed_view;           // 高支持率可靠种子
    cv::Mat neighbor_view;       // 接触球邻域补全
    cv::Mat hough_view;          // 霍夫圆补全
    cv::Mat covered_view;        // 可见弧遮挡补全
    cv::Mat annotated;           // 在输入图副本上绘制的框和圆
    double estimated_radius = 0; // 使用的目标半径，单位为像素
    double milliseconds = 0;     // 本次检测耗时
    bool densely_packed = false; // 是否触发密集场景判据
};
class Detector {
  public:
    // 构造时验证配置，避免在图像处理到一半时才发现参数错误。
    explicit Detector(Config config = {});
    // 输入必须是至少 16×16 的 BGR 8 位三通道图；无效输入抛出异常。
    Result run(const cv::Mat &bgr) const;

  private:
    Config config_;
};
} // namespace pellet
