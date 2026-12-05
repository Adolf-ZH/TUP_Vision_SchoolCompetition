#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <vector>

// 参数和检测结果
namespace pellet {
// 颜色阈值使用 OpenCV 的范围：色调为 0～179，饱和度和亮度为 0～255。
struct Config {
    int hue_min = 26;
    int hue_max = 58;
    int saturation_min = 38;
    int value_min = 40;
    int green_red_min = 2;
    int green_blue_min = 5;
    double radius = 0; // 单位为原图像素，填 0 时由程序估计半径
    double min_radius_fraction = 0.009;
    double seed_support = 0.64;
    double relaxed_support = 0.50;
    double min_radius_ratio = 0.65;
    double max_radius_ratio = 1.4;
    double hough_votes = 12;
    double dense_occupancy = 0.42;
    double dense_support = 0.20;
    double color_fraction = 0.82;
    double max_saturation = 130;
    double max_value_stddev = 21;
    void validate() const;
    static Config load(const std::string &path);
};
struct Detection {
    cv::Point2f center;
    float radius = 0;
    float support = 0; // 符合圆形边界的采样方向占比
    std::string source;
};
struct Result {
    std::vector<Detection> balls;
    cv::Mat mask;
    cv::Mat distance;
    cv::Mat annotated;
    double estimated_radius = 0;
    double milliseconds = 0;
    bool densely_packed = false;
};
class Detector {
  public:
    explicit Detector(Config config = {});
    Result run(const cv::Mat &bgr) const;

  private:
    Config config_;
};
} // namespace pellet
