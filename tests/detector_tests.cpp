#include "pellet/detector.hpp"

#include <iostream>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cv;
using namespace std;

// CTest 会直接运行这个可执行文件。图片完全由代码生成，不依赖赛事素材。
namespace {
void require(bool value, const string &what) {
    if (!value)
        throw runtime_error(what);
}
// 使用固定尺寸和灰色背景，方便为每个目标指定已知球心。
Mat scene() { return Mat(520, 720, CV_8UC3, Scalar(170, 170, 170)); }
void ball(Mat &im, Point c, int r, Scalar color = {100, 170, 130}) {
    // 小亮斑模拟球面反光，避免测试只覆盖纯色圆形。
    circle(im, c, r, color, FILLED, LINE_AA);
    circle(im, c - Point(r / 4, r / 4), r / 7, color + Scalar(18, 18, 18), FILLED, LINE_AA);
}
void check(const Mat &im, const vector<Point> &targets, const string &name,
           pellet::Config cfg = {}) {
    // 先核对数量，再将每个真值球心与一个尚未使用的检测结果匹配。
    // 只核对数量会漏掉“一个误检抵消一个漏检”的情况。
    pellet::Result r = pellet::Detector(cfg).run(im);
    // 即使本图没有目标，也应生成完整的过程图，供用户逐步排查。
    require(!r.hsv_mask.empty() && !r.color_mask.empty() && !r.mask.empty() &&
                !r.distance.empty() && !r.peak_view.empty() && !r.seed_view.empty() &&
                !r.neighbor_view.empty() && !r.hough_view.empty() && !r.covered_view.empty() &&
                !r.annotated.empty(),
            name + ": missing process image");
    if (r.balls.size() != targets.size()) {
        cerr << name << " estimated radius=" << r.estimated_radius << "\n";
        for (const pellet::Detection &b : r.balls) {
            cerr << b.center << " r=" << b.radius << " support=" << b.support << "\n";
        }
    }
    require(r.balls.size() == targets.size(), name + ": expected " + to_string(targets.size()) +
                                                  ", got " + to_string(r.balls.size()));
    // 每个检测框只能匹配一个已知球心，防止重复检测抵消漏检。
    vector<bool> used(r.balls.size());
    for (const Point &p : targets) {
        bool found = false;
        for (std::size_t i = 0; i < r.balls.size(); ++i)
            if (!used[i] && norm(r.balls[i].center - Point2f(p)) < 8) {
                found = true;
                used[i] = true;
                break;
            }
        require(found, name + ": center mismatch");
    }
    cout << "PASS " << name << '\n';
}
} // namespace
int main() {
    try {
        // 空场景与非绿色球：不应产生绿色小球检测。
        check(scene(), {}, "empty scene");
        Mat im = scene();
        ball(im, {150, 150}, 24, {220, 220, 220});
        ball(im, {260, 220}, 24, {30, 50, 210});
        check(im, {}, "white and red rejection");
        // 多个正常小球、一个大绿球和一个白球：检查目标尺度筛选。
        im = scene();
        vector<Point> pts = {{100, 120}, {240, 120}, {380, 120}, {170, 280}, {390, 300}};
        for (const Point &p : pts) {
            ball(im, p, 24);
        }
        ball(im, {560, 230}, 54);
        ball(im, {560, 400}, 24, {220, 220, 220});
        check(im, pts, "scattered green balls plus large and white distractors");
        // 小球互相接触，考察邻域补全和霍夫圆补全。
        im = scene();
        pts = {{160, 170}, {207, 170}, {254, 170}, {183, 211}, {230, 211}};
        for (const Point &p : pts) {
            ball(im, p, 24);
        }
        check(im, pts, "touching cluster");
        // 方块和长条与球颜色相同，考察形状筛选是否能排除它们。
        im = scene();
        pts = {{140, 170}, {330, 170}, {140, 330}};
        for (const Point &p : pts) {
            ball(im, p, 24);
        }
        rectangle(im, {450, 100, 48, 48}, {100, 170, 130}, FILLED);
        rectangle(im, {440, 320, 160, 24}, {100, 170, 130}, FILLED);
        check(im, pts, "same-color square and strip rejection");
        // 同一场景放大后，自动估计的像素半径也应相应增大。
        Mat scaled;
        im = scene();
        pts = {{140, 170}, {330, 170}, {140, 330}};
        for (const Point &p : pts) {
            ball(im, p, 24);
        }
        resize(im, scaled, {}, 1.5, 1.5);
        vector<Point> larger;
        for (const Point &p : pts) {
            larger.push_back({int(p.x * 1.5), int(p.y * 1.5)});
        }
        check(scaled, larger, "automatic radius after scaling");
        // 手动半径和错误输入都应按接口约定处理。
        pellet::Config cfg;
        cfg.radius = 24;
        check(im, pts, "manual radius override", cfg);
        bool rejected = false;
        try {
            pellet::Detector().run({});
        } catch (const invalid_argument &) {
            rejected = true;
        }
        require(rejected, "empty input must fail");
        cfg.hue_min = 90;
        cfg.hue_max = 20;
        rejected = false;
        try {
            pellet::Detector invalid(cfg);
        } catch (const invalid_argument &) {
            rejected = true;
        }
        require(rejected, "inverted hue range must fail");
        cout << "PASS invalid input and configuration\n";
    } catch (const exception &e) {
        cerr << "FAIL " << e.what() << '\n';
        return 1;
    }
    return 0;
}
