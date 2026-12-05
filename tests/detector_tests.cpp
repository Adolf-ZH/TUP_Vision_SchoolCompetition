#include "pellet/detector.hpp"

#include <iostream>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cv;
using namespace std;

// 合成图片自检，由 --self-test 调用
namespace {
void require(bool value, const string &what) {
    if (!value)
        throw runtime_error(what);
}
Mat scene() { return Mat(520, 720, CV_8UC3, Scalar(170, 170, 170)); }
void ball(Mat &im, Point c, int r, Scalar color = {100, 170, 130}) {
    circle(im, c, r, color, FILLED, LINE_AA);
    circle(im, c - Point(r / 4, r / 4), r / 7, color + Scalar(18, 18, 18), FILLED, LINE_AA);
}
void check(const Mat &im, const vector<Point> &targets, const string &name,
           pellet::Config cfg = {}) {
    pellet::Result r = pellet::Detector(cfg).run(im);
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
        check(scene(), {}, "empty scene");
        Mat im = scene();
        ball(im, {150, 150}, 24, {220, 220, 220});
        ball(im, {260, 220}, 24, {30, 50, 210});
        check(im, {}, "white and red rejection");
        im = scene();
        vector<Point> pts = {{100, 120}, {240, 120}, {380, 120}, {170, 280}, {390, 300}};
        for (const Point &p : pts) {
            ball(im, p, 24);
        }
        ball(im, {560, 230}, 54);
        ball(im, {560, 400}, 24, {220, 220, 220});
        check(im, pts, "scattered green balls plus large and white distractors");
        im = scene();
        pts = {{160, 170}, {207, 170}, {254, 170}, {183, 211}, {230, 211}};
        for (const Point &p : pts) {
            ball(im, p, 24);
        }
        check(im, pts, "touching cluster");
        im = scene();
        pts = {{140, 170}, {330, 170}, {140, 330}};
        for (const Point &p : pts) {
            ball(im, p, 24);
        }
        rectangle(im, {450, 100, 48, 48}, {100, 170, 130}, FILLED);
        rectangle(im, {440, 320, 160, 24}, {100, 170, 130}, FILLED);
        check(im, pts, "same-color square and strip rejection");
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
