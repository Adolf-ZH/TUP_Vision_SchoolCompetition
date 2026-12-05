#include "pellet/detector.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cv;
using namespace std;

// 图片读写、命令行参数和程序入口
namespace fs = std::filesystem;
namespace {
struct Options {
    fs::path input;
    fs::path output = "result";
    fs::path config;
    fs::path video;
    double radius = -1;
    bool show = false;
    bool debug = false;
};
void usage() {
    cout << "Green 17mm pellet counter (C++ / OpenCV)\n"
            "Usage: pellet_counter --input IMAGE_OR_DIRECTORY [options]\n"
            "  --output DIR      Output folder (default: result)\n"
            "  --config FILE     YAML detector configuration\n"
            "  --radius PIXELS   Override the small-ball radius; 0 = automatic\n"
            "  --debug           Save masks and distance maps\n"
            "  --show            Show images; any key = next, Esc = close preview\n"
            "  --video FILE.avi  Save a 1280x720 MJPEG demonstration\n"
            "  --help            Show this message\n";
}
// 逐个读取命令行参数，带值的选项会额外读一个字符串。
Options parse(int argc, char **argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const string key = argv[i];
        if (key == "--show") {
            o.show = true;
            continue;
        }
        if (key == "--debug") {
            o.debug = true;
            continue;
        }
        if (key != "--input" && key != "--output" && key != "--config" && key != "--radius" &&
            key != "--video")
            throw invalid_argument("Unknown argument: " + key);
        if (++i >= argc)
            throw invalid_argument("Missing value for " + key);
        const string value = argv[i];
        if (key == "--input")
            o.input = value;
        if (key == "--output")
            o.output = value;
        if (key == "--config")
            o.config = value;
        if (key == "--video")
            o.video = value;
        if (key == "--radius") {
            std::size_t used = 0;
            o.radius = std::stod(value, &used);
            if (used != value.size() || !std::isfinite(o.radius) || o.radius < 0)
                throw invalid_argument("Radius must be a finite nonnegative number");
        }
    }
    if (o.input.empty())
        throw invalid_argument("--input is required");
    if (!o.video.empty() && o.video.extension() != ".avi")
        throw invalid_argument("--video requires an .avi file");
    return o;
}
bool isImage(const fs::path &p) {
    string e = p.extension().string();
    for (char &letter : e) {
        letter = static_cast<char>(std::tolower(static_cast<unsigned char>(letter)));
    }
    return e == ".jpg" || e == ".jpeg" || e == ".png" || e == ".bmp" || e == ".tif" ||
           e == ".tiff" || e == ".webp";
}
string csv(const string &s) {
    string out = "\"";
    for (char c : s) {
        if (c == '"')
            out += '"';
        out += c;
    }
    return out + '"';
}
void save(const fs::path &p, const Mat &im) {
    if (!imwrite(p.string(), im))
        throw runtime_error("Could not write " + p.string());
}
Mat videoFrame(const Mat &im, const string &title) {
    Mat frame(720, 1280, CV_8UC3, Scalar(25, 25, 25)), resized;
    const double scale = std::min(1240. / im.cols, 650. / im.rows);
    resize(im, resized, {}, scale, scale, INTER_AREA);
    resized.copyTo(frame(Rect((1280 - resized.cols) / 2, 50, resized.cols, resized.rows)));
    putText(frame, title, {20, 30}, FONT_HERSHEY_SIMPLEX, 0.7, {255, 255, 255}, 1, LINE_AA);
    return frame;
}
// 把每个球的位置和判定依据保存下来，便于对照原图检查。
void writeDetails(const fs::path &path, const fs::path &input, const pellet::Result &r) {
    FileStorage out(path.string(), FileStorage::WRITE | FileStorage::FORMAT_JSON);
    if (!out.isOpened())
        throw runtime_error("Cannot create " + path.string());
    out << "input" << input.string() << "count" << int(r.balls.size()) << "estimated_radius_px"
        << r.estimated_radius << "dense" << int(r.densely_packed) << "milliseconds"
        << r.milliseconds << "balls"
        << "[";
    for (const pellet::Detection &b : r.balls) {
        const int x = std::max(0, cvFloor(b.center.x - b.radius)),
                  y = std::max(0, cvFloor(b.center.y - b.radius));
        const int right = std::min(r.mask.cols, cvCeil(b.center.x + b.radius) + 1);
        const int bottom = std::min(r.mask.rows, cvCeil(b.center.y + b.radius) + 1);
        out << "{"
            << "center_x" << b.center.x << "center_y" << b.center.y << "radius" << b.radius
            << "box_x" << x << "box_y" << y << "box_width" << right - x << "box_height"
            << bottom - y << "boundary_support" << b.support << "source" << b.source << "}";
    }
    out << "]";
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 1 || (argc == 2 && string(argv[1]) == "--help")) {
            usage();
            if (argc == 1) {
                return 2;
            }
            return 0;
        }
        const Options options = parse(argc, argv);
        pellet::Config config;
        if (!options.config.empty()) {
            config = pellet::Config::load(options.config.string());
        }
        if (options.radius >= 0) {
            config.radius = options.radius;
        }
        const pellet::Detector detector(config);
        vector<fs::path> inputs;
        if (fs::is_regular_file(options.input)) {
            inputs.push_back(options.input);
        } else if (fs::is_directory(options.input)) {
            for (const fs::directory_entry &entry : fs::directory_iterator(options.input)) {
                if (entry.is_regular_file() && isImage(entry.path())) {
                    inputs.push_back(entry.path());
                }
            }
        } else {
            throw runtime_error("Input does not exist: " + options.input.string());
        }
        std::sort(inputs.begin(), inputs.end());
        if (inputs.empty()) {
            throw runtime_error("No images found");
        }
        fs::create_directories(options.output);
        ofstream summary(options.output / "counts.csv");
        if (!summary) {
            throw runtime_error("Cannot create counts.csv");
        }
        summary << "file,count,estimated_radius_px,dense,milliseconds,status\n";
        VideoWriter video;
        if (!options.video.empty()) {
            if (!options.video.parent_path().empty())
                fs::create_directories(options.video.parent_path());
            video.open(options.video.string(), VideoWriter::fourcc('M', 'J', 'P', 'G'), 10,
                       {1280, 720});
            if (!video.isOpened())
                throw runtime_error("Cannot create demonstration video");
        }
        bool preview = options.show;
        int failed = 0;
        for (const fs::path &input : inputs) {
            try {
                const Mat image = imread(input.string(), IMREAD_COLOR);
                if (image.empty())
                    throw runtime_error("Cannot decode input image");
                // 输出名保留原图的扩展名，避免同名的 JPG 和 PNG 相互覆盖。
                const string prefix = input.filename().string();
                const pellet::Result result = detector.run(image);
                save(options.output / (prefix + "_annotated.jpg"), result.annotated);
                writeDetails(options.output / (prefix + "_detections.json"), input, result);
                if (options.debug) {
                    save(options.output / (prefix + "_mask.png"), result.mask);
                    Mat distance;
                    normalize(result.distance, distance, 0, 255, NORM_MINMAX, CV_8U);
                    applyColorMap(distance, distance, COLORMAP_TURBO);
                    save(options.output / (prefix + "_distance.png"), distance);
                }
                if (video.isOpened()) {
                    Mat frame = videoFrame(image, prefix + " | INPUT");
                    for (int f = 0; f < 10; ++f) {
                        video.write(frame);
                    }
                    frame = videoFrame(result.annotated,
                                       prefix + " | COUNT = " + to_string(result.balls.size()));
                    for (int f = 0; f < 30; ++f) {
                        video.write(frame);
                    }
                }
                summary << csv(input.string()) << ',' << result.balls.size() << ','
                        << result.estimated_radius << ',' << result.densely_packed << ','
                        << result.milliseconds << ",ok\n";
                cout << prefix << ": " << result.balls.size() << " green pellets; radius=" << fixed
                     << setprecision(1) << result.estimated_radius << " px; " << result.milliseconds
                     << " ms\n";
                if (preview) {
                    imshow("Green pellet counter", videoFrame(result.annotated, prefix));
                    if ((waitKey(0) & 255) == 27) {
                        preview = false;
                        destroyAllWindows();
                    }
                }
            } catch (const exception &e) {
                ++failed;
                summary << csv(input.string()) << ",,,,," << csv(e.what()) << '\n';
                cerr << input << ": " << e.what() << '\n';
            }
        }
        video.release();
        if (!summary) {
            throw runtime_error("Failed while writing counts.csv");
        }
        cout << "Results: " << fs::absolute(options.output) << '\n';
        if (failed > 0) {
            return 1;
        }
        return 0;
    } catch (const exception &e) {
        cerr << "Error: " << e.what() << '\n';
        return 2;
    }
}
