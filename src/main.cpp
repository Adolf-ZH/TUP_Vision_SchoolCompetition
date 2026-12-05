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

// 命令行程序负责读取图片、调用检测器、保存结果；实际识别算法在 detector.cpp。
namespace fs = std::filesystem;
namespace {
struct Options {
    // 所有相对路径都相对于运行程序时的当前工作目录。
    fs::path input;
    fs::path output = "result";
    fs::path config;
    fs::path video;
    double radius = -1;
    bool show = false;
    bool debug = false; // 兼容旧用法：额外保存未编号的调试图片
};
void usage() {
    cout << "Green 17mm pellet counter (C++ / OpenCV)\n"
            "Usage: pellet_counter --input IMAGE_OR_DIRECTORY [options]\n"
            "  --output DIR      Output folder (default: result)\n"
            "  --config FILE     YAML detector configuration\n"
            "  --radius PIXELS   Override the small-ball radius; 0 = automatic\n"
            "  --debug           Also save legacy mask and distance filenames\n"
            "  --show            Show images; any key = next, Esc = close "
            "preview\n"
            "  --video FILE.avi  Save a 1280x720 MJPEG demonstration\n"
            "  --help            Show this message\n";
}
// 逐个读取命令行参数。--show、--debug 是开关；其余选项需要下一个参数作为值。
// 输入和半径的基本检查放在这里，配置范围的检查由 Config::validate 完成。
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
    // 扩展名大小写不敏感，例如 .JPG 和 .jpg 都可被目录扫描发现。
    string e = p.extension().string();
    for (char &letter : e) {
        letter = static_cast<char>(std::tolower(static_cast<unsigned char>(letter)));
    }
    return e == ".jpg" || e == ".jpeg" || e == ".png" || e == ".bmp" || e == ".tif" ||
           e == ".tiff" || e == ".webp";
}
string csv(const string &s) {
    // CSV 字段整体加引号，并把字段内部的引号写成两个引号。
    // 这样含逗号或引号的文件路径仍能被表格软件正确读入。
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
    // 保持原图宽高比，将它放进固定大小的演示视频画布。
    Mat frame(720, 1280, CV_8UC3, Scalar(25, 25, 25)), resized;
    const double scale = std::min(1240. / im.cols, 650. / im.rows);
    resize(im, resized, {}, scale, scale, INTER_AREA);
    resized.copyTo(frame(Rect((1280 - resized.cols) / 2, 50, resized.cols, resized.rows)));
    putText(frame, title, {20, 30}, FONT_HERSHEY_SIMPLEX, 0.7, {255, 255, 255}, 1, LINE_AA);
    return frame;
}
// 把每个球的位置和判定依据保存下来，便于对照原图检查。
// JSON 中的坐标和半径均基于输入原图；框在图像边缘处会被裁剪。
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

// 每一步都采用编号文件名，按文件名排序即可看到处理顺序。
// 黑白 PNG 保留掩膜原值；距离图着色后更方便肉眼观察局部峰。
void saveSteps(const fs::path &folder, const string &prefix, const Mat &input,
               const pellet::Result &result) {
    save(folder / (prefix + "_00_input.jpg"), input);
    save(folder / (prefix + "_01_hsv_mask.png"), result.hsv_mask);
    save(folder / (prefix + "_02_bgr_mask.png"), result.color_mask);
    save(folder / (prefix + "_03_clean_mask.png"), result.mask);

    Mat distance_image;
    normalize(result.distance, distance_image, 0, 255, NORM_MINMAX, CV_8U);
    applyColorMap(distance_image, distance_image, COLORMAP_TURBO);
    save(folder / (prefix + "_04_distance.png"), distance_image);

    save(folder / (prefix + "_05_distance_peaks.jpg"), result.peak_view);
    save(folder / (prefix + "_06_reliable_seeds.jpg"), result.seed_view);
    save(folder / (prefix + "_07_neighbor_completion.jpg"), result.neighbor_view);
    save(folder / (prefix + "_08_hough_completion.jpg"), result.hough_view);
    save(folder / (prefix + "_09_occlusion_completion.jpg"), result.covered_view);
    save(folder / (prefix + "_10_final.jpg"), result.annotated);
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
        // 固定处理顺序，使 CSV 和视频中各张图片的顺序可重复。
        std::sort(inputs.begin(), inputs.end());
        if (inputs.empty()) {
            throw runtime_error("No images found");
        }
        fs::create_directories(options.output);
        ofstream summary(options.output / "counts.csv");
        if (!summary) {
            throw runtime_error("Cannot create counts.csv");
        }
        // CSV 先写表头；每张图无论成功或失败都会写入一行。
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
                saveSteps(options.output, prefix, image, result);
                // 保留原来的最终图片文件名，方便旧脚本继续读取。
                save(options.output / (prefix + "_annotated.jpg"), result.annotated);
                writeDetails(options.output / (prefix + "_detections.json"), input, result);
                if (options.debug) {
                    // 兼容过去 --debug 的输出命名；编号的步骤图总会保存。
                    save(options.output / (prefix + "_mask.png"), result.mask);
                    Mat distance;
                    normalize(result.distance, distance, 0, 255, NORM_MINMAX, CV_8U);
                    applyColorMap(distance, distance, COLORMAP_TURBO);
                    save(options.output / (prefix + "_distance.png"), distance);
                }
                if (video.isOpened()) {
                    // 每张图展示 1 秒原图和 3 秒最终结果，视频为 10 FPS。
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
                // 一张图片失败不影响目录中其余图片的处理。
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
