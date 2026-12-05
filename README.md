# Green Pellet Counter｜绿色小弹丸检测

基于 C++17、OpenCV 和 CMake 的图像检测示例。输入单张图片或图片目录，输出绿色小球的拟合圆、边界框、计数和逐目标 JSON。算法不使用神经网络或在线服务；默认参数面向浅绿色、尺寸相近的球体，换相机或光照后需要重新调参。

本仓库公开的是算法与合成测试，**不附带赛事题面、赛事示例图片或实测准确率数据**。项目开发过程使用了 Codex AI 辅助。请勿把本项目的输出视为比赛官方真值。

## 环境与构建

需要 C++17 编译器、CMake 3.16+、OpenCV 4.5+（`core`、`imgproc`、`imgcodecs`、`highgui`、`videoio`）。在 Ubuntu 上可安装 `build-essential cmake libopencv-dev`。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

也提供 Ubuntu 24.04 的 `Dockerfile`。容器入口为 `pellet_counter`；运行时把自己的图片目录挂载进容器，例如：

```bash
docker build -t green-pellet-counter .
docker run --rm -v "$PWD/my-images:/data:ro" -v "$PWD/result:/output" \
  green-pellet-counter --input /data --config config/default.yaml --output /output
```

Docker 镜像会在构建时运行合成测试；具体镜像构建仍需在自己的环境验证。

## 使用

```bash
./build/pellet_counter --input photo.jpg --config config/default.yaml --output result
./build/pellet_counter --input my-images --output result --debug
./build/pellet_counter --input photo.jpg --radius 24 --output result --show
bash tools/run_demo.sh my-images result
```

`--input` 接受单张图片或目录；目录模式只扫描当前层，支持 JPG、PNG、BMP、TIFF、WebP。`--output` 默认为 `result`。`--config` 读取 OpenCV YAML 配置，省略时使用代码中的同一组默认值。`--radius` 为小球在**原图中的像素半径**，0 表示自动估计；它不是毫米值。每一步处理图默认都会保存；`--debug` 额外保存兼容旧版文件名的掩膜和距离图。`--show` 打开预览窗口，按任意键查看下一张，Esc 关闭预览。`--video FILE.avi` 生成 MJPEG 演示视频，需有相应的 OpenCV 视频编码支持。

无桌面环境下不要启用 `--show`。建议把输入与输出放在不同目录，避免将上次生成的标注图再次当作输入。

输出文件：

| 文件 | 内容 |
|---|---|
| `counts.csv` | 每张图的计数、估计半径、密集标志、耗时和处理状态 |
| `*_00_input.jpg` | 输入图片副本，便于与后续步骤比较 |
| `*_01_hsv_mask.png` | HSV 阈值后的初始绿色区域 |
| `*_02_bgr_mask.png` | 增加 G-R、G-B 检查后的绿色区域 |
| `*_03_clean_mask.png` | 闭运算和中值滤波后的掩膜 |
| `*_04_distance.png` | 距离变换的伪彩色可视化 |
| `*_05_distance_peaks.jpg` | 通过初步筛选的距离峰候选 |
| `*_06_reliable_seeds.jpg` | 用于确定目标尺度的可靠种子 |
| `*_07_neighbor_completion.jpg` | 邻域补全后的候选 |
| `*_08_hough_completion.jpg` | 霍夫圆补全后的候选 |
| `*_09_occlusion_completion.jpg` | 可见弧补全后的候选；非密集图与上一步相同 |
| `*_10_final.jpg` | 最终框、拟合圆、编号和数量 |
| `*_annotated.jpg` | 与第 10 步相同，保留旧版文件名 |
| `*_detections.json` | 球心、半径、边界框、圆周支持率和候选来源 |
| `*_mask.png`、`*_distance.png` | `--debug` 时额外保存的旧版调试文件名 |
| 指定的 AVI 文件 | `--video` 时生成的输入与检测结果演示 |

批处理时单张图片解码或写入失败会记录在 CSV 中，并继续处理其他图片；最终退出码为 1。参数或整体初始化错误返回 2，成功返回 0。

## 算法流程

1. **绿色分割。** 将 BGR 图像转换为 HSV，按色调、饱和度、亮度阈值选取绿色。再检查原始 BGR 中 G 通道分别比 R、B 高多少，以排除偏青或背景区域。椭圆核闭运算填小孔，中值滤波去散点，得到二值掩膜。阈值是经验参数，不代表物体语义。
2. **距离峰候选。** 对掩膜做欧氏距离变换，并轻微高斯平滑。局部峰值近似可见绿色区域的内接圆中心。对每个峰沿 72 个方向从中心向外寻找掩膜边界；边界落在预计半径附近的方向占比称为“圆周支持率”。保留满足阈值与局部轮廓条件的峰，并按中心距离去重。
3. **自动尺度。** 从圆周支持率较高的候选中寻找相近半径数量最多的一组，以其代表半径作为小球像素尺度。随后用 `min_radius_ratio` 和 `max_radius_ratio` 排除明显过大或过小的候选。若画面没有可靠种子，自动模式可能无法给出尺度；此时可在固定拍摄条件下标定并指定 `--radius`。
4. **接触球补全。** 对支持率稍低、但尺寸合理的距离峰，只在其靠近至少两个已确认小球且中心区域颜色合理时补入。颜色检查计算中心圆盘内绿色覆盖率、饱和度中位数和亮度标准差。这里的邻居仅取第一轮确认的目标，避免补入的候选互相“证明”。
5. **霍夫圆补全。** 分别在灰度图和模糊后的绿色掩膜上做受半径范围限制的霍夫圆检测。灰度边缘有助于区分接触球，掩膜边缘补足灰度反差较弱的球。候选必须通过去重、颜色、局部形状和圆周支持率检查；密集场景或可靠邻居较多时采用较宽松的支持率门槛。
6. **局部可见弧补全。** 当霍夫圆估算的画面占有率达到密集阈值时，对掩膜轮廓尝试最小外接圆。只接受半径接近目标尺度、面积覆盖率和可见弧长处于限定范围、且没有与已保留目标重叠的候选。它针对部分遮挡，可能在复杂纹理中增加误检。
7. **结果输出。** 按球心位置排序并绘制框、圆和编号。JSON 中的框与圆均是几何拟合结果，不是逐像素实例分割；`boundary_support` 是启发式几何指标，不是概率或置信度。

检测实现见 `src/detector.cpp`，公开接口见 `include/pellet/detector.hpp`，命令行和文件输出见 `src/main.cpp`。内置合成测试位于 `tests/detector_tests.cpp`，覆盖空场景、颜色干扰、大小干扰、接触球、方形干扰、缩放、手动半径和无效输入，并逐个核对检测中心。合成测试不能替代不同相机、曝光和场景上的人工标注评估。

## 配置参数

`config/default.yaml` 使用 OpenCV YAML 格式。阈值调整应以自己拥有使用权的图片及人工标注为依据。

| 参数 | 作用 |
|---|---|
| `hue_min`, `hue_max` | HSV 色调范围，OpenCV H 为 0–179 |
| `saturation_min`, `value_min` | 排除低饱和或暗区域 |
| `green_red_min`, `green_blue_min` | G 通道对 R、B 的最小优势 |
| `radius` | 小球像素半径，0 为自动估计 |
| `min_radius_fraction` | 距离峰最小半径相对图像长边的比例 |
| `seed_support`, `relaxed_support` | 可靠种子与邻域候选的最低圆周支持率 |
| `min_radius_ratio`, `max_radius_ratio` | 相对估计半径的筛选范围 |
| `hough_votes` | 霍夫圆投票阈值；降低通常增加候选和耗时 |
| `dense_occupancy`, `dense_support` | 密集场景判据及其支持率门槛 |
| `color_fraction` | 中心区域最低绿色覆盖率 |
| `max_saturation`, `max_value_stddev` | 补全候选的颜色和亮度纹理上限 |

当目标特别小、强透视、严重遮挡、背景同色或照明不稳定时，固定阈值和单一半径可能失效。仅凭一张没有尺度参照的图，无法根据像素半径判断物理尺寸是否为 17 mm。请在目标环境中采集带标注的数据，分别统计漏检、误检和运行时间。

## 开源与材料来源

代码以 [MIT License](LICENSE) 发布。原先开发使用的赛事题面与从题面提取的图片不在 Git 跟踪的源码中；本许可证只覆盖本仓库代码和文档，不授予任何第三方素材的再分发权。当前本地 `result/` 包含赛事示例的检测结果，已被 Git 忽略；公开发布时请只提交 Git 跟踪的源码文件，不要强制添加 `result/`。
