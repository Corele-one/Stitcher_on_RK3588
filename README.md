# 图像拼接系统（基于论文《图像处理算法的研究与嵌入式系统实现》）

## 项目简介
本项目实现了论文《图像处理算法的研究与嵌入式系统实现》中提出的图像拼接方案，并形成一套可运行的桌面工具链。

核心目标是：对同一场景的重叠图像进行配准、变换与融合，得到高分辨率拼接图像，并支持黑边裁剪、投影/融合参数调优与界面化操作。

## 项目结构
- `Stitch_detailed.py`：基于 OpenCV `stitching` 模块的核心流程（特征提取、匹配、RANSAC 过滤、几何变换、曝光补偿、缝线搜索、融合、可选黑边裁剪）。
- `stitch_gui.py`：Tkinter 图形界面，封装了拼接参数选择与执行入口。
- `main.py`：启动脚本（顺序启动启动屏 + 摄像头采集GUI + 拼接GUI）。
- `splash_screen.py`：启动页界面。
- `camera_gui.py`：双摄像头预览与采集界面（用于嵌入式采图流程）。
- `camera_key.2.py`：轻量版摄像头抓图/采图脚本（备选实现）。
- `test/`：测试用输入图像样例文件夹。

## 核心算法流程
- 特征点提取：支持 ORB/SIFT（按环境退化到可用算法）。
- 特征匹配：支持暴力匹配或近似最近邻策略（BF/FLANN 风格），并结合匹配置信度筛选。
- 相机参数估计：支持 Homography / Affine 变换模型。
- 图像配准与重投影：支持 `spherical/plane/cylindrical/...` 等 warp 类型。
- 曝光补偿与缝线优化：减少拼接亮度差异与重叠区域瑕疵。
- 融合：支持 multiband/feather/no 融合策略。
- 黑边裁剪：提供 `crop_black`，基于二值化+最大轮廓+迭代腐蚀提取有效区域，去除拼接后的黑边。
- 结果输出：默认生成 `result.jpg`（可通过参数指定输出名）。

## 环境与依赖
- Python 3.8+
- OpenCV
- NumPy
- imutils
- Pillow（摄像头 GUI 预览缩略图）
- Tkinter（Python标准库）

安装依赖示例：
```bash
pip install opencv-python numpy imutils pillow
```

> 建议在虚拟环境中安装依赖，避免影响系统 Python 环境。

## 使用方法

### 1. 命令行拼接
```bash
python Stitch_detailed.py image1.jpg image2.jpg [image3.jpg ...] --output result.jpg
```

常用参数（示例）：
```bash
python Stitch_detailed.py image1.jpg image2.jpg --features orb --warp cylindrical --blend multiband --expos_comp gain_blocks --work_megapix 0.6 --seam_megapix 0.1
```

说明：
- `--features`：特征提取方法（默认可用的第一项）。
- `--matcher`：配准模型，可选 `homography` / `affine`（默认 homography）。
- `--warp`：重投影方式，常用 `spherical`、`plane`、`cylindrical`。
- `--blend`：融合方式，`multiband`、`feather` 或 `no`。
- `--work_megapix`：特征提取分辨率控制（Mpx）。
- `--no_crop_black`：禁用黑边裁剪（默认开启裁剪）。

### 2. 图形界面运行
```bash
python main.py
```
启动后可通过界面完成：
- 选择输入图像列表（支持多张）
- 选择特征、warp、融合、曝光补偿等参数
- 启动拼接并显示状态
- 查看执行结果输出

### 3. 摄像头采图（嵌入式场景）
运行 `camera_gui.py` 或项目内流程中的摄像头模块，采集重叠图像后再送入 `Stitch_detailed.py` 拼接。

## 与论文一致点
- 论文中的主要步骤在代码中均有对应模块：特征提取、匹配、单应性/仿射估计、拼接、无缝融合。
- 针对论文提到的边缘黑边问题实现了 `crop_black` 去黑边策略，并作为可选项暴露给 GUI 与 CLI。
- 结合嵌入式部署方向，对界面层与多摄像头采集链路进行了模块化封装，便于后续在 RK3588 平台迁移。

## 注意事项
- 本仓库刻意不提交论文原文（`*.docx`），请在上传前确认 `.gitignore` 已生效。
- `Stitch_detailed.py` 默认包含较多 OpenCV 高级参数，建议先用默认参数跑通，再逐步调参。
- `SURF` 依赖 `opencv-contrib` 扩展，不同环境可用性不一；脚本已做兼容处理。

## 当前边界与计划
- 论文中提出了 GPU/NPU 加速的研究方向，本地版本以 CPU/GPU 可选参数接口为主，CUDA 路径和加速细分仍可继续扩展。
- 当前版本重点在算法可复现性与桌面交互链路打通，后续可继续补充：
  - 嵌入式端编译与跨平台发布
  - 批量拼接与日志/性能指标模块
  - 更稳定的自动采集 + 自动拼接闭环
