"""
图像拼接程序

这个模块提供了一个命令行接口来执行图像拼接操作。
支持多种特征检测方法、混合模式和其他参数设置。
"""

from __future__ import print_function

import cv2 as cv
import numpy as np
import imutils
import sys
import argparse
import os
import time
import math
from tkinter import messagebox
from collections import OrderedDict


EXPOS_COMP_CHOICES = OrderedDict()
EXPOS_COMP_CHOICES['gain_blocks'] = cv.detail.ExposureCompensator_GAIN_BLOCKS
EXPOS_COMP_CHOICES['gain'] = cv.detail.ExposureCompensator_GAIN
EXPOS_COMP_CHOICES['channel'] = cv.detail.ExposureCompensator_CHANNELS
EXPOS_COMP_CHOICES['channel_blocks'] = cv.detail.ExposureCompensator_CHANNELS_BLOCKS
EXPOS_COMP_CHOICES['no'] = cv.detail.ExposureCompensator_NO

BA_COST_CHOICES = OrderedDict()
BA_COST_CHOICES['ray'] = cv.detail_BundleAdjusterRay
# 射线调整器：最小化特征点光线夹角（Δ=Σarccos(P_iX_j·P_kX_j)），适合360°全景
BA_COST_CHOICES['reproj'] = cv.detail_BundleAdjusterReproj 
# 重投影优化：最小化||x_ij - π(P_iX_j)||²，优化焦距/主点/畸变等参数（默认）
BA_COST_CHOICES['affine'] = cv.detail_BundleAdjusterAffinePartial  
# 仿射优化：仅优化焦距(f)和位移(t)，保持主点(u0,v0)不变
BA_COST_CHOICES['no'] = cv.detail_NoBundleAdjuster         
# 跳过优化：使用初始估计参数直接拼接（快速但精度低）

# 支持多种特征检测方法
FEATURES_FIND_CHOICES = OrderedDict()
try:
    # 尝试创建 SURF 检测器实例
    # 因专利问题，SURF 在 OpenCV 4.x 中已移至 opencv_contrib/xfeatures2d 模块
    # 需安装 opencv-contrib-python 包方可使用
    cv.xfeatures2d_SURF.create()  # 通过实际调用验证 SURF 的可用性
    
    # 若创建成功，将 SURF 加入可选特征检测方法
    FEATURES_FIND_CHOICES['surf'] = cv.xfeatures2d_SURF.create
except (AttributeError, cv.error) as e:
    # 捕获两种异常：
    # 1. AttributeError: 表示当前 OpenCV 版本没有 xfeatures2d 模块
    # 2. cv.error: 表示模块存在但创建对象失败（如缺少依赖库）
    print("SURF not available")

# ORB 作为默认选项
FEATURES_FIND_CHOICES['orb'] = cv.ORB.create

try:
    # 尝试添加 SIFT 特征检测器
    # SIFT 受专利保护，新版本 OpenCV 需使用 cv.SIFT_create() 替代
    FEATURES_FIND_CHOICES['sift'] = cv.SIFT_create
except AttributeError:
    # 当 OpenCV 未包含 SIFT 模块时抛出 AttributeError
    print("SIFT not available")

try:
    # 尝试添加 BRISK 特征检测器
    # 适用于快速二进制特征检测
    FEATURES_FIND_CHOICES['brisk'] = cv.BRISK_create
except AttributeError:
    # OpenCV 版本不兼容时抛出异常
    print("BRISK not available")

try:
    # 尝试添加 AKAZE 特征检测器
    # 基于非线性尺度空间的特征检测算法
    FEATURES_FIND_CHOICES['akaze'] = cv.AKAZE_create
except AttributeError:
    # OpenCV 版本低于 3.0 时可能不可用
    print("AKAZE not available")

# 定义接缝查找方法的有序字典，用于存储不同的接缝查找算法
SEAM_FIND_CHOICES = OrderedDict()
# 1. 基于图割的颜色接缝查找
SEAM_FIND_CHOICES['gc_color'] = cv.detail_GraphCutSeamFinder('COST_COLOR')
# 2. 基于图割的颜色+梯度接缝查找
SEAM_FIND_CHOICES['gc_colorgrad'] = cv.detail_GraphCutSeamFinder('COST_COLOR_GRAD')
# 3. 动态规划颜色接缝查找
SEAM_FIND_CHOICES['dp_color'] = cv.detail.DpSeamFinder('COLOR')
# 4. 动态规划颜色+梯度接缝查找
SEAM_FIND_CHOICES['dp_colorgrad'] = cv.detail.DpSeamFinder('COLOR_GRAD')
# 5. Voronoi 图接缝查找
SEAM_FIND_CHOICES['voronoi'] = cv.detail.SeamFinder_createDefault(cv.detail.SeamFinder_VORONOI_SEAM)
# 6. 无接缝查找
SEAM_FIND_CHOICES['no'] = cv.detail.SeamFinder_createDefault(cv.detail.SeamFinder_NO)

   
# 定义图像变换估计器的有序字典
ESTIMATOR_CHOICES = OrderedDict()
# 基于单应性矩阵的变换估计器，适用于透视变换
ESTIMATOR_CHOICES['homography'] = cv.detail_HomographyBasedEstimator
# 基于仿射变换的估计器，适用于平面场景
ESTIMATOR_CHOICES['affine'] = cv.detail.AffineBasedEstimator

WARP_CHOICES = (
    # 基础投影类型
    'spherical',     # 球面投影：适合360度全景图
    'plane',         # 平面投影：适合小范围拼接
    'affine',        # 仿射变换：保持平行关系
    'cylindrical',   # 圆柱投影：适合水平全景
    
    # 特殊投影类型
    'fisheye',       # 鱼眼投影：处理超广角镜头
    'stereographic', # 立体投影：保持圆形映射为圆形
    
    # 压缩平面变体
    'compressedPlaneA2B1',         # 压缩平面(A=2,B=1)
    'compressedPlaneA1.5B1',       # 压缩平面(A=1.5,B=1)
    'compressedPlanePortraitA2B1', # 纵向压缩平面(A=2,B=1)
    'compressedPlanePortraitA1.5B1', # 纵向压缩平面(A=1.5,B=1)
    
    # Panini投影变体
    'paniniA2B1',          # Panini投影(A=2,B=1)
    'paniniA1.5B1',        # Panini投影(A=1.5,B=1)
    'paniniPortraitA2B1',  # 纵向Panini投影(A=2,B=1)
    'paniniPortraitA1.5B1',# 纵向Panini投影(A=1.5,B=1)
    
    # 地图投影
    'mercator',            # 墨卡托投影：常用于地图
    'transverseMercator'   # 横向墨卡托投影
)

# 波形校正选项字典
WAVE_CORRECT_CHOICES = OrderedDict()
WAVE_CORRECT_CHOICES['horiz'] = cv.detail.WAVE_CORRECT_HORIZ  
# 水平方向校正
WAVE_CORRECT_CHOICES['no'] = None                             
# 不进行校正
WAVE_CORRECT_CHOICES['vert'] = cv.detail.WAVE_CORRECT_VERT   
# 垂直方向校正

BLEND_CHOICES = ('multiband', 'feather', 'no',)
# multiband多频段混合
# feather羽毛混合
# no不混合

parser = argparse.ArgumentParser(
    prog="stitching_detailed.py", 
    description="Rotation model images stitcher"
)

# 必需参数：输入图像
parser.add_argument(
    'img_names', nargs='+',  # '+' 表示至少需要一个图像文件
    help="Files to stitch", 
    type=str
)

# 可选参数示例
# parser.add_argument(
#     '--try_cuda',            # 参数名
#     action='store',          # 存储方式
#     default=False,           # 默认值
#     help="Try to use CUDA...",  # 帮助信息
#     type=bool               # 参数类型
# )

parser.add_argument(
    '--try_cuda',            # 是否尝试使用CUDA加速
    action='store',          
    default=False,           # 默认不使用CUDA
    help="Try to use CUDA...", 
    type=bool              
)

parser.add_argument(
    '--work_megapix',        # 图像配准阶段的分辨率
    action='store',          
    default=0.6,            # 默认0.6百万像素
    help="Resolution for image registration step. The default is 0.6 Mpx",
    type=float
)

parser.add_argument(
    '--features',            # 特征检测算法选择
    action='store',          # 可选:SURF/SIFT/ORB/BRISK/AKAZE
    default=list(FEATURES_FIND_CHOICES.keys())[0],  # 默认使用第一个可用的特征检测器
    help="Type of features used for images matching",
    choices=FEATURES_FIND_CHOICES.keys()
)

parser.add_argument(
    '--matcher',             # 特征匹配算法
    action='store',          
    default='homography',    # 默认使用单应性矩阵匹配
    help="Matcher type: homography(透视变换) or affine(仿射变换)",
    choices=('homography', 'affine')
)

parser.add_argument(
    '--estimator',           # 变换矩阵估计器类型
    action='store',          
    default=list(ESTIMATOR_CHOICES.keys())[0],  # 默认使用第一个估计器
    help="Transform estimator type",
    choices=ESTIMATOR_CHOICES.keys()
)

parser.add_argument(
    '--match_conf',          # 特征匹配置信度阈值
    action='store',          # ORB默认0.3,其他特征默认0.65
    help="Feature matching confidence threshold",
    type=float
)

# 配置全景图匹配置信度阈值
parser.add_argument(
    '--conf_thresh', 
    action='store', 
    default=1.0,    # 默认阈值为1.0
    help="判断两张图像是否属于同一全景图的置信度阈值",
    type=float, 
    dest='conf_thresh'
)

# 配置光束法平差(Bundle Adjustment)的代价函数类型
parser.add_argument(
    '--ba',  # ba: bundle adjustment
    action='store',
    default=list(BA_COST_CHOICES.keys())[0],  # 默认使用第一个可用的优化方法
    help="选择光束法平差的代价函数类型",
    choices=BA_COST_CHOICES.keys(),  # 可选项在BA_COST_CHOICES中定义
    type=str,
    dest='ba'
)

# 配置光束法平差的优化参数掩码
parser.add_argument(
    '--ba_refine_mask',
    action='store',
    default='xxxxx',  # 默认掩码，全部参数都优化
    help="设置光束法平差的优化参数掩码，格式为5位字符串：\n"
         "x: 优化该参数\n"
         "_: 保持参数不变\n"
         "五个位置分别对应：\n"
         "<焦距><倾斜><主点x><纵横比><主点y>",
    type=str,
    dest='ba_refine_mask'
)

parser.add_argument(
    '--wave_correct',        # 波形校正类型
    action='store',          # horiz:水平校正/vert:垂直校正/no:不校正
    default=list(WAVE_CORRECT_CHOICES.keys())[0],
    help="Wave correction type",
    choices=WAVE_CORRECT_CHOICES.keys()
)

# 配置输出图像的分辨率
parser.add_argument(
    '--save_graph', action='store', default=None,#保存匹配图的文件名
    help="Save matches graph represented in DOT language to <file_name> file.",
    type=str, dest='save_graph'
)

# 配置图像的变换类型
parser.add_argument(
    '--warp', action='store', default=WARP_CHOICES[0],
    help="Warp surface type. The default is '%s'." % WARP_CHOICES[0],
    choices=WARP_CHOICES,
    type=str, dest='warp'
)
# 配置图像的曝光补偿方法
parser.add_argument(
    '--seam_megapix', action='store', default=0.1,
    # 分辨率，单位Mpx，默认0.1
    help="Resolution for seam estimation step. The default is 0.1 Mpx.",
    type=float, dest='seam_megapix'
)

parser.add_argument(
    '--seam',               # 接缝查找方法
    action='store',         # 可选:gc_color/gc_colorgrad/dp_color/dp_colorgrad/voronoi
    default=list(SEAM_FIND_CHOICES.keys())[0],
    help="Seam estimation method",
    choices=SEAM_FIND_CHOICES.keys()
)

parser.add_argument(
    '--compose_megapix', action='store', default=-1,
    help="Resolution for compositing step. Use -1 for original resolution. The default is -1",
    type=float, dest='compose_megapix'
)
parser.add_argument(
    '--expos_comp', action='store', default=list(EXPOS_COMP_CHOICES.keys())[0],
    help="Exposure compensation method. The default is '%s'." % list(EXPOS_COMP_CHOICES.keys())[0],
    choices=EXPOS_COMP_CHOICES.keys(),
    type=str, dest='expos_comp'
)
parser.add_argument(
    '--expos_comp_nr_feeds', action='store', default=1,
    help="Number of exposure compensation feed.",
    type=np.int32, dest='expos_comp_nr_feeds'
)
parser.add_argument(
    '--expos_comp_nr_filtering', action='store', default=2,
    help="Number of filtering iterations of the exposure compensation gains.",
    type=float, dest='expos_comp_nr_filtering'
)
parser.add_argument(
    '--expos_comp_block_size', action='store', default=32,
    help="BLock size in pixels used by the exposure compensator. The default is 32.",
    type=np.int32, dest='expos_comp_block_size'
)
parser.add_argument(
    '--blend',              # 图像混合方式
    action='store',         # multiband:多频段/feather:羽化/no:不混合
    default=BLEND_CHOICES[0],
    help="Image blending method",
    choices=BLEND_CHOICES
)

parser.add_argument(
    '--blend_strength',     # 混合强度
    action='store',         # 范围[0,100]
    default=5,             # 默认强度5
    help="Blending strength",
    type=np.int32
)

parser.add_argument(
    '--output',            # 输出文件名
    action='store',        
    default='result.jpg',  # 默认输出为result.jpg
    help="Output file name",
    type=str
)

# 时间序列相关参数
parser.add_argument(
    '--timelapse',         # 是否生成时间序列
    action='store',        # as_is:原始尺寸/crop:裁剪/None:不生成
    default=None,
    help="Create timelapse from images"
)

parser.add_argument(
    '--rangewidth',        # 特征匹配搜索范围
    action='store',        # -1表示全局匹配
    default=-1,
    help="Range width for feature matching",
    type=int
)

# 新增去黑边参数（正确写法）
parser.add_argument(
    '--no_crop_black', 
    action='store_false', 
    dest='crop_black',
    help="Disable black border cropping (default: enabled)"
)
parser.set_defaults(crop_black=True)  # 设置默认值为True

__doc__ += '\n' + parser.format_help()


def get_matcher(args):
    # 获取是否使用CUDA加速的参数
    try_cuda = args.try_cuda
    
    # 获取匹配器类型参数（'homography'或'affine'）
    matcher_type = args.matcher
    
    # 如果未指定匹配置信度阈值
    if args.match_conf is None:
        # 如果使用ORB特征检测器，默认置信度为0.3
        if args.features == 'orb':
            match_conf = 0.3
        # 其他特征检测器默认置信度为0.65
        else:
            match_conf = 0.65
    # 如果指定了匹配置信度阈值，则使用指定值
    else:
        match_conf = args.match_conf
    
    # 获取特征匹配的搜索范围参数
    range_width = args.rangewidth
    
    # 根据匹配器类型和搜索范围创建不同的匹配器
    if matcher_type == "affine":
        # 创建仿射变换的最佳2近邻匹配器
        matcher = cv.detail_AffineBestOf2NearestMatcher(False, try_cuda, match_conf)
    elif range_width == -1:
        # 创建全局搜索的最佳2近邻匹配器
        matcher = cv.detail_BestOf2NearestMatcher(try_cuda, match_conf)
    else:
        # 创建限定搜索范围的最佳2近邻匹配器
        matcher = cv.detail_BestOf2NearestRangeMatcher(range_width, try_cuda, match_conf)
    
    # 返回创建的匹配器对象
    return matcher


def get_compensator(args):
    # 从参数中获取曝光补偿类型
    expos_comp_type = EXPOS_COMP_CHOICES[args.expos_comp]
    
    # 获取曝光补偿的feed次数参数
    expos_comp_nr_feeds = args.expos_comp_nr_feeds
    
    # 获取曝光补偿的块大小参数
    expos_comp_block_size = args.expos_comp_block_size
    
    # 根据不同的曝光补偿类型创建相应的补偿器
    if expos_comp_type == cv.detail.ExposureCompensator_CHANNELS:
        # 创建通道独立补偿器
        compensator = cv.detail_ChannelsCompensator(expos_comp_nr_feeds)
    elif expos_comp_type == cv.detail.ExposureCompensator_CHANNELS_BLOCKS:
        # 创建通道分块补偿器
        compensator = cv.detail_BlocksChannelsCompensator(
            expos_comp_block_size, expos_comp_block_size,
            expos_comp_nr_feeds
        )
    else:
        # 创建默认的曝光补偿器
        compensator = cv.detail.ExposureCompensator_createDefault(expos_comp_type)
    
    # 返回创建的补偿器对象
    return compensator


def crop_black(img):
    # 转换为8位无符号整型
    if img.dtype != np.uint8:
        img = cv.convertScaleAbs(img)
    
    # 为图像添加黑色边框（保持原始数据类型）
    img_with_border = cv.copyMakeBorder(img, 2, 2, 2, 2, cv.BORDER_CONSTANT, value=(0, 0, 0))
    
    # 将添加边框后的图像转换为灰度图
    gray = cv.cvtColor(img_with_border, cv.COLOR_BGR2GRAY)
    # 对灰度图进行阈值处理，将像素值大于 0 的设为 255，小于等于 0 的设为 0
    _, thresh = cv.threshold(gray, 0, 255, cv.THRESH_BINARY)
        
    # 在阈值图像中找到所有外部轮廓，然后找到*最大*的轮廓，这将是拼接图像的轮廓/轮廓线
    cnts = cv.findContours(thresh.copy(), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    c = max(cnts, key=cv.contourArea)

    # 分配内存用于掩膜，该掩膜将包含拼接图像区域的矩形边界框
    mask = np.zeros(thresh.shape, dtype="uint8")
    (x, y, w, h) = cv.boundingRect(c)
    cv.rectangle(mask, (x, y), (x + w, y + h), 255, -1)

    # 创建两个掩膜的副本
    minRect = mask.copy()
    sub = mask.copy()

    # 不断循环，直到减法图像中没有非零像素
    while cv.countNonZero(sub) > 0:
        minRect = cv.erode(minRect, None)
        sub = cv.subtract(minRect, thresh)

    # 在最小矩形掩膜中找到轮廓，然后提取边界框坐标
    cnts = cv.findContours(minRect.copy(), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    c = max(cnts, key=cv.contourArea)
    (x, y, w, h) = cv.boundingRect(c)

    # 使用边界框坐标提取最终的拼接图像
    img = img[y:y + h, x:x + w]
    
    # 确保输出为8位格式
    return cv.convertScaleAbs(img)

def main():
    """
    主函数：实现图像拼接的完整流程
    步骤包括：参数解析、特征提取、特征匹配、相机参数估计、图像变形、接缝查找、曝光补偿和图像混合
    """
    # 1. 参数初始化
    args = parser.parse_args()  # 解析命令行参数
    img_names = args.img_names  # 获取输入图像文件名列表
    
    # 获取分辨率相关参数
    work_megapix = args.work_megapix      # 特征检测阶段的分辨率
    seam_megapix = args.seam_megapix      # 接缝查找阶段的分辨率
    compose_megapix = args.compose_megapix # 图像合成阶段的分辨率
    
    # 获取其他参数
    conf_thresh = args.conf_thresh         # 特征匹配置信度阈值
    ba_refine_mask = args.ba_refine_mask  # 光束法平差优化掩码
    wave_correct = WAVE_CORRECT_CHOICES[args.wave_correct]  # 波形校正类型
    
    # 2. 保存匹配图设置
    if args.save_graph is None:
        save_graph = False
    else:
        save_graph = True
        
    # 获取变换和混合参数
    warp_type = args.warp              # 投影变换类型
    blend_type = args.blend            # 混合方式
    blend_strength = args.blend_strength # 混合强度
    result_name = args.output          # 输出文件名

    # 3. 时间序列处理设置（可选）
    if args.timelapse is not None:
        timelapse = True
        if args.timelapse == "as_is":
            timelapse_type = cv.detail.Timelapser_AS_IS
        elif args.timelapse == "crop":
            timelapse_type = cv.detail.Timelapser_CROP
        else:
            print("Bad timelapse method")
            exit()
    else:
        timelapse = False

    # 4. 创建特征检测器
    finder = FEATURES_FIND_CHOICES[args.features]()
    
    # 5. 初始化图像处理变量
    seam_work_aspect = 1           # 接缝查找的工作尺度比例
    full_img_sizes = []           # 存储原始图像尺寸
    features = []                 # 存储特征点
    images = []                  # 存储图像
    is_work_scale_set = False    # 特征检测尺度是否已设置
    is_seam_scale_set = False    # 接缝查找尺度是否已设置
    is_compose_scale_set = False # 合成尺度是否已设置

    # 6. 图像预处理和特征提取
    for name in img_names:
        # 读取图像
        full_img = cv.imread(cv.samples.findFile(name))
        if full_img is None:
            print("Cannot read image ", name)
            exit()
            
        # 存储原始尺寸
        full_img_sizes.append((full_img.shape[1], full_img.shape[0]))

        # 调整图像大小用于特征检测
        if work_megapix < 0:
            img = full_img
            work_scale = 1
            is_work_scale_set = True
        else:
            if is_work_scale_set is False:
                work_scale = min(1.0, np.sqrt(work_megapix * 1e6 / 
                               (full_img.shape[0] * full_img.shape[1])))
                is_work_scale_set = True
            img = cv.resize(src=full_img, dsize=None, 
                          fx=work_scale, fy=work_scale, 
                          interpolation=cv.INTER_LINEAR_EXACT)

        # 设置接缝查找的尺度
        if is_seam_scale_set is False:
            seam_scale = min(1.0, np.sqrt(seam_megapix * 1e6 / 
                           (full_img.shape[0] * full_img.shape[1]))) \
                        if seam_megapix > 0 else 1.0
            seam_work_aspect = seam_scale / work_scale
            is_seam_scale_set = True

        # 提取特征点
        img_feat = cv.detail.computeImageFeatures2(finder, img)
        features.append(img_feat)
        
        # 调整图像大小用于接缝查找
        img = cv.resize(src=full_img, dsize=None, 
                       fx=seam_scale, fy=seam_scale, 
                       interpolation=cv.INTER_LINEAR_EXACT)
        images.append(img)

    # 7. 特征匹配
    matcher = get_matcher(args)
    p = matcher.apply2(features)
    matcher.collectGarbage()

    # 8. 保存匹配图（如果需要）
    if save_graph:
        with open(args.save_graph, 'w') as fh:
            fh.write(cv.detail.matchesGraphAsString(img_names, p, conf_thresh))

    # 9. 寻找最大连通分量
    indices = cv.detail.leaveBiggestComponent(features, p, conf_thresh)
    img_subset = []
    img_names_subset = []
    full_img_sizes_subset = []
    for i in range(len(indices)):
        img_names_subset.append(img_names[indices[i]])
        img_subset.append(images[indices[i]])
        full_img_sizes_subset.append(full_img_sizes[indices[i]])
    images = img_subset
    img_names = img_names_subset
    full_img_sizes = full_img_sizes_subset
    num_images = len(img_names)
    if num_images < 2:
        print("Need more images")
        exit()

    # 10. 估计相机参数
    estimator = ESTIMATOR_CHOICES[args.estimator]()
    b, cameras = estimator.apply(features, p, None)
    if not b:
        print("Homography estimation failed.")
        exit()
    for cam in cameras:
        cam.R = cam.R.astype(np.float32)

    # 11. 光束法平差优化
    adjuster = BA_COST_CHOICES[args.ba]()
    adjuster.setConfThresh(conf_thresh)
    refine_mask = np.zeros((3, 3), np.uint8)
    if ba_refine_mask[0] == 'x':
        refine_mask[0, 0] = 1
    if ba_refine_mask[1] == 'x':
        refine_mask[0, 1] = 1
    if ba_refine_mask[2] == 'x':
        refine_mask[0, 2] = 1
    if ba_refine_mask[3] == 'x':
        refine_mask[1, 1] = 1
    if ba_refine_mask[4] == 'x':
        refine_mask[1, 2] = 1
    adjuster.setRefinementMask(refine_mask)
    b, cameras = adjuster.apply(features, p, cameras)
    if not b:
        print("Camera parameters adjusting failed.")
        exit()
    focals = []
    for cam in cameras:
        focals.append(cam.focal)
    focals.sort()
    if len(focals) % 2 == 1:
        warped_image_scale = focals[len(focals) // 2]
    else:
        warped_image_scale = (focals[len(focals) // 2] + focals[len(focals) // 2 - 1]) / 2

    # 12. 波形校正
    if wave_correct is not None:
        rmats = []
        for cam in cameras:
            rmats.append(np.copy(cam.R))
        rmats = cv.detail.waveCorrect(rmats, wave_correct)
        for idx, cam in enumerate(cameras):
            cam.R = rmats[idx]

    # 13. 图像变形
    corners = []
    masks_warped = []
    images_warped = []
    sizes = []
    masks = []
    for i in range(0, num_images):
        um = cv.UMat(255 * np.ones((images[i].shape[0], images[i].shape[1]), np.uint8))
        masks.append(um)

    warper = cv.PyRotationWarper(warp_type, warped_image_scale * seam_work_aspect)  # warper could be nullptr?
    for idx in range(0, num_images):
        K = cameras[idx].K().astype(np.float32)
        swa = seam_work_aspect
        K[0, 0] *= swa
        K[0, 2] *= swa
        K[1, 1] *= swa
        K[1, 2] *= swa
        corner, image_wp = warper.warp(images[idx], K, cameras[idx].R, cv.INTER_LINEAR, cv.BORDER_REFLECT)
        corners.append(corner)
        sizes.append((image_wp.shape[1], image_wp.shape[0]))
        images_warped.append(image_wp)
        p, mask_wp = warper.warp(masks[idx], K, cameras[idx].R, cv.INTER_NEAREST, cv.BORDER_CONSTANT)
        masks_warped.append(mask_wp.get())

    images_warped_f = []
    for img in images_warped:
        imgf = img.astype(np.float32)
        images_warped_f.append(imgf)

    # 14. 曝光补偿
    compensator = get_compensator(args)
    compensator.feed(corners=corners, images=images_warped, masks=masks_warped)

    # 15. 接缝查找
    seam_finder = SEAM_FIND_CHOICES[args.seam]
    masks_warped = seam_finder.find(images_warped_f, corners, masks_warped)

    # 16. 图像混合
    compose_scale = 1
    corners = []
    sizes = []
    blender = None
    timelapser = None
    # https://github.com/opencv/opencv/blob/4.x/samples/cpp/stitching_detailed.cpp#L725 ?
    for idx, name in enumerate(img_names):
        full_img = cv.imread(name)
        if not is_compose_scale_set:
            if compose_megapix > 0:
                compose_scale = min(1.0, np.sqrt(compose_megapix * 1e6 / (full_img.shape[0] * full_img.shape[1])))
            is_compose_scale_set = True
            compose_work_aspect = compose_scale / work_scale
            warped_image_scale *= compose_work_aspect
            warper = cv.PyRotationWarper(warp_type, warped_image_scale)
            for i in range(0, len(img_names)):
                cameras[i].focal *= compose_work_aspect
                cameras[i].ppx *= compose_work_aspect
                cameras[i].ppy *= compose_work_aspect
                sz = (int(round(full_img_sizes[i][0] * compose_scale)),
                      int(round(full_img_sizes[i][1] * compose_scale)))
                K = cameras[i].K().astype(np.float32)
                roi = warper.warpRoi(sz, K, cameras[i].R)
                corners.append(roi[0:2])
                sizes.append(roi[2:4])
        if abs(compose_scale - 1) > 1e-1:
            img = cv.resize(src=full_img, dsize=None, fx=compose_scale, fy=compose_scale,
                            interpolation=cv.INTER_LINEAR_EXACT)
        else:
            img = full_img
        _img_size = (img.shape[1], img.shape[0])
        K = cameras[idx].K().astype(np.float32)
        corner, image_warped = warper.warp(img, K, cameras[idx].R, cv.INTER_LINEAR, cv.BORDER_REFLECT)
        mask = 255 * np.ones((img.shape[0], img.shape[1]), np.uint8)
        p, mask_warped = warper.warp(mask, K, cameras[idx].R, cv.INTER_NEAREST, cv.BORDER_CONSTANT)
        compensator.apply(idx, corners[idx], image_warped, mask_warped)
        image_warped_s = image_warped.astype(np.int16)
        dilated_mask = cv.dilate(masks_warped[idx], None)
        seam_mask = cv.resize(dilated_mask, (mask_warped.shape[1], mask_warped.shape[0]), 0, 0, cv.INTER_LINEAR_EXACT)
        mask_warped = cv.bitwise_and(seam_mask, mask_warped)
        if blender is None and not timelapse:
            blender = cv.detail.Blender_createDefault(cv.detail.Blender_NO)
            dst_sz = cv.detail.resultRoi(corners=corners, sizes=sizes)
            blend_width = np.sqrt(dst_sz[2] * dst_sz[3]) * blend_strength / 100
            if blend_width < 1:
                blender = cv.detail.Blender_createDefault(cv.detail.Blender_NO)
            elif blend_type == "multiband":
                blender = cv.detail_MultiBandBlender()
                blender.setNumBands((np.log(blend_width) / np.log(2.) - 1.).astype(np.int32))
            elif blend_type == "feather":
                blender = cv.detail_FeatherBlender()
                blender.setSharpness(1. / blend_width)
            blender.prepare(dst_sz)
        elif timelapser is None and timelapse:
            timelapser = cv.detail.Timelapser_createDefault(timelapse_type)
            timelapser.initialize(corners, sizes)
        if timelapse:
            ma_tones = np.ones((image_warped_s.shape[0], image_warped_s.shape[1]), np.uint8)
            timelapser.process(image_warped_s, ma_tones, corners[idx])
            pos_s = img_names[idx].rfind("/")
            if pos_s == -1:
                fixed_file_name = "fixed_" + img_names[idx]
            else:
                fixed_file_name = img_names[idx][:pos_s + 1] + "fixed_" + img_names[idx][pos_s + 1:]
            cv.imwrite(fixed_file_name, timelapser.getDst())
        else:
            blender.feed(cv.UMat(image_warped_s), mask_warped, corners[idx])
    if not timelapse:
        result = None
        result_mask = None
        result, result_mask = blender.blend(result, result_mask)
        
        # 添加条件判断
        if args.crop_black:
            result = crop_black(result)
        else:
            result = cv.convertScaleAbs(result)  # 确保格式正确
        
        cv.imwrite(result_name, result)
        zoom_x = 600.0 / result.shape[1]
        dst = cv.normalize(src=result, dst=None, alpha=255., norm_type=cv.NORM_MINMAX, dtype=cv.CV_8U)
        dst = cv.resize(dst, dsize=None, fx=zoom_x, fy=zoom_x)
        cv.imshow(result_name, dst)
        cv.waitKey()

    print("Done")

def start_stitch(self):
    if len(self.image_paths) < 2:
        messagebox.showerror("错误", "至少需要两张图片")
        return
        
    try:
        # 构建命令行参数
        sys.argv = [
            'stitch_gui.py',
            *self.image_paths,
            '--features', self.features_var.get(),
            '--matcher', self.matcher_var.get(),
            '--match_conf', self.match_conf_var.get(),
            '--estimator', self.estimator_var.get(),
            '--ba', self.ba_var.get(),
            '--ba_refine_mask', self.ba_mask_var.get(),
            '--warp', self.warp_var.get(),
            '--seam', self.seam_var.get(),
            '--expos_comp', self.expos_comp_var.get(),
            '--blend', self.blend_var.get(),
            '--blend_strength', self.blend_strength_var.get(),
            '--work_megapix', self.work_megapix_var.get(),
            '--seam_megapix', self.seam_megapix_var.get(),
            '--try_cuda', str(self.cuda_var.get())
        ]
        
        self.status_var.set("正在拼接...")
        self.root.update()
        
        main()
        
        self.status_var.set("拼接完成")
        messagebox.showinfo("完成", "图像拼接已完成")
        
    except Exception as e:
        self.status_var.set("拼接失败")
        messagebox.showerror("错误", str(e))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    help_text = parser.format_help()
    print(help_text)
    main()
    cv.destroyAllWindows()