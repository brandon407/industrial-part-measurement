import cv2
import numpy as np

def detect_edges(image, low_threshold=50, high_threshold=150):
    """
    使用Canny算法检测边缘
    :param image: 输入灰度图像
    :param low_threshold: 低阈值
    :param high_threshold: 高阈值
    :return: 边缘图像
    """
    return cv2.Canny(image, low_threshold, high_threshold)

def apply_threshold(image, threshold_type='adaptive', block_size=11, c=2, 
                   binary_threshold=127, max_value=255):
    """
    应用阈值分割
    :param image: 输入灰度图像
    :param threshold_type: 阈值类型 ('adaptive' 或 'binary')
    :param block_size: 自适应阈值的块大小
    :param c: 自适应阈值的常数
    :param binary_threshold: 二值阈值
    :param max_value: 最大值
    :return: 二值图像
    """
    if threshold_type == 'adaptive':
        return cv2.adaptiveThreshold(
            image, max_value, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV, block_size, c
        )
    elif threshold_type == 'binary':
        _, thresh = cv2.threshold(
            image, binary_threshold, max_value, cv2.THRESH_BINARY_INV
        )
        return thresh
    else:
        raise ValueError("无效的阈值类型，支持 'adaptive' 或 'binary'")

def find_contours(image, mode=cv2.RETR_EXTERNAL, method=cv2.CHAIN_APPROX_SIMPLE):
    """
    查找图像中的轮廓
    :param image: 输入二值图像
    :param mode: 轮廓检索模式
    :param method: 轮廓近似方法
    :return: 轮廓列表
    """
    contours, _ = cv2.findContours(image, mode, method)
    return contours

def filter_contours(contours, min_area=100, max_area=None, 
                   min_perimeter=None, max_perimeter=None):
    """
    筛选轮廓
    :param contours: 轮廓列表
    :param min_area: 最小面积
    :param max_area: 最大面积
    :param min_perimeter: 最小周长
    :param max_perimeter: 最大周长
    :return: 筛选后的轮廓列表
    """
    filtered_contours = []
    
    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        # 面积筛选
        if min_area is not None and area < min_area:
            continue
        if max_area is not None and area > max_area:
            continue
        
        # 周长筛选
        if min_perimeter is not None and perimeter < min_perimeter:
            continue
        if max_perimeter is not None and perimeter > max_perimeter:
            continue
        
        filtered_contours.append(contour)
    
    return filtered_contours

def draw_contours(image, contours, color=(0, 255, 0), thickness=2):
    """
    在图像上绘制轮廓
    :param image: 输入图像
    :param contours: 轮廓列表
    :param color: 轮廓颜色
    :param thickness: 轮廓线宽
    :return: 绘制了轮廓的图像
    """
    return cv2.drawContours(image.copy(), contours, -1, color, thickness)

def get_contour_bounding_box(contour):
    """
    获取轮廓的边界框
    :param contour: 轮廓
    :return: 边界框坐标 (x, y, w, h)
    """
    return cv2.boundingRect(contour)

def detect_circles(image, dp=1.2, min_dist=50, param1=100, param2=30, min_radius=10, max_radius=200):
    """
    使用霍夫圆变换检测图像中的圆形零件
    :param image: 输入灰度图像
    :param dp: 累加器分辨率与图像分辨率的反比
    :param min_dist: 检测到的圆之间的最小距离
    :param param1: Canny边缘检测的高阈值
    :param param2: 累加器阈值（越小检测到越多圆）
    :param min_radius: 最小圆半径
    :param max_radius: 最大圆半径
    :return: 检测到的圆列表，每个圆为 (x, y, radius)
    """
    circles = cv2.HoughCircles(
        image, cv2.HOUGH_GRADIENT, dp=dp, minDist=min_dist,
        param1=param1, param2=param2,
        minRadius=min_radius, maxRadius=max_radius
    )
    if circles is not None:
        circles = np.uint16(np.around(circles[0]))
        return circles
    return []

def get_contour_center(contour):
    """
    获取轮廓的中心坐标
    :param contour: 轮廓
    :return: 中心坐标 (x, y)
    """
    M = cv2.moments(contour)
    if M['m00'] > 0:
        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])
        return (cx, cy)
    else:
        return None