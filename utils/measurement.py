import cv2
import numpy as np
from .edge_detection import get_contour_bounding_box

def calculate_dimensions(contour):
    """
    计算轮廓的尺寸
    :param contour: 轮廓
    :return: 尺寸字典，包含宽度、高度、面积、周长等
    """
    # 获取边界框
    x, y, w, h = get_contour_bounding_box(contour)
    
    # 计算面积
    area = cv2.contourArea(contour)
    
    # 计算周长
    perimeter = cv2.arcLength(contour, True)
    
    # 计算最小外接矩形
    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect)
    box = np.int0(box)
    
    # 计算最小外接矩形的宽度和高度
    width = rect[1][0]
    height = rect[1][1]
    
    # 计算最小外接圆
    (x_circle, y_circle), radius = cv2.minEnclosingCircle(contour)
    diameter = radius * 2
    
    return {
        'bounding_box': (x, y, w, h),
        'width': w,
        'height': h,
        'area': area,
        'perimeter': perimeter,
        'min_rect_width': width,
        'min_rect_height': height,
        'min_circle_diameter': diameter,
        'center': (int(x_circle), int(y_circle))
    }

def calculate_circularity(contour):
    """
    计算轮廓的圆度
    :param contour: 轮廓
    :return: 圆度值（越接近1越圆）
    """
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    if perimeter == 0:
        return 0
    return 4 * np.pi * area / (perimeter ** 2)

def compare_with_standard(measured_dimensions, standard_dimensions, tolerance=0.05):
    """
    将测量尺寸与标准尺寸进行比较
    :param measured_dimensions: 测量的尺寸
    :param standard_dimensions: 标准尺寸
    :param tolerance: 公差范围（比例）
    :return: 比较结果字典
    """
    results = {}
    
    for key, measured_value in measured_dimensions.items():
        if key in standard_dimensions:
            standard_value = standard_dimensions[key]
            deviation = abs(measured_value - standard_value) / standard_value
            within_tolerance = deviation <= tolerance
            
            results[key] = {
                'measured': measured_value,
                'standard': standard_value,
                'deviation': deviation,
                'within_tolerance': within_tolerance
            }
    
    # 整体判断是否合格
    all_within_tolerance = all([v['within_tolerance'] for v in results.values()])
    results['overall'] = all_within_tolerance
    
    return results

def visualize_measurements(image, contour, dimensions, results=None):
    """
    在图像上可视化测量结果
    :param image: 原始图像
    :param contour: 轮廓
    :param dimensions: 测量的尺寸
    :param results: 比较结果
    :return: 可视化后的图像
    """
    # 创建图像副本
    vis_image = image.copy()
    
    # 绘制轮廓
    cv2.drawContours(vis_image, [contour], -1, (0, 255, 0), 2)
    
    # 绘制边界框
    x, y, w, h = dimensions['bounding_box']
    cv2.rectangle(vis_image, (x, y), (x + w, y + h), (255, 0, 0), 2)
    
    # 绘制最小外接矩形
    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect)
    box = np.int0(box)
    cv2.drawContours(vis_image, [box], 0, (0, 0, 255), 2)
    
    # 绘制最小外接圆
    (x_circle, y_circle), radius = cv2.minEnclosingCircle(contour)
    cv2.circle(vis_image, (int(x_circle), int(y_circle)), int(radius), (0, 255, 255), 2)
    
    # 绘制尺寸信息
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    font_thickness = 1
    text_color = (0, 0, 0)
    
    # 计算文本位置
    text_x = x - 10
    text_y = y - 10
    
    # 绘制宽度和高度
    cv2.putText(vis_image, f"Width: {dimensions['width']:.2f}", 
                (text_x, text_y), font, font_scale, text_color, font_thickness)
    cv2.putText(vis_image, f"Height: {dimensions['height']:.2f}", 
                (text_x, text_y + 20), font, font_scale, text_color, font_thickness)
    
    # 绘制面积和周长
    cv2.putText(vis_image, f"Area: {dimensions['area']:.2f}", 
                (text_x, text_y + 40), font, font_scale, text_color, font_thickness)
    cv2.putText(vis_image, f"Perimeter: {dimensions['perimeter']:.2f}", 
                (text_x, text_y + 60), font, font_scale, text_color, font_thickness)
    
    # 绘制圆度
    circularity = calculate_circularity(contour)
    cv2.putText(vis_image, f"Circularity: {circularity:.2f}", 
                (text_x, text_y + 80), font, font_scale, text_color, font_thickness)
    
    # 绘制比较结果
    if results:
        status = "PASS" if results['overall'] else "FAIL"
        status_color = (0, 255, 0) if results['overall'] else (0, 0, 255)
        cv2.putText(vis_image, f"Status: {status}", 
                    (text_x, text_y + 100), font, font_scale, status_color, font_thickness)
    
    return vis_image

def generate_report(measured_dimensions, comparison_results):
    """
    生成测量报告
    :param measured_dimensions: 测量的尺寸
    :param comparison_results: 比较结果
    :return: 报告字符串
    """
    report = "# 工业零件尺寸测量报告\n\n"
    
    report += "## 测量结果\n"
    for key, value in measured_dimensions.items():
        if isinstance(value, (int, float)):
            report += f"- {key}: {value:.2f}\n"
    
    if comparison_results:
        report += "\n## 与标准比较\n"
        for key, result in comparison_results.items():
            if key != 'overall':
                status = "✓" if result['within_tolerance'] else "✗"
                report += f"- {key}: {result['measured']:.2f} (标准: {result['standard']:.2f}) {status}\n"
        
        status = "合格" if comparison_results['overall'] else "不合格"
        report += f"\n## 整体评价\n产品{status}\n"
    
    return report