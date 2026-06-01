import cv2
import numpy as np

def read_image(image_path):
    """
    读取图像
    :param image_path: 图像路径
    :return: 读取的图像
    """
    image = cv2.imread(image_path)
    if image is None:
        raise Exception(f"无法读取图像: {image_path}")
    return image

def convert_to_grayscale(image):
    """
    将图像转换为灰度图
    :param image: 输入图像
    :return: 灰度图像
    """
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image

def apply_gaussian_blur(image, kernel_size=(5, 5), sigma=0):
    """
    应用高斯滤波
    :param image: 输入图像
    :param kernel_size: 滤波核大小
    :param sigma: 高斯核标准差
    :return: 滤波后的图像
    """
    return cv2.GaussianBlur(image, kernel_size, sigma)

def apply_median_blur(image, kernel_size=5):
    """
    应用中值滤波
    :param image: 输入图像
    :param kernel_size: 滤波核大小
    :return: 滤波后的图像
    """
    return cv2.medianBlur(image, kernel_size)

def enhance_contrast(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    """
    增强图像对比度
    :param image: 输入灰度图像
    :param clip_limit: 对比度限制
    :param tile_grid_size: 网格大小
    :return: 对比度增强后的图像
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(image)

def preprocess_image(image_path, blur_type='gaussian', blur_kernel=(5, 5), enhance=True, is_transparent=False):
    """
    完整的图像预处理流程
    :param image_path: 图像路径
    :param blur_type: 滤波类型 ('gaussian' 或 'median')
    :param blur_kernel: 滤波核大小
    :param enhance: 是否增强对比度
    :param is_transparent: 是否为透明物体（如玻璃瓶）
    :return: 预处理后的图像
    """
    # 读取图像
    image = read_image(image_path)
    
    # 转换为灰度图
    gray = convert_to_grayscale(image)
    
    # 应用滤波
    if blur_type == 'gaussian':
        blurred = apply_gaussian_blur(gray, blur_kernel)
    elif blur_type == 'median':
        blurred = apply_median_blur(gray, blur_kernel[0])
    else:
        blurred = gray
    
    # 增强对比度
    if enhance:
        if is_transparent:
            # 对于透明物体，使用更强的对比度增强
            processed = enhance_contrast(blurred, clip_limit=3.0, tile_grid_size=(16, 16))
        else:
            processed = enhance_contrast(blurred)
    else:
        processed = blurred
    
    return processed, image