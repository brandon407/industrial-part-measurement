import cv2
import os
import sys
import numpy as np

# 添加项目根目录到Python搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 创建一个测试图像
def create_test_image():
    """
    创建一个测试用的工业零件图像
    :return: 测试图像路径
    """
    # 创建黑色背景
    image = np.zeros((400, 600, 3), dtype=np.uint8)
    
    # 绘制一个矩形（模拟工业零件）
    cv2.rectangle(image, (100, 100), (300, 200), (255, 255, 255), -1)
    
    # 绘制一个圆孔
    cv2.circle(image, (200, 150), 30, (0, 0, 0), -1)
    
    # 添加一些噪声
    noise = np.random.normal(0, 20, image.shape).astype(np.uint8)
    noisy_image = cv2.add(image, noise)
    
    # 保存测试图像
    test_image_path = os.path.join('images', 'test_part.jpg')
    os.makedirs('images', exist_ok=True)
    cv2.imwrite(test_image_path, noisy_image)
    
    return test_image_path

# 运行测试
def run_test():
    """
    运行测试
    """
    print("创建测试图像...")
    test_image_path = create_test_image()
    print(f"测试图像已创建: {test_image_path}")
    
    print("运行尺寸测量系统...")
    # 运行主程序
    import subprocess
    result = subprocess.run(
        ['python', 'src/main.py', '--image', test_image_path, '--output', 'results'],
        capture_output=True,
        text=True
    )
    
    print("测试结果:")
    print(result.stdout)
    if result.stderr:
        print("错误:")
        print(result.stderr)

if __name__ == "__main__":
    run_test()