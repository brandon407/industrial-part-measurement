import cv2
import os
import sys
import argparse

# 添加项目根目录到Python搜索路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.preprocessing import preprocess_image
from utils.edge_detection import detect_edges, apply_threshold, find_contours, filter_contours, detect_circles
from utils.measurement import calculate_dimensions, compare_with_standard, visualize_measurements, generate_report

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='工业零件尺寸测量系统')
    # 获取脚本所在目录的父目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    # 默认图像路径
    default_image = os.path.join(project_dir, 'images', 'shai.png')
    default_output = os.path.join(project_dir, 'results')
    
    parser.add_argument('--image', type=str, default=default_image, help='输入图像路径')
    parser.add_argument('--output', type=str, default=default_output, help='输出结果目录')
    parser.add_argument('--min-area', type=int, default=100, help='最小轮廓面积')
    parser.add_argument('--tolerance', type=float, default=0.05, help='尺寸公差')
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output, exist_ok=True)
    
    # 标准尺寸（根据玻璃瓶部件调整）
    standard_dimensions = {
        'width': 200.0,    # 玻璃瓶最大宽度
        'height': 300.0,   # 玻璃瓶整体高度
        'area': 40000.0,   # 玻璃瓶面积
        'min_circle_diameter': 80.0  # 底部直径
    }
    
    try:
        # 1. 图像预处理
        print("正在处理图像...")
        
        # 检查图像是否存在
        if not os.path.exists(args.image):
            raise Exception(f"图像 {args.image} 不存在，请确保图像路径正确")
        
        # 对于玻璃瓶等透明物体，使用专门的预处理参数
        processed_image, original_image = preprocess_image(args.image, is_transparent=True)
        
        # 2. 边缘检测
        print("正在检测边缘...")
        # 对于玻璃瓶等透明物体，使用较低的阈值以提高边缘检测效果
        edges = detect_edges(processed_image, low_threshold=30, high_threshold=100)
        
        # 3. 阈值分割
        thresh = apply_threshold(processed_image, threshold_type='adaptive')
        
        # 4. 轮廓提取和筛选
        print("正在提取轮廓...")
        contours = find_contours(thresh)
        filtered_contours = filter_contours(contours, min_area=args.min_area)
        
        if not filtered_contours:
            print("未找到符合条件的轮廓")
            return
        
        # 5. 圆检测
        print("正在检测圆形零件...")
        circles = detect_circles(processed_image, dp=1.2, min_dist=50, param1=100, param2=80, min_radius=20, max_radius=250)
        if len(circles) > 0:
            print(f"检测到 {len(circles)} 个圆形零件")
            for i, (cx, cy, r) in enumerate(circles):
                circle_image = original_image.copy()
                cv2.circle(circle_image, (cx, cy), r, (0, 255, 0), 2)
                cv2.circle(circle_image, (cx, cy), 3, (0, 0, 255), -1)
                cv2.putText(circle_image, f"Circle {i+1}: r={r}", (cx - 40, cy - r - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                circle_path = os.path.join(args.output, f"circle_{i}.jpg")
                cv2.imwrite(circle_path, circle_image)
                print(f"圆检测结果已保存到: {circle_path}")
        else:
            print("未检测到圆形零件")

        # 6. 尺寸测量和分析
        print("正在测量尺寸...")
        results = []
        for i, contour in enumerate(filtered_contours):
            # 计算尺寸
            dimensions = calculate_dimensions(contour)
            
            # 与标准尺寸比较
            comparison = compare_with_standard(dimensions, standard_dimensions, tolerance=args.tolerance)
            
            # 可视化结果
            vis_image = visualize_measurements(original_image, contour, dimensions, comparison)
            
            # 保存结果
            output_path = os.path.join(args.output, f"result_{i}.jpg")
            cv2.imwrite(output_path, vis_image)
            print(f"结果已保存到: {output_path}")
            
            # 生成报告
            report = generate_report(dimensions, comparison)
            report_path = os.path.join(args.output, f"report_{i}.txt")
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(report)
            print(f"报告已保存到: {report_path}")
            
            results.append({
                'contour': contour,
                'dimensions': dimensions,
                'comparison': comparison
            })
        
        print("处理完成！")
        
    except Exception as e:
        print(f"处理过程中出错: {str(e)}")

if __name__ == "__main__":
    main()