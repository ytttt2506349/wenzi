"""
分析 HI 被识别为一个字符的问题
"""

import cv2
import numpy as np
from char_segmentation import improved_character_segmentation


def analyze_hi_case():
    """分析 HI 为什么被识别为一个字符"""
    print("=== 分析 HI 被识别为一个字符的原因 ===")
    
    # 创建一个 HI 的图像，增加字符间的距离
    img1 = np.ones((64, 180), dtype=np.uint8) * 255
    # 创建字母 'H'
    cv2.line(img1, (20, 15), (20, 50), 0, 3)  # 'H' 左竖
    cv2.line(img1, (20, 30), (40, 30), 0, 3)  # 'H' 横线
    cv2.line(img1, (40, 15), (40, 50), 0, 3)  # 'H' 右竖
    
    # 创建字母 'I'，距离H远一些
    cv2.line(img1, (80, 15), (80, 50), 0, 3)  # 'I' 竖线
    
    print("H和I之间距离较远的图像:")
    result1 = improved_character_segmentation(img1)
    print(f"  分割结果: {len(result1)} 个字符")
    
    # 创建一个 HI 的图像，字符间距离较近
    img2 = np.ones((64, 120), dtype=np.uint8) * 255
    # 创建字母 'H'
    cv2.line(img2, (15, 15), (15, 50), 0, 3)  # 'H' 左竖
    cv2.line(img2, (15, 30), (30, 30), 0, 3)  # 'H' 横线
    cv2.line(img2, (30, 15), (30, 50), 0, 3)  # 'H' 右竖
    
    # 创建字母 'I'，距离H较近
    cv2.line(img2, (50, 15), (50, 50), 0, 3)  # 'I' 竖线
    
    print("H和I之间距离较近的图像:")
    result2 = improved_character_segmentation(img2)
    print(f"  分割结果: {len(result2)} 个字符")
    
    # 创建矩形版本进行对比
    print("\n使用矩形测试:")
    img3 = np.ones((64, 120), dtype=np.uint8) * 255
    cv2.rectangle(img3, (15, 20), (35, 50), 0, -1)  # 第一个字符
    cv2.rectangle(img3, (55, 20), (75, 50), 0, -1)  # 第二个字符，间隔20像素空白
    
    result3 = improved_character_segmentation(img3)
    print(f"  分开的矩形: {len(result3)} 个字符")
    
    img4 = np.ones((64, 100), dtype=np.uint8) * 255
    cv2.rectangle(img4, (15, 20), (35, 50), 0, -1)  # 第一个字符
    cv2.rectangle(img4, (30, 20), (50, 50), 0, -1)  # 第二个字符，有5像素重叠
    
    result4 = improved_character_segmentation(img4)
    print(f"  有重叠的矩形: {len(result4)} 个字符")


def analyze_contour_detection():
    """分析轮廓检测过程"""
    print("\n=== 分析轮廓检测过程 ===")
    
    # 创建一个简单的双字符图像
    img = np.ones((64, 120), dtype=np.uint8) * 255
    cv2.rectangle(img, (20, 20), (40, 50), 0, -1)  # 第一个字符
    cv2.rectangle(img, (60, 20), (80, 50), 0, -1)  # 第二个字符，间隔20像素
    
    # 手动执行改进算法的步骤
    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    print(f"检测到 {len(contours)} 个轮廓:")
    for i, contour in enumerate(contours):
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        aspect_ratio = w / h if h != 0 else 0
        print(f"  轮廓 {i+1}: 位置({x},{y}), 尺寸({w}x{h}), 面积:{area}, 宽高比:{aspect_ratio:.2f}")


def test_various_gaps():
    """测试不同间隙的影响"""
    print("\n=== 测试不同字符间隙 ===")
    
    gaps = [5, 10, 15, 20, 25, 30]
    
    for gap in gaps:
        img = np.ones((64, 80 + gap), dtype=np.uint8) * 255
        cv2.rectangle(img, (10, 20), (30, 50), 0, -1)   # 第一个字符
        cv2.rectangle(img, (30 + gap, 20), (50 + gap, 50), 0, -1)  # 第二个字符
        
        result = improved_character_segmentation(img)
        print(f"  间隙 {gap}px: {len(result)} 个字符")


if __name__ == "__main__":
    analyze_hi_case()
    analyze_contour_detection()
    test_various_gaps()