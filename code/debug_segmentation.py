"""
调试字符分割算法，找出问题所在
"""

import cv2
import numpy as np
from char_segmentation import improved_character_segmentation, segment_horizontal_projection


def create_debug_image():
    """创建用于调试的图像"""
    # 创建一个包含两个明显分开的字符的图像
    img = np.ones((64, 160), dtype=np.uint8) * 255  # 白色背景
    
    # 绘制两个分开的字符
    cv2.rectangle(img, (20, 20), (50, 50), 0, -1)  # 第一个字符
    cv2.rectangle(img, (90, 20), (120, 50), 0, -1)  # 第二个字符，与第一个有明显间隔
    
    print("创建了包含2个分开字符的图像")
    print(f"图像尺寸: {img.shape}")
    return img


def analyze_contours(image):
    """分析图像中的轮廓"""
    _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    print(f"检测到 {len(contours)} 个轮廓")
    for i, contour in enumerate(contours):
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        aspect_ratio = w / h if h != 0 else 0
        print(f"  轮廓 {i+1}: 位置({x},{y}), 尺寸({w}x{h}), 面积:{area}, 宽高比:{aspect_ratio:.2f}")


def debug_segmentation_process(image):
    """逐步调试分割过程"""
    print("\n=== 开始调试分割过程 ===")
    
    _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)
    
    # 计算垂直投影
    vertical_projection = np.sum(binary, axis=0)
    print(f"垂直投影长度: {len(vertical_projection)}")
    
    # 找到前景像素位置
    positions = np.where(vertical_projection > 0)[0]
    print(f"前景像素范围: {positions[0]} 到 {positions[-1]} (跨度: {positions[-1]-positions[0]+1})")
    
    # 分析间隙
    gaps = []
    in_foreground = False
    start_pos = 0
    
    for i, val in enumerate(vertical_projection):
        if val > 0 and not in_foreground:
            # 进入前景区域
            if in_foreground and i > start_pos + 1:  # 之前有背景区域
                gaps.append((start_pos, i-1))
            in_foreground = True
            start_pos = i
        elif val == 0 and in_foreground:
            # 进入背景区域
            in_foreground = False
    
    print(f"检测到 {len(gaps)} 个间隙:")
    for i, (start, end) in enumerate(gaps):
        print(f"  间隙 {i+1}: 位置 {start}-{end} (宽度: {end-start+1} 像素)")


def test_various_scenarios():
    """测试各种场景"""
    print("=== 测试各种字符间距场景 ===")
    
    scenarios = [
        ("两个分开字符", lambda: create_two_separate_chars()),
        ("两个接近字符", lambda: create_two_close_chars()), 
        ("连笔字符", lambda: create_connected_chars()),
        ("三个分开字符", lambda: create_three_separate_chars())
    ]
    
    for name, create_func in scenarios:
        print(f"\n--- {name} ---")
        img = create_func()
        
        improved_result = improved_character_segmentation(img)
        original_result = segment_horizontal_projection(img)
        
        print(f"改进算法: {len(improved_result)} 个字符")
        print(f"原算法: {len(original_result)} 个字符")
        
        # 分析轮廓
        analyze_contours(img)


def create_two_separate_chars():
    """创建两个明显分开的字符"""
    img = np.ones((64, 160), dtype=np.uint8) * 255
    cv2.rectangle(img, (20, 20), (50, 50), 0, -1)  # 第一个字符
    cv2.rectangle(img, (90, 20), (120, 50), 0, -1)  # 第二个字符，相距40像素空白
    return img


def create_two_close_chars():
    """创建两个接近的字符"""
    img = np.ones((64, 120), dtype=np.uint8) * 255
    cv2.rectangle(img, (20, 20), (45, 50), 0, -1)  # 第一个字符
    cv2.rectangle(img, (50, 20), (75, 50), 0, -1)  # 第二个字符，相距5像素空白
    return img


def create_connected_chars():
    """创建重叠的字符"""
    img = np.ones((64, 100), dtype=np.uint8) * 255
    cv2.rectangle(img, (20, 20), (55, 50), 0, -1)  # 第一个字符
    cv2.rectangle(img, (45, 20), (80, 50), 0, -1)  # 第二个字符，与第一个重叠10像素
    return img


def create_three_separate_chars():
    """创建三个分开的字符"""
    img = np.ones((64, 200), dtype=np.uint8) * 255
    cv2.rectangle(img, (20, 20), (45, 50), 0, -1)   # 第一个字符
    cv2.rectangle(img, (70, 20), (95, 50), 0, -1)   # 第二个字符
    cv2.rectangle(img, (120, 20), (145, 50), 0, -1) # 第三个字符
    return img


def run_debugging():
    """运行调试"""
    print("开始调试字符分割算法...")
    
    # 首先测试一个简单的双字符图像
    simple_img = create_debug_image()
    debug_segmentation_process(simple_img)
    
    analyze_contours(simple_img)
    
    print("\n=== 测试简单双字符图像 ===")
    improved_simple = improved_character_segmentation(simple_img)
    original_simple = segment_horizontal_projection(simple_img)
    print(f"改进算法: {len(improved_simple)} 个字符")
    print(f"原算法: {len(original_simple)} 个字符")
    
    # 测试各种场景
    test_various_scenarios()
    
    print("\n=== 调试完成 ===")


if __name__ == "__main__":
    run_debugging()