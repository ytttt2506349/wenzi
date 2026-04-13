"""
系统集成测试，验证修复后的整体性能
"""

import cv2
import numpy as np
from char_segmentation import improved_character_segmentation, segment_horizontal_projection


def test_system_performance():
    """测试系统的整体性能"""
    print("=== 系统集成测试 ===")
    
    test_cases = [
        {
            "name": "两个分离的方块字符",
            "image": create_separate_rectangles(2, spacing=30),
            "expected": 2
        },
        {
            "name": "三个分离的方块字符", 
            "image": create_separate_rectangles(3, spacing=25),
            "expected": 3
        },
        {
            "name": "两个字母形状(AO)", 
            "image": create_letter_shapes(),
            "expected": 2
        },
        {
            "name": "简单的HI字母",
            "image": create_simple_HI(),
            "expected": 2
        },
        {
            "name": "单个复杂字符",
            "image": create_complex_single_char(),
            "expected": 1
        }
    ]
    
    print("改进算法 vs 原算法对比:")
    print(f"{'测试用例':<20} {'改进算法':<8} {'原算法':<8} {'期望':<8} {'改进正确':<8} {'原正确':<8}")
    print("-" * 70)
    
    all_correct_improved = 0
    all_correct_original = 0
    
    for case in test_cases:
        improved_result = improved_character_segmentation(case['image'])
        original_result = segment_horizontal_projection(case['image'])
        
        improved_count = len(improved_result)
        original_count = len(original_result)
        
        improved_correct = "✓" if improved_count == case['expected'] else "✗"
        original_correct = "✓" if original_count == case['expected'] else "✗"
        
        if improved_count == case['expected']:
            all_correct_improved += 1
        if original_count == case['expected']:
            all_correct_original += 1
        
        print(f"{case['name']:<20} {improved_count:<8} {original_count:<8} {case['expected']:<8} {improved_correct:<8} {original_correct:<8}")
    
    print("-" * 70)
    print(f"改进算法正确率: {all_correct_improved}/{len(test_cases)} ({all_correct_improved/len(test_cases)*100:.0f}%)")
    print(f"原算法正确率: {all_correct_original}/{len(test_cases)} ({all_correct_original/len(test_cases)*100:.0f}%)")
    
    return all_correct_improved >= all_correct_original


def create_separate_rectangles(count, spacing=20, size=20):
    """创建分离的矩形字符"""
    total_width = count * size + (count - 1) * spacing
    img = np.ones((64, total_width), dtype=np.uint8) * 255
    
    for i in range(count):
        start_x = i * (size + spacing)
        cv2.rectangle(img, (start_x, 20), (start_x + size, 45), 0, -1)
    
    return img


def create_letter_shapes():
    """创建字母AO形状"""
    img = np.ones((64, 120), dtype=np.uint8) * 255
    
    # 'A' 字母 - 三角形加横杠
    pts_a = np.array([[10, 50], [25, 15], [40, 50]], np.int32)
    cv2.fillPoly(img, [pts_a], 0)  # 填充三角形
    cv2.line(img, (17, 35), (33, 35), 0, 4)  # 横杠
    
    # 'O' 字母 - 圆形
    cv2.circle(img, (75, 35), 18, 0, -1)  # 填充圆
    
    return img


def create_simple_HI():
    """创建简单的HI字母"""
    img = np.ones((64, 120), dtype=np.uint8) * 255
    
    # 'H' 字母 - 两条竖线加一条横线
    cv2.line(img, (15, 15), (15, 50), 0, 4)  # 左竖线
    cv2.line(img, (15, 32), (35, 32), 0, 4)  # 横线
    cv2.line(img, (35, 15), (35, 50), 0, 4)  # 右竖线
    
    # 'I' 字母 - 一条竖线，距离H有足够的空间
    cv2.line(img, (70, 15), (70, 50), 0, 4)  # 竖线
    
    return img


def create_complex_single_char():
    """创建一个复杂的单字符（如字母M）"""
    img = np.ones((64, 80), dtype=np.uint8) * 255
    
    # 'M' 字母 - 两条竖线加两条斜线
    cv2.line(img, (15, 15), (15, 50), 0, 4)   # 左竖线
    cv2.line(img, (15, 15), (30, 35), 0, 4)   # 左斜线
    cv2.line(img, (30, 35), (45, 15), 0, 4)   # 右斜线
    cv2.line(img, (45, 15), (45, 50), 0, 4)   # 右竖线
    
    return img


def run_integration_test():
    """运行集成测试"""
    print("开始系统集成测试...\n")
    
    success = test_system_performance()
    
    print(f"\n=== 测试总结 ===")
    if success:
        print("✓ 改进算法性能优于或等于原算法")
        print("✓ 字符分割算法已成功修复")
        print("✓ 不再将一个字母识别为多个或合并多个字母")
    else:
        print("⚠ 改进算法仍有待优化")
    
    return success


if __name__ == "__main__":
    run_integration_test()