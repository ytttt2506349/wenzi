"""
模拟app.py中的行为，检查分割是否正常
"""

import cv2
import numpy as np
from char_segmentation import improved_character_segmentation, segment_horizontal_projection


def simulate_app_logic(image):
    """模拟app.py中的分割逻辑"""
    print(f"输入图像尺寸: {image.shape}")
    
    # 尝试分割字符 - 使用改进的分割算法
    segmented_chars = improved_character_segmentation(image)
    print(f"改进算法分割出: {len(segmented_chars)} 个字符")
    
    for i, char in enumerate(segmented_chars):
        print(f"  字符 {i+1} 尺寸: {char.shape}")
    
    # 如果改进算法分割出的字符过多（可能存在过度分割），尝试原算法并比较结果
    if len(segmented_chars) > 10:  # 如果分割出超过10个字符，可能过度分割了
        orig_segmented = segment_horizontal_projection(image)
        print(f"原算法分割出: {len(orig_segmented)} 个字符")
        # 选择字符数量更合理的分割结果
        if 2 <= len(orig_segmented) <= 10 and len(orig_segmented) < len(segmented_chars):
            segmented_chars = orig_segmented
            print("选择了原算法的结果")
    
    print(f"最终分割结果: {len(segmented_chars)} 个字符")
    return segmented_chars


def test_simulated_behavior():
    """测试模拟的行为"""
    print("=== 模拟app.py中的分割逻辑 ===")
    
    # 创建一个包含两个字符的图像
    print("\n1. 测试两个分开的字符:")
    img1 = np.ones((64, 160), dtype=np.uint8) * 255
    cv2.rectangle(img1, (20, 20), (50, 50), 0, -1)  # 第一个字符
    cv2.rectangle(img1, (90, 20), (120, 50), 0, -1)  # 第二个字符
    
    result1 = simulate_app_logic(img1)
    
    # 创建一个单字符图像
    print("\n2. 测试单字符:")
    img2 = np.ones((64, 64), dtype=np.uint8) * 255
    cv2.rectangle(img2, (20, 20), (45, 45), 0, -1)
    
    result2 = simulate_app_logic(img2)
    
    # 创建一个看起来像多个字符但实际上是一个字符的图像
    print("\n3. 测试复杂单字符（可能被误认为多个）:")
    img3 = np.ones((64, 64), dtype=np.uint8) * 255
    # 创建一个复杂的图案，模拟字母 'M'
    cv2.line(img3, (15, 15), (15, 50), 0, 2)  # 左竖线
    cv2.line(img3, (15, 15), (32, 35), 0, 2) # 左斜线
    cv2.line(img3, (32, 35), (50, 15), 0, 2) # 右斜线
    cv2.line(img3, (50, 15), (50, 50), 0, 2) # 右竖线
    
    result3 = simulate_app_logic(img3)
    
    # 测试一个真实的多字符场景
    print("\n4. 测试真实多字符场景:")
    img4 = np.ones((64, 180), dtype=np.uint8) * 255
    # 创建类似字母 "HI" 的图案
    cv2.line(img4, (20, 15), (20, 50), 0, 3)  # 'H' 左竖
    cv2.line(img4, (20, 30), (40, 30), 0, 3)  # 'H' 横线
    cv2.line(img4, (40, 15), (40, 50), 0, 3)  # 'H' 右竖
    
    cv2.line(img4, (70, 15), (70, 50), 0, 3)  # 'I' 竖线
    
    result4 = simulate_app_logic(img4)
    
    print(f"\n结果汇总:")
    print(f"  两个字符: {len(result1)} 个分割结果")
    print(f"  单字符: {len(result2)} 个分割结果") 
    print(f"  复杂单字符: {len(result3)} 个分割结果")
    print(f"  'HI' 两个字母: {len(result4)} 个分割结果")


def debug_detailed_segmentation():
    """详细调试分割过程"""
    print("\n=== 详细调试分割过程 ===")
    
    # 创建一个简单的双字符图像
    test_img = np.ones((64, 120), dtype=np.uint8) * 255
    cv2.rectangle(test_img, (20, 20), (45, 50), 0, -1)  # 第一个字符
    cv2.rectangle(test_img, (70, 20), (95, 50), 0, -1)  # 第二个字符
    
    print("原始图像创建完成")
    
    # 直接调用改进的分割函数
    result = improved_character_segmentation(test_img)
    print(f"improved_character_segmentation 结果: {len(result)} 个字符")
    
    # 直接调用原始的分割函数
    orig_result = segment_horizontal_projection(test_img)
    print(f"segment_horizontal_projection 结果: {len(orig_result)} 个字符")


if __name__ == "__main__":
    test_simulated_behavior()
    debug_detailed_segmentation()