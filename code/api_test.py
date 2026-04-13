"""
测试OCR API的客户端脚本
"""
import requests
import json
import base64
import cv2
import numpy as np

def create_test_image():
    """创建一个测试图像，包含多个字符"""
    # 创建一个空白图像
    img = np.ones((64, 180), dtype=np.uint8) * 255  # 白色背景
    
    # 在图像上绘制几个矩形来模拟字符（黑色）
    # 模拟单词 "HELLO" - 5个字符，每个字符宽20像素，间隔15像素
    for i in range(5):  # 创建5个字符
        start_x = i * 35  # 每个字符开始位置
        # 绘制一个代表字符的矩形
        cv2.rectangle(img, (start_x + 5, 10), (start_x + 25, 54), 0, -1)  # 黑色矩形代表字符
    
    return img

def test_api():
    """测试API"""
    url = 'http://localhost:5000/predict'
    
    # 创建测试图像
    test_img = create_test_image()
    
    # 编码为base64
    _, buffer = cv2.imencode('.png', test_img)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    img_data = f"data:image/png;base64,{img_base64}"
    
    # 发送请求
    payload = {
        'image': img_data
    }
    
    try:
        response = requests.post(url, json=payload)
        if response.status_code == 200:
            result = response.json()
            print("API Test Result:")
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            print(f"Error: {response.status_code}")
            print(response.text)
    except Exception as e:
        print(f"Request failed: {e}")

if __name__ == "__main__":
    print("Testing OCR API with multi-character recognition...")
    test_api()