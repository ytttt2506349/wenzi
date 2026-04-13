"""
OCR系统配置文件
用于调整字符分割和单词识别的相关参数
"""

# 字符分割参数
SEGMENTATION_CONFIG = {
    # 阈值相关参数
    'adaptive_threshold_multiplier': 0.4,      # 提高比例，降低对微小阴影的敏感度
    'min_gap_threshold_multiplier': 0.6,       # 提高间隙阈值
    'min_gap_width': 5,                        # 增加最小间隙宽度，英文单词字母间距较小，增加此值防止过度分割
    'max_gap_width_ratio': 0.4,               # 缩小比例
    
    # 过滤条件参数
    'min_char_width': 10,                      # 增加最小字符宽度要求
    'min_char_height': 10,                     # 增加最小字符高度要求
    'min_char_area': 50,                       # 增加最小字符面积要求
    'min_aspect_ratio': 0.2,                   # 最小宽高比
    'max_aspect_ratio': 5.0,                   # 最大宽高比
    'min_solidity': 0.15,                      # 最小实心度
    
    # 合并条件参数
    'merge_overlap_ratio': 0.5,                # 合并重叠比例阈值
    
    # 分割验证参数
    'min_valid_char_width': 5,                 # 有效字符的最小宽度
    'max_splits_per_region': 8,                # 单个区域最大分割数
    'max_segmented_chars': 12,                 # 最大分割字符数（超过此数可能为过度分割）
    
    # 水平投影算法参数
    'horizontal_projection_max_chars': 12      # 水平投影算法最大字符数
}

# 单词验证参数
WORD_VALIDATION_CONFIG = {
    # 置信度相关参数
    'valid_word_base_confidence': 1.0,         # 有效单词的基础置信度
    'suffix_prefix_confidence': 0.8,           # 后缀/前缀匹配的置信度
    'short_word_confidence': 0.9,              # 短词的置信度
    'invalid_word_confidence': 0.5,            # 无效单词的置信度
    
    # 置信度调整参数
    'valid_word_confidence_multiplier': 1.1,   # 有效单词置信度乘数
    'invalid_word_confidence_multiplier': 0.7, # 无效单词置信度乘数
}

# 图像预处理参数
IMAGE_PROCESSING_CONFIG = {
    'resize_width': 64,                        # 调整图像宽度
    'resize_height': 64,                       # 调整图像高度
    'threshold_value': 127,                    # 二值化阈值
    'normalize_factor': 255.0                  # 归一化因子
}

# 模型预测参数
MODEL_PREDICTION_CONFIG = {
    'top_k_predictions': 1                     # 返回前k个预测结果
}