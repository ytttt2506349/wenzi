import cv2
import numpy as np
from config import SEGMENTATION_CONFIG

def segment_characters(image):
    """
    从输入的手写图像中分割出单独的字符
    :param image: 输入的灰度图像
    :return: 字符列表，每个元素是一个单独的字符图像
    """
    # 二值化图像
    _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)
    
    # 查找轮廓
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 按照x坐标排序轮廓
    bounding_boxes = [cv2.boundingRect(contour) for contour in contours]
    bounding_boxes = sorted(bounding_boxes, key=lambda x: x[0])
    
    characters = []
    for bbox in bounding_boxes:
        x, y, w, h = bbox
        
        # 过滤太小的区域（可能是噪声）
        if w > 10 and h > 10:
            # 提取字符区域
            char_img = image[y:y+h, x:x+w]
            # 调整大小以匹配模型输入
            char_img = cv2.resize(char_img, (64, 64))
            characters.append(char_img)
    
    return characters

def improved_character_segmentation(image):
    """
    改进的字符分割算法，特别针对英文单词设计
    """
    # 使用更精细的投影分析
    _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)
    
    # 计算垂直投影（沿x轴求和）
    vertical_projection = np.sum(binary, axis=0)
    
    # 动态阈值计算，适应不同的字符间距
    mean_val = np.mean(vertical_projection[vertical_projection > 0]) if np.any(vertical_projection > 0) else 0
    # 提高阈值以减少过度分割，只在真正的字符间隙处分割
    adaptive_threshold = mean_val * 0.3 if mean_val > 0 else 0  # 提高阈值，减少对小间隙的敏感度
    
    # 寻找字符分割点，考虑英文单词的特点
    # 英文单词中字母间距小，但单词间间距大
    positions = np.where(vertical_projection > adaptive_threshold)[0]
    
    if len(positions) == 0:
        return []
    
    # 使用连通组件分析来更好地分离紧密相邻的字母
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 过滤掉太小的噪声区域，同时考虑字符的实际形状
    filtered_contours = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        
        # 计算轮廓的实心度（solidity）- 面积与边界框面积的比例
        solidity = area / (w * h) if w * h > 0 else 0
        
        # 过滤噪声：宽度和高度都要大于一定阈值，且面积合理
        # 同时考虑实心度，排除连接线等细长结构
        if w > 8 and h > 10 and area > 30:  # 提高过滤条件，减少噪声识别
            # 计算轮廓的宽高比，过滤异常形状
            aspect_ratio = w / h
            # 对于细长的连接线，实心度通常较低
            if 0.2 < aspect_ratio < 5.0:  # 缩小宽高比范围，更严格筛选
                # 过滤掉过于稀疏的轮廓（如连接线）
                if solidity > 0.15:  # 提高实心度要求，排除细长笔画
                    filtered_contours.append((contour, x, y, w, h))
    
    # 按x坐标排序
    filtered_contours.sort(key=lambda item: item[1])
    
    # 检查字符是否重叠或粘连
    char_regions = []
    for contour, x, y, w, h in filtered_contours:
        # 检查当前字符是否与前一个字符重叠
        should_merge = False
        if char_regions:
            prev_x, prev_y, prev_w, prev_h = char_regions[-1]
            
            # 计算字符之间的距离
            distance = x - (prev_x + prev_w)  # 正值表示有间隙，负值表示重叠
            
            # 调整合并条件，更谨慎地处理可能的字符粘连
            # 只有在严重重叠时才合并，否则保持分离
            if distance < 0 and abs(distance) > w * 0.5:  # 减少合并的敏感度
                # 合并两个区域
                merged_x = min(prev_x, x)
                merged_y = min(prev_y, y)
                merged_w = max(prev_x + prev_w, x + w) - merged_x
                merged_h = max(prev_y + prev_h, y + h) - merged_h
                char_regions[-1] = (merged_x, merged_y, merged_w, merged_h)
                should_merge = True
        
        # 如果不应该合并，添加新字符
        if not should_merge:
            char_regions.append((x, y, w, h))
    
    # 使用垂直投影进一步分割可能粘连的字符
    final_regions = []
    for x, y, w, h in char_regions:
        # 提取当前区域的子图像
        roi = binary[y:y+h, x:x+w]
        
        # 计算该区域的垂直投影
        roi_projection = np.sum(roi, axis=0)
        
        # 寻找可能的分割点（寻找投影中的谷值）
        possible_splits = []
        # 提高间隙检测阈值，只在明显的间隙处分割
        min_gap_threshold = max(adaptive_threshold * SEGMENTATION_CONFIG.get('min_gap_threshold_multiplier', 0.6), 5)
        
        # 检查区域内是否有足够的间隙特征来判断是否需要分割
        gaps_found = 0
        i = 0
        while i < len(roi_projection):
            if roi_projection[i] < min_gap_threshold:  # 找到一个潜在的间隙
                start_gap = i
                while i < len(roi_projection) and roi_projection[i] < min_gap_threshold:
                    i += 1
                end_gap = i
                gap_width = end_gap - start_gap
                
                # 如果间隙足够宽且有足够的投影值下降，认为是字符间的分隔
                if gap_width >= SEGMENTATION_CONFIG.get('min_gap_width', 5) and gap_width < w * SEGMENTATION_CONFIG.get('max_gap_width_ratio', 0.4):
                    possible_splits.append((start_gap + x, end_gap + x))
                    gaps_found += 1
            else:
                i += 1
        
        # 检查可能的分割是否合理
        if possible_splits:
            prev_x_offset = 0
            valid_splits = True
            
            for start_gap, end_gap in possible_splits:
                # 检查分割出的字符宽度是否合理
                if start_gap - (x + prev_x_offset) < SEGMENTATION_CONFIG.get('min_valid_char_width', 5):
                    valid_splits = False
                    break
                if x + prev_x_offset < start_gap:
                    prev_x_offset = end_gap - x
            
            # 检查最后一段是否足够宽
            if valid_splits and (w - prev_x_offset) < SEGMENTATION_CONFIG.get('min_valid_char_width', 5):
                valid_splits = False
            
            if valid_splits and gaps_found <= SEGMENTATION_CONFIG.get('max_splits_per_region', 8):
                prev_x_offset = 0
                for start_gap, end_gap in possible_splits:
                    # 添加前面的字符
                    if prev_x_offset < start_gap - x:
                        char_start = x + prev_x_offset
                        char_end = start_gap
                        if char_end > char_start and (char_end - char_start) >= SEGMENTATION_CONFIG.get('min_valid_char_width', 5):
                            final_regions.append((char_start, y, char_end - char_start, h))
                    prev_x_offset = end_gap - x
                
                # 添加最后的字符部分
                if prev_x_offset < w:
                    char_start = x + prev_x_offset
                    char_end = x + w
                    if char_end > char_start and (char_end - char_start) >= SEGMENTATION_CONFIG.get('min_valid_char_width', 5):
                        final_regions.append((char_start, y, char_end - char_start, h))
            else:
                # 没有找到合适分割点，或分割不合理，保留整个区域
                final_regions.append((x, y, w, h))
        else:
            # 没有找到分割点，保留整个区域
            final_regions.append((x, y, w, h))
    
    # 按x坐标排序最终的字符区域
    final_regions.sort(key=lambda r: r[0])
    
    # 提取字符图像
    characters = []
    for x, y, w, h in final_regions:
        # 确保提取的区域在图像边界内
        x = max(0, x)
        y = max(0, y)
        w = min(w, binary.shape[1] - x)
        h = min(h, binary.shape[0] - y)
        
        if w >= 8 and h >= 8:  # 提高最小尺寸要求，避免过小的分割
            char_img = image[y:y+h, x:x+w]
            char_img = cv2.resize(char_img, (64, 64))
            characters.append(char_img)
    
    return characters


def improved_character_segmentation_with_boundaries(image):
    """
    改进的字符分割算法，特别针对英文单词设计，返回字符图像和边界信息
    """
    # 使用更精细的投影分析
    _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)
    
    # 计算垂直投影（沿x轴求和）
    vertical_projection = np.sum(binary, axis=0)
    
    # 动态阈值计算，适应不同的字符间距
    mean_val = np.mean(vertical_projection[vertical_projection > 0]) if np.any(vertical_projection > 0) else 0
    # 使用配置文件中的倍数
    adaptive_threshold = mean_val * SEGMENTATION_CONFIG['adaptive_threshold_multiplier'] if mean_val > 0 else 0
    
    # 寻找字符分割点，考虑英文单词的特点
    positions = np.where(vertical_projection > adaptive_threshold)[0]
    
    if len(positions) == 0:
        return [], []
    
    # 使用连通组件分析来更好地分离紧密相邻的字母
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 过滤掉太小的噪声区域
    filtered_contours = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        solidity = area / (w * h) if w * h > 0 else 0
        
        if (w > SEGMENTATION_CONFIG['min_char_width'] and 
            h > SEGMENTATION_CONFIG['min_char_height'] and 
            area > SEGMENTATION_CONFIG['min_char_area']):
            aspect_ratio = w / h
            if SEGMENTATION_CONFIG['min_aspect_ratio'] < aspect_ratio < SEGMENTATION_CONFIG['max_aspect_ratio']:
                if solidity > SEGMENTATION_CONFIG['min_solidity']:
                    filtered_contours.append((contour, x, y, w, h))
    
    # 按x坐标排序
    filtered_contours.sort(key=lambda item: item[1])
    
    # 检查字符是否重叠或粘连
    char_regions = []
    for contour, x, y, w, h in filtered_contours:
        # 检查当前字符是否与前一个字符重叠
        should_merge = False
        if char_regions:
            prev_x, prev_y, prev_w, prev_h = char_regions[-1]
            
            # 计算字符之间的距离
            distance = x - (prev_x + prev_w)  # 正值表示有间隙，负值表示重叠
            
            # 调整合并条件，更谨慎地处理可能的字符粘连
            # 只有在严重重叠时才合并，否则保持分离
            if distance < 0 and abs(distance) > w * 0.5:  # 减少合并的敏感度
                # 合并两个区域
                merged_x = min(prev_x, x)
                merged_y = min(prev_y, y)
                merged_w = max(prev_x + prev_w, x + w) - merged_x
                merged_h = max(prev_y + prev_h, y + h) - merged_h
                char_regions[-1] = (merged_x, merged_y, merged_w, merged_h)
                should_merge = True
        
        # 如果不应该合并，添加新字符
        if not should_merge:
            char_regions.append((x, y, w, h))
    
    # 使用垂直投影进一步分割可能粘连的字符
    final_regions = []
    for x, y, w, h in char_regions:
        # 提取当前区域的子图像
        roi = binary[y:y+h, x:x+w]
        
        # 计算该区域的垂直投影
        roi_projection = np.sum(roi, axis=0)
        
        # 寻找可能的分割点（寻找投影中的谷值）
        possible_splits = []
        # 提高间隙检测阈值，只在明显的间隙处分割
        min_gap_threshold = max(adaptive_threshold * SEGMENTATION_CONFIG.get('min_gap_threshold_multiplier', 0.6), 5)
        
        # 检查区域内是否有足够的间隙特征来判断是否需要分割
        gaps_found = 0
        i = 0
        while i < len(roi_projection):
            if roi_projection[i] < min_gap_threshold:  # 找到一个潜在的间隙
                start_gap = i
                while i < len(roi_projection) and roi_projection[i] < min_gap_threshold:
                    i += 1
                end_gap = i
                gap_width = end_gap - start_gap
                
                # 如果间隙足够宽且有足够的投影值下降，认为是字符间的分隔
                if gap_width >= SEGMENTATION_CONFIG.get('min_gap_width', 5) and gap_width < w * SEGMENTATION_CONFIG.get('max_gap_width_ratio', 0.4):
                    possible_splits.append((start_gap + x, end_gap + x))
                    gaps_found += 1
            else:
                i += 1
        
        # 检查可能的分割是否合理
        if possible_splits:
            prev_x_offset = 0
            valid_splits = True
            
            for start_gap, end_gap in possible_splits:
                # 检查分割出的字符宽度是否合理
                if start_gap - (x + prev_x_offset) < SEGMENTATION_CONFIG.get('min_valid_char_width', 5):
                    valid_splits = False
                    break
                if x + prev_x_offset < start_gap:
                    prev_x_offset = end_gap - x
            
            # 检查最后一段是否足够宽
            if valid_splits and (w - prev_x_offset) < SEGMENTATION_CONFIG.get('min_valid_char_width', 5):
                valid_splits = False
            
            if valid_splits and gaps_found <= SEGMENTATION_CONFIG.get('max_splits_per_region', 8):
                prev_x_offset = 0
                for start_gap, end_gap in possible_splits:
                    # 添加前面的字符
                    if prev_x_offset < start_gap - x:
                        char_start = x + prev_x_offset
                        char_end = start_gap
                        if char_end > char_start and (char_end - char_start) >= SEGMENTATION_CONFIG.get('min_valid_char_width', 5):
                            final_regions.append((char_start, y, char_end - char_start, h))
                    prev_x_offset = end_gap - x
                
                # 添加最后的字符部分
                if prev_x_offset < w:
                    char_start = x + prev_x_offset
                    char_end = x + w
                    if char_end > char_start and (char_end - char_start) >= SEGMENTATION_CONFIG.get('min_valid_char_width', 5):
                        final_regions.append((char_start, y, char_end - char_start, h))
            else:
                # 没有找到合适分割点，或分割不合理，保留整个区域
                final_regions.append((x, y, w, h))
        else:
            # 没有找到分割点，保留整个区域
            final_regions.append((x, y, w, h))
    
    # 按x坐标排序最终的字符区域
    final_regions.sort(key=lambda r: r[0])
    
    # 提取字符图像
    characters = []
    boundaries = []
    for x, y, w, h in final_regions:
        # 确保提取的区域在图像边界内
        rx = max(0, x)
        ry = max(0, y)
        rw = min(w, binary.shape[1] - x)
        rh = min(h, binary.shape[0] - y)
        
        if rw >= 5 and rh >= 5:
            char_img = image[ry:ry+rh, rx:rx+rw]
            char_img = cv2.resize(char_img, (64, 64))
            characters.append(char_img)
            # 返回完整的坐标信息
            boundaries.append({'x': int(rx), 'y': int(ry), 'w': int(rw), 'h': int(rh)})
    
    return characters, boundaries

def segment_horizontal_projection(image):
    """
    使用改进的投影方法分割字符，考虑手写字符可能连在一起的情况
    :param image: 输入的灰度图像
    :return: 字符列表
    """
    # 二值化图像 (假设背景是白色，字符是黑色)
    _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)
    
    # 计算垂直投影（沿x轴求和）
    vertical_projection = np.sum(binary, axis=0)
    
    # 寻找字符边界（基于投影）
    # 寻找连续的非零区域
    threshold = np.mean(vertical_projection[vertical_projection > 0]) * 0.25 if np.any(vertical_projection > 0) else 0  # 稍微提高阈值，减少过度分割
    positions = np.where(vertical_projection > threshold)[0]
    
    if len(positions) == 0:
        return []
    
    # 寻找可能的分割点 - 寻找低密度区域
    # 计算滑动窗口内的平均密度
    window_size = 8  # 增加窗口大小，减少过度分割
    if len(positions) < window_size:
        # 如果图像宽度小于窗口大小，直接返回整个图像
        char_img = cv2.resize(image, (64, 64))
        return [char_img]
    
    densities = []
    for i in range(len(vertical_projection) - window_size + 1):
        window_density = np.mean(vertical_projection[i:i+window_size])
        densities.append(window_density)
    
    # 寻找局部最小值作为可能的分割点
    split_points = []
    for i in range(1, len(densities) - 1):
        if densities[i] < densities[i-1] and densities[i] < densities[i+1]:
            # 检查是否低于全局阈值
            if densities[i] < threshold * 0.8:  # 稍微提高阈值，减少过度分割
                split_points.append(i + window_size//2)
    
    # 如果没有找到合适的分割点，尝试按字符数量估计分割
    if not split_points:
        # 检查图像的空白区域
        avg_density = np.mean(densities)
        for i in range(window_size, len(densities) - window_size, window_size//2):
            if densities[i] < avg_density * 0.7:  # 降低灵敏度，减少过度分割
                split_points.append(i)
    
    # 如果仍没找到分割点，尝试基于字符宽度估计
    if not split_points and len(positions) > 50:  # 提高触发阈值，减少过度分割
        estimated_char_width = 35  # 估算的字符宽度，更大以减少过度分割
        for i in range(estimated_char_width, len(densities), estimated_char_width):
            if i < len(densities):
                split_points.append(i)
    
    # 按分割点分割图像
    char_boundaries = []
    start_pos = positions[0]
    for split_point in split_points:
        if split_point > start_pos + 10:  # 提高最小字符宽度要求，减少过度分割
            char_boundaries.append((start_pos, split_point))
            start_pos = split_point
    
    # 添加最后一个字符区域
    if len(positions) > start_pos + 10:  # 提高最小字符宽度要求，减少过度分割
        char_boundaries.append((start_pos, positions[-1]))
    
    # 如果没有有效的分割边界，将整个字符区域作为一个字符
    if not char_boundaries:
        # 尝试基于宽度估计进行分割
        total_width = positions[-1] - positions[0]
        if total_width > 40:  # 提高触发阈值
            # 估算字符数量并进行等分
            estimated_chars = max(1, total_width // 30)  # 每个字符约30像素，减少过度分割
            segment_width = total_width // estimated_chars
            for i in range(estimated_chars):
                start_pos = positions[0] + i * segment_width
                end_pos = min(positions[0] + (i + 1) * segment_width, positions[-1])
                if end_pos > start_pos:
                    char_boundaries.append((start_pos, end_pos))
        else:
            char_boundaries = [(positions[0], positions[-1])]
    
    characters = []
    for start, end in char_boundaries:
        char_img = image[:, start:end]
        # 调整大小以匹配模型输入
        char_img = cv2.resize(char_img, (64, 64))
        characters.append(char_img)
    
    return characters