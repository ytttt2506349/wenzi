from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import cv2
import base64
import json
import os
from char_segmentation import improved_character_segmentation_with_boundaries

app = Flask(__name__)
CORS(app)

model = None
mapping = None

def load_resources():
    global model, mapping
    if os.path.exists('ocr_model.h5'):
        model = tf.keras.models.load_model('ocr_model.h5')
        print("Model loaded.")
    else:
        print("Model file not found!")
    
    if os.path.exists('mapping.json'):
        with open('mapping.json', 'r', encoding='utf-8') as f:
            mapping = json.load(f)
        print("Mapping loaded.")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/status', methods=['GET'])
def api_status():
    return jsonify({
        'model_loaded': model is not None,
        'mapping_loaded': mapping is not None
    })

def preprocess_image(img):
    """
    预处理图像以提高识别准确率
    """
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img = clahe.apply(img)
    
    img = cv2.medianBlur(img, 3)
    
    return img

def predict_single_char(char_img):
    """
    预测单个字符
    """
    char_processed = char_img.astype('float32') / 255.0
    char_processed = np.expand_dims(char_processed, axis=(0, -1))
    
    preds = model.predict(char_processed, verbose=0)[0]
    label_idx = np.argmax(preds)
    confidence = float(preds[label_idx])
    
    return label_idx, confidence

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if 'image' not in data:
        return jsonify({'error': 'No image data'}), 400
    
    mode = data.get('mode', 'chinese')
    
    if model is None or mapping is None:
        return jsonify({'error': 'Model or mapping not loaded'}), 500
    
    try:
        img_base64 = data['image'].split(',')[1] if ',' in data['image'] else data['image']
        img_data = base64.b64decode(img_base64)
        nparr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
        
        if img is None:
            return jsonify({'error': 'Invalid image data'}), 400
        
        img = preprocess_image(img)
        
        segmented_chars, boundaries = improved_character_segmentation_with_boundaries(img)
        
        if len(segmented_chars) > 1:
            results = []
            confidences = []
            
            for char_img in segmented_chars:
                label_idx, confidence = predict_single_char(char_img)
                
                if mode == 'chinese':
                    if label_idx < 15:
                        result = mapping.get(str(label_idx), "未知")
                    else:
                        sub_preds = model.predict(
                            np.expand_dims(char_img.astype('float32') / 255.0, axis=(0, -1)), 
                            verbose=0
                        )[0][:15]
                        label_idx = np.argmax(sub_preds)
                        result = mapping.get(str(label_idx), "未知")
                        confidence = float(sub_preds[label_idx])
                elif mode == 'english':
                    if label_idx >= 15:
                        result = mapping.get(str(label_idx), "未知")
                    else:
                        sub_preds = model.predict(
                            np.expand_dims(char_img.astype('float32') / 255.0, axis=(0, -1)), 
                            verbose=0
                        )[0][15:41]
                        label_idx = np.argmax(sub_preds) + 15
                        result = mapping.get(str(label_idx), "未知")
                        confidence = float(sub_preds[label_idx - 15])
                else:
                    result = mapping.get(str(label_idx), "未知")
                
                results.append(result)
                confidences.append(confidence)
            
            combined_result = ''.join(results)
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0
            
            return jsonify({
                'result': combined_result,
                'confidence': avg_confidence,
                'individual_results': [{'char': r, 'confidence': c} for r, c in zip(results, confidences)],
                'segmentation_info': {
                    'char_count': len(segmented_chars),
                    'boundaries': boundaries
                }
            })
        else:
            if len(segmented_chars) == 1:
                img_resized = segmented_chars[0]
            else:
                img_resized = cv2.resize(img, (64, 64))
            
            label_idx, confidence = predict_single_char(img_resized)
            
            if mode == 'chinese':
                if label_idx >= 15:
                    sub_preds = model.predict(
                        np.expand_dims(img_resized.astype('float32') / 255.0, axis=(0, -1)), 
                        verbose=0
                    )[0][:15]
                    label_idx = np.argmax(sub_preds)
                    confidence = float(sub_preds[label_idx])
            elif mode == 'english':
                if label_idx < 15:
                    sub_preds = model.predict(
                        np.expand_dims(img_resized.astype('float32') / 255.0, axis=(0, -1)), 
                        verbose=0
                    )[0][15:41]
                    label_idx = np.argmax(sub_preds) + 15
                    confidence = float(sub_preds[label_idx - 15])
            
            result = mapping.get(str(label_idx), "未知")
            
            return jsonify({
                'result': result,
                'confidence': confidence,
                'segmentation_info': {
                    'char_count': 1
                }
            })
            
    except Exception as e:
        print(f"Recognition error: {str(e)}")
        return jsonify({'error': f'Recognition failed: {str(e)}'}), 500

if __name__ == '__main__':
    load_resources()
    app.run(host='0.0.0.0', port=5000, debug=True)
