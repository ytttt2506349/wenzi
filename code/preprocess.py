import pandas as pd
import numpy as np
import cv2
import os
from sklearn.model_selection import train_test_split

np.random.seed(42)

def load_chinese_mnist(data_path='data/data/data', csv_path='data/chinese_mnist.csv'):
    df = pd.read_csv(csv_path)
    images = []
    labels = []
    
    codes = sorted(df['code'].unique())
    code_to_label = {code: i for i, code in enumerate(codes)}
    label_to_char = {i: df[df['code'] == code]['character'].iloc[0] for i, code in enumerate(codes)}
    
    for index, row in df.iterrows():
        img_name = f"input_{row['suite_id']}_{row['sample_id']}_{row['code']}.jpg"
        img_path = os.path.join(data_path, img_name)
        if os.path.exists(img_path):
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (64, 64))
            img = enhance_image(img)
            images.append(img)
            labels.append(code_to_label[row['code']])
    
    return np.array(images), np.array(labels), label_to_char

def load_english_mnist(csv_path='data1/A_Z Handwritten Data.csv'):
    print("Loading English A-Z dataset...")
    df = pd.read_csv(csv_path)
    
    df = df.sample(n=20000, random_state=42)
    
    labels = df.iloc[:, 0].values
    images = df.iloc[:, 1:].values
    
    images = images.reshape(-1, 28, 28).astype('uint8')
    resized_images = []
    for img in images:
        resized_img = cv2.resize(img, (64, 64))
        resized_img = enhance_image(resized_img)
        resized_images.append(resized_img)
    
    labels = labels + 15
    label_to_char = {i + 15: chr(ord('A') + i) for i in range(26)}
    
    return np.array(resized_images), labels, label_to_char

def enhance_image(img):
    """
    图像增强处理
    - 自适应直方图均衡化
    - 轻微去噪
    """
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img = clahe.apply(img)
    
    img = cv2.medianBlur(img, 3)
    
    return img

def augment_data(X, y, augment_factor=2):
    """
    数据增强
    - 旋转
    - 平移
    - 缩放
    """
    augmented_X = list(X)
    augmented_y = list(y)
    
    for i in range(len(X)):
        img = X[i].reshape(64, 64)
        
        for _ in range(augment_factor):
            angle = np.random.uniform(-15, 15)
            M = cv2.getRotationMatrix2D((32, 32), angle, 1.0)
            rotated = cv2.warpAffine(img, M, (64, 64), borderMode=cv2.BORDER_REPLICATE)
            
            tx = np.random.uniform(-5, 5)
            ty = np.random.uniform(-5, 5)
            M = np.float32([[1, 0, tx], [0, 1, ty]])
            shifted = cv2.warpAffine(rotated, M, (64, 64), borderMode=cv2.BORDER_REPLICATE)
            
            augmented_X.append(shifted.reshape(64, 64, 1))
            augmented_y.append(y[i])
    
    return np.array(augmented_X), np.array(augmented_y)

def prepare_data():
    print("Loading Chinese MNIST...")
    cn_images, cn_labels, cn_mapping = load_chinese_mnist()
    print(f"Chinese samples: {len(cn_images)}")
    
    print("Loading English A-Z MNIST...")
    en_images, en_labels, en_mapping = load_english_mnist()
    print(f"English samples: {len(en_images)}")
    
    X = np.concatenate([cn_images, en_images], axis=0)
    y = np.concatenate([cn_labels, en_labels], axis=0)
    
    mapping = {**cn_mapping, **en_mapping}
    
    X = X.astype('float32') / 255.0
    X = np.expand_dims(X, axis=-1)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
    
    print("Augmenting training data...")
    X_train_aug, y_train_aug = augment_data(X_train, y_train, augment_factor=1)
    
    indices = np.random.permutation(len(X_train_aug))
    X_train_aug = X_train_aug[indices]
    y_train_aug = y_train_aug[indices]
    
    print(f"Total original samples: {len(X)}")
    print(f"Training samples (after augmentation): {len(X_train_aug)}")
    print(f"Test samples: {len(X_test)}")
    
    return X_train_aug, X_test, y_train_aug, y_test, mapping

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, mapping = prepare_data()
    
    np.save('X_train.npy', X_train)
    np.save('X_test.npy', X_test)
    np.save('y_train.npy', y_train)
    np.save('y_test.npy', y_test)
    
    import json
    with open('mapping.json', 'w', encoding='utf-8') as f:
        json.dump(mapping, f, ensure_ascii=False)
    
    print("\nData preparation complete!")
    print(f"Mapping saved: {len(mapping)} classes")
