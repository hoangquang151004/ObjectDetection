import os
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import numpy as np

# Đường dẫn đến dataset YOLOv11 (thay bằng đường dẫn thực tế)
data_dir = './train'  # Ví dụ: 'dataset/train/images' và 'dataset/train/labels'
images_dir = os.path.join(data_dir, 'images')
labels_dir = os.path.join(data_dir, 'labels')

# Map class_id thành nhãn (dựa trên names: ['Eyes_closed', 'Eyes_open', 'Normal_face', 'Talking', 'Yawning'])
label_map = {
    0: 'Eyes_closed',
    1: 'Eyes_open',
    2: 'Normal_face',
    3: 'Talking',
    4: 'Yawning'
}

# Load metadata (tương tự phần trước)
data = []
all_labels = []  # Để tính counts cho tất cả nhãn
co_occ_list = []  # Để tính co-occurrence cho heatmap

for img_file in os.listdir(images_dir):
    if img_file.endswith(('.jpg', '.png')):
        img_path = os.path.join(images_dir, img_file)
        label_file = img_file.replace('.jpg', '.txt').replace('.png', '.txt')
        label_path = os.path.join(labels_dir, label_file)
        
        # Lấy kích thước image
        with Image.open(img_path) as img:
            width, height = img.size
        
        # Lấy labels
        num_boxes = 0
        labels = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                lines = f.readlines()
                num_boxes = len(lines)
                for line in lines:
                    class_id = int(line.split()[0])
                    label = label_map.get(class_id, 'unknown')
                    labels.append(label)
                    all_labels.append(label)
        
        # Primary label (lấy label đầu tiên)
        primary_label = labels[0] if labels else 'unknown'
        
        # Lưu co-occurrence cho image này
        unique_labels = sorted(set(labels))
        co_occ_list.append(unique_labels)
        
        data.append({
            'image_file': img_file,
            'width': width,
            'height': height,
            'num_boxes': num_boxes,
            'label': primary_label
        })

df = pd.DataFrame(data)

# Tính correlation matrix và co-occurrence matrix trước
corr = df[['width', 'height', 'num_boxes']].corr()

labels_list = list(label_map.values())
co_occ_matrix = pd.DataFrame(np.zeros((len(labels_list), len(labels_list))), index=labels_list, columns=labels_list)

for combo in co_occ_list:
    for i in range(len(combo)):
        for j in range(i+1, len(combo)):
            label1 = combo[i]
            label2 = combo[j]
            co_occ_matrix.at[label1, label2] += 1
            co_occ_matrix.at[label2, label1] += 1  # Symmetric

# Multivariate Graphical - Tất cả biểu đồ trên 1 màn hình
fig = plt.figure(figsize=(20, 12))
fig.suptitle('Multivariate Analysis - Driver Drowsiness Dataset', fontsize=16, fontweight='bold')

# Hàng 1
# Scatter plot giữa 'num_boxes' và 'width' (hue theo label)
plt.subplot(2, 3, 1)
sns.scatterplot(x=df['width'], y=df['num_boxes'], hue=df['label'], palette='viridis', legend=False)
plt.title('width vs num_boxes by label')
plt.xlabel('Width (px)')
plt.ylabel('Number of Boxes')

# Scatter plot giữa 'height' và 'num_boxes' (hue theo label)
plt.subplot(2, 3, 2)
sns.scatterplot(x=df['height'], y=df['num_boxes'], hue=df['label'], palette='viridis', legend=False)
plt.title('height vs num_boxes by label')
plt.xlabel('Height (px)')
plt.ylabel('Number of Boxes')

# Heatmap cho correlation matrix
plt.subplot(2, 3, 3)
sns.heatmap(corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1, cbar_kws={'shrink': 0.8})
plt.title('Correlation Matrix')

# Hàng 2
# Heatmap cho co-occurrence matrix
plt.subplot(2, 3, 4)
sns.heatmap(co_occ_matrix, annot=True, cmap='YlGnBu', fmt='.0f', cbar_kws={'shrink': 0.8})
plt.title('Co-occurrence of Labels')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)

# Bubble chart: x=width, y=height, size=num_boxes, color=label
plt.subplot(2, 3, 5)
scatter = plt.scatter(df['width'], df['height'], s=df['num_boxes']*50, 
                     c=df['label'].astype('category').cat.codes, cmap='viridis', alpha=0.6)
plt.colorbar(scatter, label='Label Code')
plt.title('Bubble: width vs height (size=boxes)')
plt.xlabel('Width (px)')
plt.ylabel('Height (px)')

# Grouped bar plot cho num_boxes theo label
plt.subplot(2, 3, 6)
sns.barplot(x='label', y='num_boxes', data=df, estimator='mean', ci=None, palette='viridis')
plt.title('Avg num_boxes by label')
plt.xlabel('Label')
plt.ylabel('Avg Number of Boxes')
plt.xticks(rotation=45, ha='right')

plt.tight_layout()
plt.show()