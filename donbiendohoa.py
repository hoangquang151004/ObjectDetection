import os
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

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
        
        data.append({
            'image_file': img_file,
            'width': width,
            'height': height,
            'num_boxes': num_boxes,
            'label': primary_label
        })

df = pd.DataFrame(data)
label_series = pd.Series(all_labels)

# Univariate Graphical - Tất cả biểu đồ trên 1 màn hình
fig = plt.figure(figsize=(20, 12))
fig.suptitle('Univariate Analysis - Driver Drowsiness Dataset', fontsize=16, fontweight='bold')

# Hàng 1: Histograms
plt.subplot(3, 4, 1)
sns.histplot(df['num_boxes'], bins=10, kde=True)
plt.title('Histogram of num_boxes')
plt.xlabel('Number of Bounding Boxes')
plt.ylabel('Frequency')

plt.subplot(3, 4, 2)
sns.histplot(df['width'], bins=10, kde=True)
plt.title('Histogram of width')
plt.xlabel('Width (px)')
plt.ylabel('Frequency')

plt.subplot(3, 4, 3)
sns.histplot(df['height'], bins=10, kde=True)
plt.title('Histogram of height')
plt.xlabel('Height (px)')
plt.ylabel('Frequency')

# Bar plot cho tất cả nhãn (từ all_labels)
plt.subplot(3, 4, 4)
sns.countplot(x=label_series, order=label_series.value_counts().index)
plt.title('All Labels (Multi-label)')

plt.ylabel('Count')
plt.xticks(rotation=45, ha='right')

# Hàng 2: Boxplots
plt.subplot(3, 4, 5)
sns.boxplot(x=df['num_boxes'])
plt.title('Boxplot of num_boxes')
plt.xlabel('Number of Bounding Boxes')

plt.subplot(3, 4, 6)
sns.boxplot(x=df['width'])
plt.title('Boxplot of width')
plt.xlabel('Width (px)')

plt.subplot(3, 4, 7)
sns.boxplot(x=df['height'])
plt.title('Boxplot of height')
plt.xlabel('Height (px)')

# Bar plot cho nhãn primary
plt.subplot(3, 4, 8)
sns.countplot(x=df['label'], order=df['label'].value_counts().index)
plt.title('Primary Labels')

plt.ylabel('Count')
plt.xticks(rotation=45, ha='right')

# Hàng 3: QQ Plots
plt.subplot(3, 4, 9)
stats.probplot(df['num_boxes'], dist="norm", plot=plt)
plt.title('QQ Plot for num_boxes')

plt.subplot(3, 4, 10)
stats.probplot(df['width'], dist="norm", plot=plt)
plt.title('QQ Plot for width')

plt.subplot(3, 4, 11)
stats.probplot(df['height'], dist="norm", plot=plt)
plt.title('QQ Plot for height')

# Violin plot cho num_boxes (thêm biểu đồ thứ 12)
plt.subplot(3, 4, 12)
sns.violinplot(y=df['num_boxes'])
plt.title('Violin Plot of num_boxes')
plt.ylabel('Number of Bounding Boxes')

plt.tight_layout()
plt.show()