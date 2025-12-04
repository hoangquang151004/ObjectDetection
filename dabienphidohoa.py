import os
import pandas as pd
from PIL import Image
from scipy import stats
from collections import Counter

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

# Load metadata
data = []
all_labels = []  # Để tính counts cho tất cả nhãn xuất hiện (xử lý multi-label)

for img_file in os.listdir(images_dir):
    if img_file.endswith(('.jpg', '.png')):
        img_path = os.path.join(images_dir, img_file)
        label_file = img_file.replace('.jpg', '.txt').replace('.png', '.txt')  # Giả sử extension jpg, thay nếu cần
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
                    all_labels.append(label)  # Thêm vào list tổng để tính counts
        
        # Primary label cho mỗi image (lấy label đầu tiên nếu multi)
        primary_label = labels[0] if labels else 'unknown'
        
        data.append({
            'image_file': img_file,
            'width': width,
            'height': height,
            'num_boxes': num_boxes,
            'label': primary_label  # Để phân tích, nhưng counts dùng all_labels
        })

df = pd.DataFrame(data)

# Multivariate Non-Graphical

# Groupby 'label' và tính thống kê cho các biến định lượng
grouped = df.groupby('label')

# Stats cho num_boxes
num_boxes_stats = grouped['num_boxes'].agg(['mean', 'median', 'std', 'count'])
print("Stats for num_boxes by label:\n", num_boxes_stats)

# Stats cho width
width_stats = grouped['width'].agg(['mean', 'median', 'std', 'count'])
print("\nStats for width by label:\n", width_stats)

# Stats cho height
height_stats = grouped['height'].agg(['mean', 'median', 'std', 'count'])
print("\nStats for height by label:\n", height_stats)

# Ma trận tương quan giữa các biến định lượng
corr_matrix = df[['width', 'height', 'num_boxes']].corr()
print("\nCorrelation Matrix:\n", corr_matrix)

# Co-occurrence of labels per image (xử lý multi-label)
co_occ = []
for img_file in df['image_file']:
    label_file = img_file.replace('.jpg', '.txt').replace('.png', '.txt')  # Thay extension nếu cần
    label_path = os.path.join(labels_dir, label_file)
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            lines = f.readlines()
            img_labels = [label_map.get(int(line.split()[0]), 'unknown') for line in lines]
            co_occ.append(tuple(sorted(set(img_labels))))  # Unique sorted tuple

co_occ_counts = Counter(co_occ)
print("\n" + "="*80)
print("CO-OCCURRENCE OF LABELS PER IMAGE")
print("="*80)
for labels_tuple, count in co_occ_counts.most_common():
    labels_str = " + ".join(labels_tuple)
    print(f"{labels_str:60} : {count:5} images")
print("="*80)

# t-test ví dụ giữa hai nhóm cho num_boxes (Eyes_open vs Eyes_closed)
if 'Eyes_open' in grouped.groups and 'Eyes_closed' in grouped.groups:
    group1 = df[df['label'] == 'Eyes_open']['num_boxes']
    group2 = df[df['label'] == 'Eyes_closed']['num_boxes']
    t_stat, p_value = stats.ttest_ind(group1, group2)
    print("\nt-test for num_boxes between Eyes_open and Eyes_closed:")
    print(f"t-stat: {t_stat:.2f}, p-value: {p_value:.4f}")
else:
    print("\nNot enough groups for t-test.")