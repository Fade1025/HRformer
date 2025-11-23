import os
import json
import glob
import cv2
from tqdm import tqdm

# Configuration
DATASET_ROOT = "/sn570/datasets/coco-pose_100percent"
OUTPUT_DIR = "/sn570/datasets/coco-pose_100percent/coco-annotations"
SETS = ['train2017', 'val2017']

# COCO Keypoints definition
# Detected 9 keypoints from user file
KEYPOINTS = [
    "kpt1", "kpt2", "kpt3", "kpt4", "kpt5",
    "kpt6", "kpt7", "kpt8", "kpt9"
]

SKELETON = []

def convert_yolo_to_coco():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    for subset in SETS:
        print(f"Processing {subset}...")
        img_dir = os.path.join(DATASET_ROOT, "images", subset)
        label_dir = os.path.join(DATASET_ROOT, "labels", subset)
        
        coco_output = {
            "info": {"description": "COCO Pose converted from YOLO"},
            "licenses": [],
            "images": [],
            "annotations": [],
            "categories": [{
                "supercategory": "person",
                "id": 1,
                "name": "person",
                "keypoints": KEYPOINTS,
                "skeleton": SKELETON
            }]
        }

        image_files = glob.glob(os.path.join(img_dir, "*.jpg")) + \
                      glob.glob(os.path.join(img_dir, "*.png"))
        
        ann_id = 1
        
        for img_path in tqdm(image_files):
            filename = os.path.basename(img_path)
            img_id = int(os.path.splitext(filename)[0]) if os.path.splitext(filename)[0].isdigit() else abs(hash(filename)) % 100000000
            
            # Read image to get dimensions
            img = cv2.imread(img_path)
            if img is None:
                continue
            height, width = img.shape[:2]
            
            coco_output["images"].append({
                "license": 1,
                "file_name": filename,
                "coco_url": "",
                "height": height,
                "width": width,
                "date_captured": "",
                "flickr_url": "",
                "id": img_id
            })
            
            # Check for label file
            label_name = os.path.splitext(filename)[0] + ".txt"
            label_path = os.path.join(label_dir, label_name)
            
            if os.path.exists(label_path):
                with open(label_path, "r") as f:
                    lines = f.readlines()
                
                for line in lines:
                    parts = list(map(float, line.strip().split()))
                    cls_id = int(parts[0])
                    
                    # YOLO format: class x_center y_center w h kpt1_x kpt1_y kpt1_v ...
                    # Normalized coordinates
                    
                    cx, cy, w, h = parts[1:5]
                    
                    # Convert bbox to COCO: [x_min, y_min, width, height] (absolute)
                    bbox_w = w * width
                    bbox_h = h * height
                    bbox_x = (cx * width) - (bbox_w / 2)
                    bbox_y = (cy * height) - (bbox_h / 2)
                    
                    keypoints = []
                    num_kpts = (len(parts) - 5) // 3
                    
                    for i in range(num_kpts):
                        kx = parts[5 + i*3] * width
                        ky = parts[5 + i*3 + 1] * height
                        kv = int(parts[5 + i*3 + 2])
                        keypoints.extend([kx, ky, kv])
                    
                    # Pad if fewer than 17 keypoints (shouldn't happen for standard coco-pose)
                    # while len(keypoints) < 17 * 3:
                    #     keypoints.extend([0, 0, 0])
                        
                    coco_output["annotations"].append({
                        "segmentation": [],
                        "num_keypoints": num_kpts,
                        "area": bbox_w * bbox_h,
                        "iscrowd": 0,
                        "keypoints": keypoints,
                        "image_id": img_id,
                        "bbox": [bbox_x, bbox_y, bbox_w, bbox_h],
                        "category_id": 1,
                        "id": ann_id
                    })
                    ann_id += 1

        output_path = os.path.join(OUTPUT_DIR, f"person_keypoints_{subset}.json")
        with open(output_path, "w") as f:
            json.dump(coco_output, f)
        print(f"Saved {output_path}")

if __name__ == "__main__":
    convert_yolo_to_coco()
