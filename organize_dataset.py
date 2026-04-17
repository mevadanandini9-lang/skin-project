import pandas as pd
import os
import shutil

df = pd.read_csv("HAM10000_metadata.csv")

label_map = {
    "mel": "melanoma",
    "nv": "nevus",
    "bcc": "bcc",
    "akiec": "akiec",
    "bkl": "bkl",
    "df": "df",
    "vasc": "vasc"
}

image_dir = "all_images"
output_dir = "dataset/train"

count = 0
missing = 0

for i, row in df.iterrows():
    img_name = row['image_id'] + ".jpg"
    label = label_map[row['dx']]

    src = os.path.join(image_dir, img_name)
    dst = os.path.join(output_dir, label, img_name)

    if os.path.exists(src):
        shutil.copy(src, dst)
        count += 1
    else:
        missing += 1

print("Copied:", count)
print("Missing:", missing)