import os, shutil

root = "indoor67/Images"
train_txt = "TrainImages.txt"
test_txt = "TestImages.txt"
out_root = "indoor67_split"

def copy_split(txt_file, split_name):
    with open(txt_file, "r") as f:
        lines = [l.strip() for l in f.readlines() if l.strip()]
    for line in lines:
        cls, fname = line.split("/")
        src = os.path.join(root, cls, fname)
        dst_dir = os.path.join(out_root, split_name, cls)
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copy2(src, os.path.join(dst_dir, fname))

copy_split(train_txt, "train")
copy_split(test_txt, "val")   # 或者 "test"
