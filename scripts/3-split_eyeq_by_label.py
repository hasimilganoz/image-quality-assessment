import os
import shutil
import yaml
import pandas as pd
from tqdm import tqdm


def split_eyeq_by_quality(image_dir: str, csv_path: str):
    """
    Split EyeQ images into quality-based folders:
        image_dir/
          ├── 0_good/
          ├── 1_usable/
          └── 2_bad/
    """

    good_dir = os.path.join(image_dir, "0_good")
    usable_dir = os.path.join(image_dir, "1_usable")
    bad_dir = os.path.join(image_dir, "2_bad")

    os.makedirs(good_dir, exist_ok=True)
    os.makedirs(usable_dir, exist_ok=True)
    os.makedirs(bad_dir, exist_ok=True)

    # -----------------------------
    # Load CSV
    # -----------------------------
    df = pd.read_csv(csv_path)
    df.columns = [c.lower().strip() for c in df.columns]
    df["image"] = df["image"].astype(str).str.strip()

    # Keep only valid quality labels
    df = df[df["quality"].isin([0, 1, 2])].copy()

    copied, missing = 0, 0

    print(f"\n📂 Processing folder: {image_dir}")
    print(f"📄 Using CSV        : {csv_path}")

    # -----------------------------
    # Copy images
    # -----------------------------
    for _, row in tqdm(df.iterrows(), total=len(df)):
        src = os.path.join(image_dir, row["image"])

        if not os.path.exists(src):
            missing += 1
            continue

        if row["quality"] == 0:
            dst = os.path.join(good_dir, row["image"])
        elif row["quality"] == 1:
            dst = os.path.join(usable_dir, row["image"])
        else:
            dst = os.path.join(bad_dir, row["image"])

        if not os.path.exists(dst):
            shutil.copy2(src, dst)
            copied += 1

    # -----------------------------
    # Summary
    # -----------------------------
    print("✅ DONE")
    print(f"   Copied images : {copied}")
    print(f"   Missing files : {missing}")
    print(f"   0_good count  : {len(os.listdir(good_dir))}")
    print(f"   1_usable count: {len(os.listdir(usable_dir))}")
    print(f"   2_bad count   : {len(os.listdir(bad_dir))}")


if __name__ == "__main__":

    # -----------------------------
    # Load config
    # -----------------------------
    with open("configs/train.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    paths = cfg["paths"]

    # -----------------------------
    # TRAIN
    # -----------------------------
    split_eyeq_by_quality(
        image_dir=paths["train_dir"],
        csv_path=paths["train_csv"],
    )

    # -----------------------------
    # TEST
    # -----------------------------
    split_eyeq_by_quality(
        image_dir=paths["test_dir"],
        csv_path=paths["test_csv"],
    )
