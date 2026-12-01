import glob, os, random
random.seed(0)
KEEP = 0.10

for split in ["train", "valid"]:
    empties = [f for f in glob.glob(f"merged/labels/{split}/*.txt")
               if not open(f).read().strip()]
    drop = random.sample(empties, int(len(empties) * (1 - KEEP)))
    for f in drop:
        base = os.path.splitext(os.path.basename(f))[0]
        os.remove(f)
        for img in glob.glob(f"merged/images/{split}/{base}.*"):
            os.remove(img)
    print(split, "removed", len(drop), "empty images")