import glob, collections, random, cv2, os

counts = collections.Counter()
for split in ["train", "valid"]:
    files = glob.glob(f"merged/labels/{split}/*.txt")
    empty = 0
    for f in files:
        lines = [l for l in open(f).read().splitlines() if l.strip()]
        if not lines:
            empty += 1
        for l in lines:
            counts[l.split()[0]] += 1
    print(split, "images:", len(files), "| no-object images:", empty)
print("boxes per class (0=animal 1=person 2=vehicle 3=debris):", dict(sorted(counts.items())))

os.makedirs("preview", exist_ok=True)
imgs = glob.glob("merged/images/train/*")
for p in random.sample(imgs, min(12, len(imgs))):
    img = cv2.imread(p)
    if img is None:
        continue
    h, w = img.shape[:2]
    base = os.path.splitext(os.path.basename(p))[0]
    lbl = os.path.join("merged", "labels", "train", base + ".txt")
    if not os.path.exists(lbl):
        print("no label file for", base)
        continue
    for l in open(lbl).read().splitlines():
        if not l.strip():
            continue
        c, x, y, bw, bh = l.split()[:5]
        x, y, bw, bh = float(x)*w, float(y)*h, float(bw)*w, float(bh)*h
        cv2.rectangle(img, (int(x-bw/2), int(y-bh/2)), (int(x+bw/2), int(y+bh/2)), (0, 0, 255), 2)
        cv2.putText(img, c, (int(x-bw/2), int(y-bh/2)-5), 0, 0.8, (0, 255, 0), 2)
    cv2.imwrite(os.path.join("preview", os.path.basename(p)), img)
print("open the 'preview' folder and check the boxes")