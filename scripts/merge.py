import os, shutil, glob, yaml

OUT = "merged"
NEW_NAMES = ["animal", "person", "vehicle", "debris"]

MAPPINGS = {
    "datasets/railway": {
        "Animals": 0, "bird": 0,
        "people": 1,
        "vehicle": 2,
        "Branches": 3, "Fallen Trees": 3, "Rolling_stones": 3,
        "Stone": 3, "Other_objects": 3,
    },
}

for split in ["train", "valid"]:
    os.makedirs(f"{OUT}/images/{split}", exist_ok=True)
    os.makedirs(f"{OUT}/labels/{split}", exist_ok=True)

count = 0
for folder, mapping in MAPPINGS.items():
    print("reading", folder)
    names = ['Animals', 'Branches', 'Fallen Trees', 'Other_objects', 'Plant',
        'Rolling_stones', 'Stone', 'bird', 'flood', 'people', 'vehicle']
    print("classes found:", names)
    id_map = {i: mapping[n] for i, n in enumerate(names) if n in mapping}
    tag = os.path.basename(folder)

    for src, dst in [("train", "train"), ("valid", "valid"), ("test", "train")]:
        for img in glob.glob(f"{folder}/{src}/images/*"):
            base, ext = os.path.splitext(os.path.basename(img))
            lbl = f"{folder}/{src}/labels/{base}.txt"
            lines = []
            if os.path.exists(lbl):
                for line in open(lbl).read().strip().splitlines():
                    p = line.split()
                    if p and int(p[0]) in id_map:
                        lines.append(" ".join([str(id_map[int(p[0])])] + p[1:]))
            new = f"{tag}_{base}"
            shutil.copy(img, f"{OUT}/images/{dst}/{new}{ext}")
            open(f"{OUT}/labels/{dst}/{new}.txt", "w").write("\n".join(lines))
            count += 1
            if count % 1000 == 0:
                print("copied", count, "images...")

yaml.dump({"path": os.path.abspath(OUT), "train": "images/train", "val": "images/valid",
           "names": {i: n for i, n in enumerate(NEW_NAMES)}},
          open(f"{OUT}/data.yaml", "w"))
print("done, images:", count)