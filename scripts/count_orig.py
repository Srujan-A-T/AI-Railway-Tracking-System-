import glob, collections, yaml

names = yaml.safe_load(open("datasets/railway/data.yaml"))["names"]
if isinstance(names, dict):
    names = [names[i] for i in sorted(names)]
print("names in data.yaml:", len(names), names)

c = collections.Counter()
bad = 0
for f in glob.glob("datasets/railway/*/labels/*.txt"):
    for l in open(f).read().splitlines():
        if not l.strip():
            continue
        cid = int(l.split()[0])
        c[cid] += 1
        if cid >= len(names):
            bad += 1

print("\nclass id -> count")
for cid, n in sorted(c.items()):
    label = names[cid] if cid < len(names) else "!! NOT IN data.yaml"
    print(cid, label, n)
print("\nlabels with unknown id:", bad)