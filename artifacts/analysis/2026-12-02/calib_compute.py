"""눈금 확인 계산: 후보 7개의 셋 점수(plain+pilot 가중 평균) 대 리더보드 순서."""
import re, sys, itertools
out = open(sys.argv[1], encoding="utf-8").read()
lb = {"A": .9085, "B": .9565, "C": .9583, "D": .9633, "F": .9633, "G": .9590, "H": .9613}
long287 = {"A": None, "B": None, "C": None, "D": None, "F": None, "G": None, "H": None}
dev_long = {"A": .9498, "B": .9631, "C": .9597, "D": .9686, "F": .9772, "G": .9720, "H": .9686}
sets = {"plain": {}, "plain_pilot": {}}
hit1 = {}
tag = None
for line in out.splitlines():
    m = re.match(r"== (\w)", line)
    if m: tag = m.group(1); continue
    m = re.match(r"(plain|plain_pilot) MRR@5 ([\d.]+) · Hit@1 ([\d.]+) · Hit@5 ([\d.]+) · n=(\d+)", line)
    if m: sets[m.group(1)][tag] = (float(m.group(2)), float(m.group(3)), int(m.group(5)))
comb = {k: (sets["plain"][k][0] * sets["plain"][k][2] + sets["plain_pilot"][k][0] * sets["plain_pilot"][k][2]) /
            (sets["plain"][k][2] + sets["plain_pilot"][k][2]) for k in lb if k in sets["plain"] and k in sets["plain_pilot"]}
def ranks(d):
    items = sorted(d, key=lambda k: d[k]); r = {}; i = 0
    while i < len(items):
        j = i
        while j + 1 < len(items) and abs(d[items[j + 1]] - d[items[i]]) < 1e-9: j += 1
        for k in items[i:j + 1]: r[k] = (i + j) / 2 + 1
        i = j + 1
    return r
def spearman(a, b):
    ks = [k for k in a if k in b]; ra, rb = ranks({k: a[k] for k in ks}), ranks({k: b[k] for k in ks}); n = len(ks)
    ma, mb = sum(ra.values()) / n, sum(rb.values()) / n
    cov = sum((ra[k] - ma) * (rb[k] - mb) for k in ks)
    return cov / (sum((ra[k] - ma) ** 2 for k in ks) * sum((rb[k] - mb) ** 2 for k in ks)) ** 0.5
def pairs(s, keys):
    ps = [(a, b) for a, b in itertools.combinations(keys, 2) if abs(lb[a] - lb[b]) > 0.004]
    return sum(1 for a, b in ps if (lb[a] - lb[b]) * (s[a] - s[b]) > 0), len(ps)
print(f"{'후보':4} {'리더보드':>8} {'plain+pilot':>12} {'(Hit@1)':>8} {'dev_long':>9}")
for k in lb:
    if k in comb:
        h = (sets["plain"][k][1] * sets["plain"][k][2] + sets["plain_pilot"][k][1] * sets["plain_pilot"][k][2]) / (sets["plain"][k][2] + sets["plain_pilot"][k][2])
        print(f"{k:4} {lb[k]:8.4f} {comb[k]:12.4f} {h:8.3f} {dev_long[k]:9.4f}")
for name, s in (("plain+pilot(새 셋)", comb), ("dev_long(지금 기준)", dev_long)):
    keys = [k for k in lb if k in s]
    r, n = pairs(s, keys); r2, n2 = pairs(s, [k for k in keys if k != "A"])
    print(f"{name}: 순위 상관 {spearman(s, lb):.2f} · 둘씩 비교 {r}/{n} · 상위권(A 제외) {r2}/{n2}")
