import re, pandas as pd
L = open('Supplementary_Information.txt').read().split('\n')[23:278]
num = lambda s: float(s.replace('−', '-'))
rows = []
for l in L:
    m = re.match(r'\s+(.+?)\s{2,}(.+?)\s{2,}(.+?)\s{2,}(Tropical|Arid|Temperate|Continental|Polar)\s+(\S+) \((\S+?)(?:–| to )(\S+?)\)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\d+)%', l)
    if m:
        g = m.groups()
        rows.append(dict(city=g[0].strip(), country=g[1].strip(), region=g[2].strip(), zone=g[3], total=num(g[4]), lo=num(g[5]), hi=num(g[6]),
                         direct=num(g[7]), fd=None if g[8] == '—' else num(g[8]), rv=num(g[9]), core=float(g[10]) / 100))
df = pd.DataFrame(rows); df['se'] = (df.hi - df.lo) / (2 * 1.96)
df.to_csv('t1.csv', index=False)
print(len(df), df.zone.value_counts().to_dict(), df.region.value_counts().to_dict())
