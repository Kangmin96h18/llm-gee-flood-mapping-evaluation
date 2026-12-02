import math, json
edges = [-40 + i*(50/256) for i in range(257)]
centres = [(edges[i]+edges[i+1])/2 for i in range(256)]
counts = [1000*math.exp(-(x+20)**2/4) + 900*math.exp(-(x+12)**2/6) for x in centres]
lo, hi = -30.0, -5.0
pos = [1 if v > 0 else 0 for v in counts]
n0s = [math.fsum(counts[:s+1]) for s in range(255)]
n1s = [math.fsum(counts[s+1:]) for s in range(255)]
p0s = [sum(pos[:s+1]) for s in range(255)]
p1s = [sum(pos[s+1:]) for s in range(255)]
m0s = [(math.fsum(counts[i]*centres[i] for i in range(s+1))/n0s[s]) if n0s[s] > 0 else 0.0 for s in range(255)]
m1s = [(math.fsum(counts[i]*centres[i] for i in range(s+1,256))/n1s[s]) if n1s[s] > 0 else 0.0 for s in range(255)]
v0s = [(math.fsum(counts[i]*(centres[i]-m0s[s])**2 for i in range(s+1))/n0s[s]) if n0s[s] > 0 else 0.0 for s in range(255)]
v1s = [(math.fsum(counts[i]*(centres[i]-m1s[s])**2 for i in range(s+1,256))/n1s[s]) if n1s[s] > 0 else 0.0 for s in range(255)]
Js = [(1 + 2*((n0s[s]/(n0s[s]+n1s[s]))*math.log(math.sqrt(v0s[s])) + (n1s[s]/(n0s[s]+n1s[s]))*math.log(math.sqrt(v1s[s])))
       - 2*((n0s[s]/(n0s[s]+n1s[s]))*math.log(n0s[s]/(n0s[s]+n1s[s])) + (n1s[s]/(n0s[s]+n1s[s]))*math.log(n1s[s]/(n0s[s]+n1s[s]))))
      if (lo <= edges[s+1] <= hi and p0s[s] >= 2 and p1s[s] >= 2 and n0s[s] > 0 and n1s[s] > 0 and v0s[s] > 0 and v1s[s] > 0) else None
      for s in range(255)]
valid = [(s, J) for s, J in enumerate(Js) if J is not None]
jmin = min(J for _, J in valid)
sel = [(s, J) for s, J in valid if J <= jmin + 1e-12][0]
print(json.dumps({'n_valid': len(valid), 'split_index': sel[0], 'threshold': edges[sel[0]+1], 'criterion': sel[1], 'jmin': jmin,
                  'first_valid_s': valid[0][0], 'last_valid_s': valid[-1][0]}))
