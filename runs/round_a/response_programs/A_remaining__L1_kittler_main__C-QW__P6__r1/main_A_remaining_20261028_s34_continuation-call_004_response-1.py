import math

TIE_TOL = 1e-12
STATE = [42]

def rnd():
    STATE[0] = (1103515245*STATE[0] + 12345) & 0x7FFFFFFF
    return STATE[0] / 0x7FFFFFFF

def randint(a, b):
    return a + int(rnd()*(b-a+1)) % (b-a+1)

def uniform(a, b):
    return a + rnd()*(b-a)

def choice(seq):
    return seq[randint(0, len(seq)-1)]

def cum_edges(start, widths):
    e = [0.0]*(len(widths)+1)
    e[0] = start
    for i in range(len(widths)):
        e[i+1] = e[i] + widths[i]
    return e

def criterion_value(p0, p1, var0, var1):
    sig0 = math.sqrt(var0)
    sig1 = math.sqrt(var1)
    return (1.0 + 2.0*(p0*math.log(sig0) + p1*math.log(sig1))
            - 2.0*(p0*math.log(p0) + p1*math.log(p1)))

def exact_split_stats(counts, d, lo, hi):
    n = sum(counts[lo:hi])
    mean = sum(counts[i]*d[i] for i in range(lo, hi))/n
    var = sum(counts[i]*(d[i]-mean)*(d[i]-mean) for i in range(lo, hi))/n
    return n, var

def usable(var0, var1):
    return var0 > 0.0 and var1 > 0.0 and math.isfinite(var0) and math.isfinite(var1)

def kittler(edges, counts):
    b = len(counts)
    if b < 1 or len(edges) != b+1:
        return ('INVALID_INPUT', None, None, None)
    for i in range(b):
        if not edges[i] < edges[i+1]:
            return ('INVALID_INPUT', None, None, None)
    for c in counts:
        if c < 0.0:
            return ('INVALID_INPUT', None, None, None)
    centers = [edges[i] + 0.5*(edges[i+1]-edges[i]) for i in range(b)]
    total = sum(counts)
    if not total > 0.0:
        return ('NO_VALID_SPLIT', None, None, None)
    gmean = sum(c*x for c, x in zip(counts, centers))/total
    d = [x-gmean for x in centers]
    l_n=[0.0]*b; l_1=[0.0]*b; l_2=[0.0]*b; l_p=[0]*b
    n=0.0; s1=0.0; s2=0.0; p=0
    for i in range(b):
        c=counts[i]
        if c>0.0:
            p+=1
        n+=c; dd=d[i]; s1+=c*dd; s2+=c*dd*dd
        l_n[i]=n; l_1[i]=s1; l_2[i]=s2; l_p[i]=p
    r_n=[0.0]*b; r_1=[0.0]*b; r_2=[0.0]*b; r_p=[0]*b
    n=0.0; s1=0.0; s2=0.0; p=0
    for i in range(b-1,-1,-1):
        c=counts[i]
        if c>0.0:
            p+=1
        n+=c; dd=d[i]; s1+=c*dd; s2+=c*dd*dd
        r_n[i]=n; r_1[i]=s1; r_2[i]=s2; r_p[i]=p
    best_s=None; best_j=None; min_j=None
    for s in range(b-1):
        if l_p[s] < 2 or r_p[s+1] < 2:
            continue
        n0=l_n[s]; n1=r_n[s+1]
        m0=l_1[s]/n0; var0=l_2[s]/n0 - m0*m0
        m1=r_1[s+1]/n1; var1=r_2[s+1]/n1 - m1*m1
        if not usable(var0, var1):
            n0, var0 = exact_split_stats(counts, d, 0, s+1)
            n1, var1 = exact_split_stats(counts, d, s+1, b)
            if not usable(var0, var1):
                continue
        try:
            j = criterion_value(n0/total, n1/total, var0, var1)
        except (ValueError, OverflowError):
            continue
        if not math.isfinite(j):
            continue
        if best_s is None:
            best_s=s; best_j=j; min_j=j
        elif j < min_j:
            min_j = j
            if best_j > min_j + TIE_TOL:
                best_s=s; best_j=j
    if best_s is None:
        return ('NO_VALID_SPLIT', None, None, None)
    n0, var0 = exact_split_stats(counts, d, 0, best_s+1)
    n1, var1 = exact_split_stats(counts, d, best_s+1, b)
    j = best_j
    if usable(var0, var1):
        try:
            jx = criterion_value(n0/total, n1/total, var0, var1)
            if math.isfinite(jx):
                j = jx
        except (ValueError, OverflowError):
            pass
    return ('OK', best_s, float(edges[best_s+1]), j)

def reference(edges, counts):
    b = len(counts)
    centers = [0.5*(edges[i]+edges[i+1]) for i in range(b)]
    total = sum(counts)
    if total <= 0:
        return ('NO_VALID_SPLIT', None, None, None)
    Js = [None]*(b-1)
    for s in range(b-1):
        c0 = counts[:s+1]; x0 = centers[:s+1]
        c1 = counts[s+1:]; x1 = centers[s+1:]
        if sum(1 for c in c0 if c > 0) < 2:
            continue
        if sum(1 for c in c1 if c > 0) < 2:
            continue
        n0 = sum(c0); n1 = sum(c1)
        m0 = sum(c*x for c, x in zip(c0, x0))/n0
        m1 = sum(c*x for c, x in zip(c1, x1))/n1
        v0 = sum(c*(x-m0)*(x-m0) for c, x in zip(c0, x0))/n0
        v1 = sum(c*(x-m1)*(x-m1) for c, x in zip(c1, x1))/n1
        if v0 <= 0 or v1 <= 0:
            continue
        Js[s] = criterion_value(n0/total, n1/total, v0, v1)
    cands = [(s, j) for s in range(b-1) for j in [Js[s]] if j is not None]
    if not cands:
        return ('NO_VALID_SPLIT', None, None, None)
    jmin = min(j for _, j in cands)
    for s, j in cands:
        if j <= jmin + TIE_TOL:
            return ('OK', s, float(edges[s+1]), j)

def run_tests():
    mismatch = 0
    for t in range(400):
        b = randint(2, 12)
        widths = [choice([0.5, 1.0, 2.0, uniform(0.01, 5.0)]) for _ in range(b)]
        e = cum_edges(uniform(-50, 50), widths)
        style = randint(0, 3)
        if style == 0:
            cnts = [float(choice([0, 0, 1, 2, 3, 5])) for _ in range(b)]
        elif style == 1:
            cnts = [uniform(0, 10) for _ in range(b)]
        elif style == 2:
            cnts = [0.0]*b
            cnts[randint(0, b-1)] = uniform(1, 9)
            cnts[randint(0, b-1)] = uniform(1, 9)
        else:
            cnts = [float(choice([0, 0, 0, 1, 4])) for _ in range(b)]
            cnts[randint(0, b-1)] = uniform(0.1, 3)
        r1 = kittler(e, cnts)
        r2 = reference(e, cnts)
        if r1[0] != r2[0] or r1[1] != r2[1]:
            mismatch += 1
            print('SEL MISMATCH', b, cnts, r1, r2)
        elif r1[0] == 'OK':
            if abs(r1[2]-r2[2]) > 1e-12 or abs(r1[3]-r2[3]) > 1e-9:
                mismatch += 1
                print('VAL MISMATCH', b, cnts, r1, r2)
    print('random mismatches =', mismatch)
    print('check1:', kittler([0,1,2,3,4],[1,2,3,4]))
    print('refcheck1:', reference([0,1,2,3,4],[1,2,3,4]))
    print('zeros:', kittler([0,1,2,3],[0,0,0]))
    print('b1:', kittler([0,1],[5]))
    print('b2:', kittler([0,1,2],[3,4]))
    print('zero-between:', kittler([0,1,2,3],[3,0,3]))
    print('tie:', kittler([0,1,2,3,4,5,6],[1,1,0,0,1,1]))
    print('neg:', kittler([0,1,2],[-1,2]))
    print('len:', kittler([0,1,2],[1,2,3]))
    big_e = [float(i) for i in range(20001)]
    big_c = [math.exp(-0.5*((i-6000)/800.0)**2)*100 + math.exp(-0.5*((i-14000)/1200.0)**2)*100 for i in range(20000)]
    r = kittler(big_e, big_c)
    r2 = reference(big_e, big_c)
    print('big:', r[0], r[1], r[3], 'ref:', r2[1], r2[3], 'dJ:', abs(r[3]-r2[3]))

run_tests()