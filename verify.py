"""Offline public checks for map review. Standard library quick path, no network or writes.
python -B verify.py --full  adds the pinned scientific Python checks in a disposable copy.
"""
import argparse, csv, hashlib, math, os, shutil, subprocess, sys, tempfile
from pathlib import Path
from fractions import Fraction as F
from itertools import product
ROOT=Path(__file__).resolve().parent
if not __debug__:
    raise SystemExit("Assertions must be enabled. Run without -O or PYTHONOPTIMIZE.")
def rows(name):
    with (ROOT/name).open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))
def close(value,target,eps=1e-7):
    assert math.isfinite(value) and abs(value-float(target))<eps,(value,target)
def checksums():
    seen=set()
    for line in (ROOT/'SHA256SUMS').read_text(encoding='utf8').splitlines():
        key,file=line.split('  ',1)
        p=ROOT/file
        assert file not in seen and p.resolve().is_relative_to(ROOT) and not p.is_symlink()
        assert hashlib.sha256(p.read_bytes()).hexdigest()==key,'Modified or missing: '+file
        seen.add(file)
    assert 'verify.py' in seen and len(seen)>100
    print('PASS archive integrity (%d files)' % len(seen))
    return seen
def example():
    # A symbolic two-class example. An independent, already-known event
    # contributes one unit to N and zero to G. Two additional transitions
    # at the SAME unknown location are A -> B and B -> A.
    # Each has priority inclusion 3/4 and uniform inclusion 1/2.
    def gain(bits):
        return F(1,4)*sum(bits)/(1+sum(bits))
    relaxed=[gain(z) for z in product([0,1],repeat=2)]
    shared=[gain([old==truth for old in 'AB']) for truth in 'AB']
    assert min(relaxed)==0 and max(relaxed)==F(1,6) and set(shared)=={F(1,8)}
    print('TOY  independent transitions [0, 16.67] pp; one reference class [12.50, 12.50] pp.')
def rank(counts,slots):
    p=[0.]*9
    for j in range(8,-1,-1):
        if counts[j]:
            taken=min(counts[j],max(0.,slots));p[j]=taken/counts[j];slots-=taken
    close(slots,0,1.e-6)
    return p
def dot(p,h):
    return math.fsum(a*b for a,b in zip(p,h))
def clustering():
    data=[r for r in rows('A6/data/levels.csv') if r['protocol']=='release']
    assert len(data)==len({(r['group'],r['seed'],r['field']) for r in data})==800
    bound={r['site']:r for r in rows('audit/records/bounds.csv')}
    print('CLUSTERING (pp)      area    shift   within  rematched       sharp range    min labels')
    for s,groups,expected,active in [
        ('H13J',('H13','H13R'),(13.312,11.652,1.660,1.37),201),
        ('H18',('H18',),(6.410,2.837,3.574,3.30),31),
        ('A7',('A7',),(2.065,2.547,-0.482,-0.70),88)]:
        g=shift=within=matched=0.;n=act=0
        sample=[r for r in data if r['group'] in groups]
        assert len(sample)==200*len(groups)
        for row in sample:
            c,a,e=([int(row[f'{letter}_{j}']) for j in range(9)] for letter in 'CAE')
            assert all(0<=i<=j<=k for i,j,k in zip(e,a,c))
            cap=(int(row['core'])+5)//10
            u=min(cap,sum(c))/sum(c) if sum(c) else 0.
            p=rank(c,min(cap,sum(c)))
            q=rank(a,u*sum(a))
            mean=dot(p,a)/sum(a) if sum(a) else 0.
            g+=dot(p,e)-u*sum(e)
            shift+=(mean-u)*sum(e)
            within+=dot(p,e)-mean*sum(e)
            matched+=dot(q,e)-u*sum(e)
            n+=sum(e);act+=sum(c)>cap
        r=bound[s];assert act==active and int(r['N'])==n
        close(g,r['G']);close(g,shift+within)
        values=[100*x/n for x in (g,shift,within,matched)]
        for j,(x,m) in enumerate(zip(values,expected)):close(x,m,.00501 if j==3 else .00051)
        lo,hi=float(r['lo']),float(r['hi'])
        for side in ('lo','hi'):
            close(100*(g+float(r[side+'B']))/(n+float(r[side+'M'])),r[side])
        assert lo<0<hi
        reduction=100*(1-(hi-lo)/(float(r['evHi'])-float(r['evLo'])))
        close(reduction,r['reduction_ev'])
        name={'H13J':'Houston 2013','H18':'Houston 2018','A7':'Augsburg'}[s]
        print(f'{name:<18} {values[0]:7.3f} {values[1]:8.3f} {values[2]:8.3f} {values[3]:8.2f}   [{lo:6.2f},{hi:6.2f}]   {int(r["minPlus"]):9,d}')
    print('PASS 800 refit comparisons; shift + within = area. Rematching changes the allocation.')
    trace=rows('checks/roots.csv')
    assert len(trace)==288
    for s in ('H13J','H18','A7'):
        b=bound[s]
        for side in ('lo','hi'):
            left,right=-1.,1.
            series=[r for r in trace if r['site']==s and r['side']==side]
            assert len(series)==48
            for j,r in enumerate(series):
                assert int(r['step'])==j
                t=(left+right)/2; close(t,r['threshold'],1e-15)
                check=float(b['G'])+float(r['selected_B'])-t*(int(b['N'])+int(r['selected_M']))
                close(check,r['margin'],1e-6)
                if float(r['margin'])>0:left=t
                else:right=t
            close(50*(left+right),b[side],1e-8)
    budgets={(r['site'],r['targetPP']):r for r in rows('audit/records/budget.csv')}
    passes=rows('checks/thresholds.csv')
    assert len(budgets)==21 and len(passes)==42
    assert len({(v['site'],v['targetPP'],v['direction']) for v in passes})==42
    for v in passes:
        r=budgets[v['site'],v['targetPP']];d=v['direction']
        assert d in ('minPlus','minMinus') and int(v['k'])==int(r[d])
        base=float(r['marginLo']) if d=='minPlus' else -float(r['marginHi'])
        close(base,v['base'])
        for j in ['prev','k']:close(base+float(v['prefix_'+j]),v['margin_'+j])
        assert base+float(v['prefix_prev'])<=0<base+float(v['prefix_k'])
    print('PASS six bisection traces and 42 strict crossings conditional on archived sums.')
def supervised():
    sub=[r for r in rows('supervised/observed/trials.csv') if int(r['cap_pct'])==10]
    assert len(sub)==len({(r['seed'],r['field']) for r in sub})==200
    assert max(int(r['candidates']) for r in sub)==42414
    for r in sub:
        assert int(r['candidates'])<=int(r['cap'])==60826
        close(float(r['hits_uniform']),r['N']);close(float(r['hits_priority']),r['N'])
    assert sum(int(r['N'])for r in sub)==598639
    print('PASS supervised Houston 2018: 200/200 pairs fit the 10% cap. Gain is zero.')
def usa():
    blocks=rows('US/records/blocks.csv')
    area=sum(int(r['eligible']) for r in blocks)
    c=[sum(int(r[f's{j}']) for r in blocks) for j in range(9)]
    assert len(blocks)==25 and area==625000000 and sum(c)==92184917
    v=[0]*9;e=v.copy();n=correct=both=0
    for r in rows('US/records/support.csv'):
        x,y,label,score,w=map(int,(r['old'],r['new'],r['ref'],r['score'],r['size']))
        assert y==int(r['c10']);n+=w
        if x!=y:
            v[score]+=w
            if x==label:e[score]+=w
            elif y==label:correct+=w
            else:both+=w
    assert (n,sum(v),sum(e),correct,both)==(559,84,16,37,31)
    k=(area+5)//10;u=k/sum(c)
    p=rank(c,k);q=rank(v,u*sum(v))
    gain=100*(dot(p,e)/sum(e)-u);match=100*(dot(q,e)/sum(e)-u)
    ref=rows('US/results/results.csv')[0];assert ref['subset']=='all'
    close(gain,ref['gain_pp']); close(match,ref['matched_pp'])
    print(f'PASS USA: 84 changes = 16 new + 37 corrections + 31 both wrong. Gain {gain:+.4f} pp, rematched {match:+.4f} pp.')
def brazil():
    with (ROOT/'Brazil/records/H.csv').open(newline='') as f:
        h=[list(map(int,x)) for x in csv.reader(f)]
    n=sum(map(sum,h));cap=(n+5)//10
    assert n==1199992600 and cap==119999260
    points=rows('Brazil/records/ref_counts.csv')
    for j,(a,b,k,events) in enumerate([('A','B',74514669,12),('B','C',19170399,4)]):
        changed=n-(sum(h[0]) if j==0 else sum(row[0] for row in h))
        assert changed==k<cap
        new=sum(int(r['n']) for r in points if r['y']==r[a] and r[a]!=r[b] and int(r['votes'])>=2)
        assert new==events
        print(f'PASS Brazil {a}-{b}: {100*k/n:.2f}% changed, {new} new proxy disagreements. Gain is zero.')
def full(files):
    try:
        import numpy, pandas as pd, sklearn, scipy
    except ImportError:
        raise SystemExit('Install requirements.txt with Python 3.12 for --full.')
    print('Environment',sys.version.split()[0],numpy.__version__,pd.__version__,scipy.__version__,sklearn.__version__)
    env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONUTF8':'1'}
    with tempfile.TemporaryDirectory(prefix='rscheck-') as tmp:
        wd=Path(tmp)
        for name in files:
            (wd/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(ROOT/name,wd/name)
        def run(folder,file,*args):
            print('Checking',folder+'/'+file,flush=True)
            r=subprocess.run([sys.executable,'-B',file,*args],cwd=wd/folder,env=env,
                             stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
            if r.returncode:
                print(r.stdout)
                raise SystemExit('FAIL '+file)
            print('  '+r.stdout.strip().splitlines()[-1][:170])
        def compare(a,b):
            # The archive includes both text and floating-point columns.
            pd.testing.assert_frame_equal(pd.read_csv(wd/a),pd.read_csv(wd/b),check_dtype=False,check_exact=False,atol=1e-8,rtol=1e-9)
        run('cluster','verify.py')
        run('audit','test_math.py')
        run('audit','inversion_review.py')
        run('A6','check.py')
        run('A7','verify_evidence.py','../new_A7')
        for f in (wd/'A7/results').glob('*.csv'):compare(f,'new_A7/'+f.name)
        run('supervised','offline.py')
        run('US','score_us.py','records','fresh')
        run('US','decompose.py','fresh')
        for f in ['levels.csv','results.csv']:compare('US/fresh/'+f,'US/results/'+f)
        run('Brazil','summary.py')
        assert numpy.array_equal(numpy.load(wd/'figures/Figure5/counts_3km.npz')['counts'],
                                 numpy.load(wd/'US/records/counts_3km.npz')['counts'])
        for f in ['design.csv','resplit.csv']:compare('audit/records/'+f,'figures/Figure3/'+f)
        print('PASS full offline checks. No source rasters were opened and no models were trained.')
if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--full',action='store_true')
    flags=args.parse_args()
    manifest=checksums()
    example();clustering();supervised();usa();brazil()
    if flags.full: full(manifest)
    print('ALL REQUESTED CHECKS PASSED')
