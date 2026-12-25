"""After verifying the 2021 primary-label totals, inspect leave-one-event-out sensitivity.
This is an exploratory influence diagnostic, not a confidence interval.
It holds both policies and candidate lists fixed.
"""
from fractions import Fraction as F
candidates=[3787076,8174868,12307062,12726785,14005151,15350914,6521578,5156579,14154904]
errors=[2,1,1,3,4,3,0,1,1]
capacity=62500000
q=F(capacity,sum(candidates))
p3=F(capacity-sum(candidates[4:]),candidates[3])
assert 0<p3<1
a=[0]*3+[p3]+[1]*5
events=[prob for prob,count in zip(a,errors) for k in range(count)]
n=len(events);g=sum(events)-n*q
loo=[100*(g-prob+q)/(n-1)for prob in events]
print('Fixed policies, leave out one observed new error at a time')
print('Events',n,'with priority probabilities 0, p3, 1:',events.count(0),events.count(p3),events.count(1))
print('Priority inclusion at cutoff:',str(p3))
print('Original gain in pp:',float(100*g/n))
print('Influence range in pp:',float(min(loo)),float(max(loo)))
print('Positive after omission:',sum(x>0 for x in loo),'of',n)
