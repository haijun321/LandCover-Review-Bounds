// Lloyd with a safe lower bound on distance to any alternative center.
// Upper/lower gap consumes at most twice the largest center movement.
// Recompute full nearest-center and mean checks in Python afterwards.
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
constexpr int M=36,D=144;
inline double ds(const double *a,const double *b){
  double v=0;
  #pragma omp simd reduction(+:v)
  for(int i=0;i<D;++i){double q=a[i]-b[i];v+=q*q;}
  return v;
}
extern "C" int solve(double *X,double *C,int n,int *label){
 double sums[M*D]={},ct[M]={},budget=0; vector<double> gap(n);
 for(int it=1;it<=2000;++it){
  int moves=0;
  for(int i=0;i<n;++i){
   if(it>1&&gap[i]>budget+1.e-9)continue;
   double* x=X+i*D;double a=1.e300,b=1.e300;int p=-1;
   for(int j=0;j<M;++j){
    double v=ds(x,C+j*D);
    if(v<a){b=a;a=v;p=j;}else b=min(b,v);
   }
   gap[i]=budget+sqrt(b)-sqrt(a);
   int j=label[i];if(j==p)continue;
   label[i]=p;moves++;ct[p]++;
   for(int t=0;t<D;++t)sums[p*D+t]+=x[t];
   if(j>=0){ct[j]--;for(int t=0;t<D;++t)sums[j*D+t]-=x[t];}
  }
  if(!moves)return it;
  double shift=0;
  for(int j=0;j<M;++j){
   if(!ct[j])return -1;
   double c[D];for(int l=0;l<D;++l)c[l]=sums[j*D+l]/ct[j];
   shift=max(shift,ds(c,C+j*D));copy(c,c+D,C+j*D);
  }
  budget+=2*sqrt(shift);
 }
 return 0;
}
