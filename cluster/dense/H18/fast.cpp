// FMVDC sweep, zero-based labels, row-major data. All sums are accumulated
// in image order; one normalized column score per occupied class.
#include <cmath>
#include <algorithm>
#include <vector>
using namespace std;
constexpr int k=20;
extern "C" int sweep(const double*H,const double*L,double a,const double*G,
 unsigned char*y,int polish,int n,double*A,double*C,double*W){
 double totals[24]={},root[24],plus[24],base[24],B[24][24]={};
 int N[24]={};
 for(int t=0;t<k;t++)copy(G+t*k,G+t*k+k,B[t]);
 for(int i=0;i<n;i++){
   double w[24]={};
   for(int t=0;t<k;t++){
    double z=(1-a)*H[k*i+t]+a*L[k*i+t];
    #pragma omp simd
    for(int j=0;j<24;j++)w[j]=fma(z,B[t][j],w[j]);
   }
   int p=y[i];N[p]++;totals[p]+=w[p];copy(w,w+24,W+i*24);
 }
 auto update=[&](int p){
    root[p]=sqrt(double(N[p]));plus[p]=sqrt(N[p]+1.);base[p]=totals[p]/root[p];
 };
 for(int j=0;j<k;j++){if(N[j]==0)return -1;update(j);}
 int moves=0;
 for(int i=0;i<n;i++){
   auto w=W+i*24;int p=y[i],q=p;
   if(N[p]>1){
    double rem=(totals[p]-w[p])/sqrt(N[p]-1.)-base[p];
    double best=polish?0:1e-12;double vals[24];
    #pragma omp simd
    for(int j=0;j<k;j++)vals[j]=rem+(totals[j]+w[j])/plus[j]-base[j];
    for(int j=0;j<k;j++)if(j!=p&&vals[j]>best+(polish?5e-13:0.)){q=j;best=vals[j];}
    if(p!=q){moves++;y[i]=q;N[p]--;N[q]++;totals[p]-=w[p];totals[q]+=w[q];update(p);update(q);}
   }
   for(int j=0;j<k;j++){A[q*k+j]+=H[i*k+j];C[q*k+j]+=L[i*k+j];}
 }
 for(int j=0;j<k;j++)for(int l=0;l<k;l++){A[j*k+l]/=root[j];C[j*k+l]/=root[j];}
 return moves;
}
