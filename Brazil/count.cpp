#include <cstdint>
using u8=uint8_t;using i64=int64_t;
constexpr int w=60002;
inline int agree(const u8* a){
 int n=0;
 for(int i=-1;i<=1;++i)for(int j=-1;j<=1;++j)n+=(a[0]==a[i*w+j]);
 return n;
}
extern "C" void count(u8* a,u8* b,u8* c,int nr,i64* hist){
 #pragma omp parallel num_threads(4)
 {
  i64 local[100]={};
  #pragma omp for
  for(int i=1;i<=nr;++i)for(int j=1;j<w-1;++j){
    int k=i*w+j;
    if(!a[k]||!b[k]||!c[k])continue;
    bool ok=true;
    for(int p=-1;p<=1;++p)for(int q=-1;q<=1;++q){
      int s=k+p*w+q;
      ok &= (a[s]!=0)&&(b[s]!=0)&&(c[s]!=0);
    }
    if(!ok)continue;
    int f=a[k]==b[k]?0:agree(a+k);
    int g=b[k]==c[k]?0:agree(b+k);
    ++local[10*f+g];
  }
  #pragma omp critical
  {for(int k=0;k<100;++k)hist[k]+=local[k];}
 }
}
