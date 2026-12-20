#include <hip/hip_runtime.h>
#include <cstdio>
__global__ void k(unsigned long long* o, int iters) {
    unsigned long long prev = __clock64();
    for (int s = 0; s < 16; ++s) {
        for (int i = 0; i < iters; ++i) asm volatile("" ::: "memory");
        unsigned long long now = __clock64();
        o[s*2+0] = prev; o[s*2+1] = now;
        prev = now;
    }
}
int main(){
  unsigned long long* p; hipMalloc(&p,32*8);
  k<<<1,1>>>(p, 200000); hipDeviceSynchronize();
  unsigned long long h[32]; hipMemcpy(h,p,32*8,hipMemcpyDeviceToHost);
  unsigned long long mx=0; int wraps=0;
  for (int i=0;i<16;++i){
    unsigned long long a=h[i*2], b=h[i*2+1];
    printf("  %2d  %12llu -> %12llu   %s%llu\n", i, a, b, b<a?"WRAP ":"", b<a? b + (1ULL<<20) - a : b-a);
    if (b>mx) mx=b; if (b<a) ++wraps;
  }
  printf("max seen = %llu   2^20=%llu   2^32=%llu   wraps=%d\n", mx, 1ULL<<20, 1ULL<<32, wraps);
  return 0; }
