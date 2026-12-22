#include <stddef.h>
#define M 16
#define K 128
#define N 32
#define TILE 32
#define SPLITS 2
#define RANK 0
static void product(const float *restrict a,const float *restrict b,float *restrict c,int width,int cols,int splits) {
 for(int i=0;i<M;i++) for(int j=0;j<cols;j++) c[i*cols+j]=0;
 for(int s=0;s<splits;s++) for(int jb=0;jb<cols;jb+=TILE)
 for(int i=0;i<M;i++) {
   float partial[TILE]={0};
   for(int p=width*s/splits;p<width*(s+1)/splits;p++)
    for(int j=jb;j<cols && j<jb+TILE;j++) partial[j-jb]+=a[i*width+p]*b[p*cols+j];
   for(int j=jb;j<cols && j<jb+TILE;j++) c[i*cols+j]+=partial[j-jb];
 }
}
void hf_kernel(const float*a,const float*b,const float*right,float*c) {
#if RANK
 float temp[M*RANK]; product(a,b,temp,K,RANK,1); product(temp,right,c,RANK,N,1);
#else
 product(a,b,c,K,N,SPLITS);
#endif
}
