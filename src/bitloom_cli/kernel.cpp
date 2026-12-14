// Portable reference. Each tile holds up to 512 rows of 64-value groups.
#include <cstdint>
#include <cmath>
#if defined(__AVX2__)
#include <immintrin.h>
// Expand a plane byte in storage order. Four lookups produce 8 parallel codes.
struct Expand {
    uint64_t values[256]{};
    constexpr Expand() {
        for(int b=0;b<256;b++)
            for(int i=0;i<8;i++)
                values[b] |= uint64_t((b>>(7-i))&1)<<(8*i);
    }
};
static constexpr Expand bits8{};
template<int B> static void vector_eval(int count,int width,int start,int rows,
 const uint8_t *base,const uint8_t *extra,const float *lut,const float *scale,
 const float *x,float *out) {
    const auto lo=_mm256_loadu_ps(lut);
    const auto hi=B==4?_mm256_loadu_ps(lut+8):lo;
    const int plane=count/8;
    for(int r=start;r<start+rows;r++){
        auto sum=_mm256_setzero_ps();
        for(int j=0;j<width;j+=8){
            const int i=(r*width+j)/8;
            uint64_t q=(bits8.values[base[i]]<<2) | (bits8.values[base[i+plane]]<<1) |
                       bits8.values[base[i+2*plane]];
            if constexpr(B==4) q=(q<<1)|bits8.values[extra[i]];
            auto ids=_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(q));
            auto vals=_mm256_permutevar8x32_ps(lo,ids);
            if constexpr(B==4)
                vals=_mm256_blendv_ps(vals,_mm256_permutevar8x32_ps(hi,ids),
                                     _mm256_castsi256_ps(_mm256_slli_epi32(ids,28)));
            vals=_mm256_mul_ps(vals,_mm256_set1_ps(scale[i/8]));
            if(x) sum=_mm256_add_ps(sum,_mm256_mul_ps(vals,_mm256_loadu_ps(x+j)));
            else _mm256_storeu_ps(out+(r-start)*width+j,vals);
        }
        if(x){
            auto s=_mm_add_ps(_mm256_castps256_ps128(sum),_mm256_extractf128_ps(sum,1));
            s=_mm_hadd_ps(s,s);
            out[r-start]=_mm_cvtss_f32(_mm_hadd_ps(s,s));
        }
    }
}
#endif

template<int B> static void eval(int count,int width,int start,int rows,
 const uint8_t *base,const uint8_t *extra,const uint8_t *mid,const uint8_t *low,
 const float *lut,const float *scale,const float *x,float *out){
 int plane=count/8;
 int offset=0;
 // In mode 46 low holds one flag per group. mid holds selected groups only.
 if constexpr(B==46)
    for(int g=0;g<start*(width/64);g++) offset+=16*low[g];
 for(int r=start;r<start+rows;r++){
    float sum=0;
    for(int j=0;j<width;j+=8){
       int i=(r*width+j)/8;
       unsigned a=base[i],b=base[plane+i],c=base[2*plane+i],d=B>=4?extra[i]:0;
       float s=scale[i/8];
       for(int k=0;k<8;k++){
          int q=(((a>>(7-k))&1)<<2)|(((b>>(7-k))&1)<<1)|((c>>(7-k))&1);
          if(B>=4) q=q*2+((d>>(7-k))&1);
          if constexpr(B==46) {
              if(low[i/8]) q=16+q*4+((mid[offset+k/4]>>(6-2*(k%4)))&3);
          }
          else if(B>=6) q=q*4+((mid[2*i+k/4]>>(6-2*(k%4)))&3);
          if(B==8) q=q*4+((low[2*i+k/4]>>(6-2*(k%4)))&3);
          float v=lut[q]*s;
          if(x)sum+=v*x[j+k];else out[(r-start)*width+j+k]=v;
       }
       if constexpr(B==46) offset+=2*low[i/8];
    }
    if(x)out[r-start]=sum;
 }
}
extern "C" void decode(int bits,int count,int width,int start,int rows,
 const uint8_t *base,const uint8_t *extra,const uint8_t *mid,const uint8_t *low,
 const float *lut,const float *scale,const float *x,float *out){
 #if defined(__AVX2__)
 if(bits==4)return vector_eval<4>(count,width,start,rows,base,extra,lut,scale,x,out);
 if(bits==3)return vector_eval<3>(count,width,start,rows,base,extra,lut,scale,x,out);
 #endif
 #define RUN(B) case B: eval<B>(count,width,start,rows,base,extra,mid,low,lut,scale,x,out);break
 switch(bits){RUN(3);RUN(4);RUN(6);RUN(8);RUN(46);}
}
