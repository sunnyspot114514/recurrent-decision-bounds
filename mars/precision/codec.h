#pragma once
#include <cmath>
#include <algorithm>
#include <immintrin.h>
namespace wire {
struct Mode {const char* name; int channels, first, second, extra=0, subset=0;};
inline Mode mode{"fp",0,0,0};
inline int region(int i){return ((i>>2)&1)|((i>>4)&2);}
inline float sign(float a){return a<0?-1.f:1.f;}
inline int encode(float u,int b){return std::clamp(int((u+1.f)*float(1<<(b-1))),0,(1<<b)-1);}
inline float decode(int u,int b){return (u+0.5f)/float(1<<(b-1))-1.f;}
struct V{float x,y,z;};
inline V quant(V v,int bits){
 if(mode.channels==0) return v;
 if(bits==0) return {0,0,0};
 float x=v.x,y=v.y,z=v.z;
 if(mode.channels==2){
   const float scale=1.f/(std::abs(x)+std::abs(y)+std::abs(z));
   x*=scale;y*=scale;
   if(z<0){float ox=x;x=(1-std::abs(y))*sign(ox);y=(1-std::abs(ox))*sign(y);}
 }
 const auto q=[bits](float a){
   if(bits<=23)return decode(encode(a,bits),bits);
   const double scale=std::ldexp(1.,bits-1);
   const double index=std::clamp(std::floor(double(a+1.f)*scale),0.,2.*scale-1.);
   return float((index+.5)/scale-1.);
 };
 x=q(x);y=q(y);
 if(mode.channels==2){
   z=1-std::abs(x)-std::abs(y);
   float f=std::max(0.f,-z);
   x-=sign(x)*f;y-=sign(y)*f;
 } else z=q(z);
 const float inv=1.f/std::sqrt(x*x+y*y+z*z);
 return {x*inv,y*inv,z*inv};
}
struct Messages{
 alignas(32) float a[4][3][64];
 Messages(const float*x,const float*y,const float*z,int stage){
   int b=stage?mode.second:mode.first;
   for(int j=0;j<64;++j){
     V p{x[j],y[j],z[j]},lo=quant(p,b),hi=mode.extra?quant(p,b+mode.extra):lo;
     for(int dest=0;dest<4;++dest){
        int rel=region(j)^dest;
        V msg=rel==0?p:((mode.subset>>rel)&1?hi:lo);
        a[dest][0][j]=msg.x;a[dest][1][j]=msg.y;a[dest][2][j]=msg.z;
     }
   }
 }
};
}
