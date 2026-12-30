// Compare the native AVX2 precession with a unit-quaternion action.
// One thread. Only the vectorized LLG substep is replaced.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <immintrin.h>
#include "othello8.h"

static int mode;
static unsigned long long calls;
static void lift_step(__m256 x, __m256 y, __m256 z, __m256 a, __m256 b, __m256 c,
                      __m256 &u, __m256 &v, __m256 &w) {
    if (!mode) return;
    ++calls;
    const auto one = _mm256_set1_ps(1.f);
    const auto scale = _mm256_set1_ps(float(mode)) / _mm256_sqrt_ps(one+a*a+b*b+c*c);
    a *= scale; b *= scale; c *= scale;
    const auto f = scale*scale - (a*a+b*b+c*c);
    const auto d = a*x+b*y+c*z;
    const auto two = _mm256_set1_ps(2.f);
    u = f*x + two*(a*d+scale*(b*z-c*y));
    v = f*y + two*(b*d+scale*(c*x-a*z));
    w = f*z + two*(c*d+scale*(a*y-b*x));
}

#include "lift_probe.h"
using namespace marsv4::othello8;
using namespace marsv4::cpu;

int main(int argc, char** argv) {
    assert(argc==2);
    InitHostGeoTables();
    CpuV4Model net;
    net.Load(argv[1]);
    std::string p;
    int checks=0, moves=0, signs=0;
    float maxdiff=0, maxsign=0;
    while (std::cin >> p) {
        auto st = Othello8State::Initial();
        for (int j=0;j<32;j+=2) st=st.Apply(p[j]-'a'+8*(p[j+1]-'1'));
        for (int stop=4;stop<=9;++stop) {
            float z[3][65]={};
            int top[3]={-1,-1,-1};
            for (int k=0;k<3;++k) {
                mode = k==2 ? -1 : k;
                CpuV4Model::DumpTap tap{};
                tap.stop=stop;
                tap.logits=z[k];
                net.Eval(st,1.f,&tap);
                for (int j=0;j<64;++j) if ((st.LegalMask()>>j)&1) {
                    assert(std::isfinite(z[k][j]));
                    if(top[k]<0 || z[k][j]>z[k][top[k]]) top[k]=j;
                    if(k==1) maxdiff=std::max(maxdiff,std::abs(z[1][j]-z[0][j]));
                    if(k==2) maxsign=std::max(maxsign,std::abs(z[2][j]-z[1][j]));
                }
            }
            assert(top[0]>=0);
            moves += top[0]!=top[1];
            signs += top[1]!=top[2];
            ++checks;
        }
    }
    assert(checks==768*6 && calls>0);
    std::cout<<"checks,vector_calls_both_lifts,native_move_diff,sign_move_diff,max_native_logit_diff,max_sign_logit_diff\n"
             <<checks<<','<<calls<<','<<moves<<','<<signs<<','<<maxdiff<<','<<maxsign<<'\n';
}
