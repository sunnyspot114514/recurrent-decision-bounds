#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <memory>
#include <numeric>
#include <random>
#include <vector>
static int stop=-1,dim,stride,depth;
static float* state;
static std::vector<float> noise;
static float amp;
void enter(float* x,int d,int n,int& k) {
    dim=d; stride=n; state=x; depth=k;
    if(stop<0) return;
    k=stop;
    if(amp) for(int c=0;c<d;c++) for(int j=0;j<121;j++)
        x[c*n+j]+=amp*noise[c*121+j];
}
#include "pdec_v3_fast.h"
#include "s8_spinorflow_fast.h"

template<class E> void collect(E& ev,int kp,int kc,const char* file) {
    std::mt19937 rng(731907);
    auto f=fopen(file,"wb"); assert(f);
    for(int i=0;i<512;i++) {
        uint8_t ct[121]; std::fill_n(ct,121,2);
        for(int t=0;t<16;t++){
            int j; do j=rng()%121; while(ct[j]!=2);
            ct[j]=t%2;
        }
        float ref[121],z[121],v,m;
        stop=-1; state=nullptr;
        ev.Run(ct,nullptr,kp,kc,ref,&v,&m,nullptr);
        assert(state && depth>=2);
        if(!i) {
            printf("%s dim %d depth %d\n",file,dim,depth); fflush(stdout);
            int header[]={512,depth+1,5,105,dim+1};
            fwrite(header,4,5,f);
        }
        std::mt19937 gen(12132+i);
        noise.resize(dim*121);
        for(auto& x:noise) x=(gen()&1)?1:-1;
        for(stop=0;stop<=depth;stop++) for(float a:{0.f,.25f,-.25f,.75f,-.75f}){
            amp=a;
            ev.Run(ct,nullptr,kp,kc,z,&v,&m,nullptr);
            std::vector<float> row;
            for(int j=0;j<121;j++) if(ct[j]==2){
                if(stop==depth && !amp) assert(ref[j]==z[j]);
                row.push_back(z[j]);
                for(int c=0;c<dim;c++) row.push_back(state[c*stride+j]);
            }
            assert(fwrite(row.data(),4,row.size(),f)==row.size());
        }
    }
    fclose(f);
}
int main(int argc,char** argv){
    assert(argc==3);
    auto a=std::make_shared<pdec3fast::FastModelData>();
    a->Load(argv[1],11,11);
    pdec3fast::PdecV3FastEvaluator x(a,"s7");
    collect(x,a->mdl.cfg.K_pde,a->mdl.cfg.K_cat,"s7.bin");
    auto b=std::make_shared<s8fast::FastS8Model>();
    b->Load(argv[2],11,11);
    s8fast::S8FastEvaluator y(b,"s8");
    collect(y,b->K_pde,b->K_cat,"s8.bin");
}
