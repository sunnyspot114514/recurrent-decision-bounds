// Same step probes and legal readouts as Sections 14-16.
#include "othello8.h"
#include "probe.h"
#include <iostream>
#include <iomanip>
#include <sstream>
#include <cassert>
#include <cfenv>
using namespace marsv4::othello8;
using namespace marsv4::cpu;
static CpuV4Model model;
static bool exhaustive;
static thread_local int bits,mask;
static thread_local double maxerr;
void quantize(int t,float* s,int D){
    if(t==0 || !(mask & (1<<(t-1)))) return;
    float scale=float(1<<bits);
    for(int i=0;i<D*64;i++){
        float q=std::nearbyint(s[i]*scale)/scale;
        maxerr=std::max(maxerr,std::abs(double(s[i])-q));
        s[i]=q;
    }
}
std::string audit(int id,const std::string& seq){
    auto st=Othello8State::Initial();
    assert(seq.size()>=32 && std::fegetround()==FE_TONEAREST);
    for(int j=0;j<32;j+=2){
        int sq=seq[j]-'a'+8*(seq[j+1]-'1');
        assert(st.LegalMask()>>sq&1);
        st=st.Apply(sq);
    }
    auto legal=st.LegalMask();
    std::ostringstream out;
    out<<std::setprecision(9);
    for(int t=3;t<=9;t++){
        auto run=[&](int p,int m){
            bits=p;mask=m;maxerr=0;
            float z[65]={};
            CpuV4Model::DumpTap tap{};tap.logits=z;tap.stop=t;tap.probe=quantize;
            model.Eval(st,1.f,&tap);
            assert(maxerr<=.5/(1<<p));
            out<<id<<','<<t<<','<<p<<','<<m<<','<<legal<<','<<maxerr;
            for(int a=0;a<64;a++)if(legal>>a&1){
                assert(std::isfinite(z[a]));
                out<<','<<z[a];
            }
            out<<'\n';
        };
        run(0,0);
        if(exhaustive){
            for(int p:{8,12})for(int m=1;m<(1<<t);m++)run(p,m);
            continue;
        }
        for(int p:{4,6,8,10,12,16,20}){
            std::vector<int> masks={4,1<<(t-1),(1<<t)-1,((1<<t)-1)&~7};
            if(p==8||p==12)for(int k=1;k<=t;k++)masks.push_back((1<<k)-1);
            std::sort(masks.begin(),masks.end());
            int last=0;
            for(int m:masks)if(m!=last){run(p,m);last=m;}
        }
    }
    return out.str();
}
int main(int argc,char** argv){
    exhaustive=argc>1;
    int n=exhaustive?64:768;
    InitHostGeoTables();model.Load("weights/marsv4_champion.mars");
    assert(model.sp.K1==3&&model.sp.K2==6&&model.sp.H==24);
    std::string s;std::getline(std::cin,s);
    std::vector<std::string> seq,rows(n);
    while(std::getline(std::cin,s))seq.push_back(s);
    assert(seq.size()==3172);
    #pragma omp parallel for schedule(dynamic)
    for(int i=0;i<n;i++)rows[i]=audit(i+2404,seq[i+2404]);
    for(auto &r:rows)std::cout<<r;
}
