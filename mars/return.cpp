// Instrument only Scur. Keep board, links, features, S0 and policy fixed.
#include "othello8.h"
#include "probe.h"
#include <array>
#include <iostream>
#include <random>
#include <sstream>
#include <cassert>
using namespace marsv4::othello8;
using namespace marsv4::cpu;
using V=std::vector<double>;
static CpuV4Model model;
static int dim=24;
static thread_local int stop_at=9;
static std::string mode;
static std::vector<V> validation;
static thread_local V coef;
static thread_local std::vector<V> basis,trace;
void probe(int t,float *s,int D){
    if(t==0 && !coef.empty()){
        for(int h=0;h<D/3;h++)for(int sq=0;sq<64;sq++){
            int a=h*192+sq;
            double v[3]={},norm=0;
            for(int j=0;j<3;j++){
                int i=a+j*64;
                for(int k=0;k<dim;k++)v[j]+=coef[k]*basis[k][i];
                norm+=v[j]*v[j];
            }
            if(norm==0)continue;
            double r=sqrt(norm);
            for(int j=0;j<3;j++){
                int i=a+j*64;
                s[i]=cos(r)*s[i]+sin(r)/r*v[j];
            }
        }
    }
    trace.emplace_back(s,s+D*64);
}
int winner(const V& z,uint64_t mask){
    int w=-1;
    for(int i=0;i<64;i++)if((mask>>i&1)&&(w<0||z[i]>z[w]))w=i;
    return w;
}
V run(Othello8State st,V x){
    coef=x; trace.clear();
    float z[65]={};
    CpuV4Model::DumpTap tap{};tap.stop=stop_at; tap.logits=z;tap.probe=probe;
    model.Eval(st,1.f,&tap);
    assert(int(trace.size())==stop_at+1);
    return V(z,z+64);
}
double dot(const V&a,const V&b){
    double s=0;for(int i=0;i<int(a.size());i++)s+=a[i]*b[i];return s;
}
std::string test(int id,const std::string& line){
    auto st=Othello8State::Initial();
    auto move=[&](int i){return line[i]-'a'+8*(line[i+1]-'1');};
    for(int i=0;i<32;i+=2)st=st.Apply(move(i));
    auto mask=st.LegalMask();
    stop_at=9;auto final=run(st,{});
    assert(winner(final,mask)==move(33));
    stop_at=3;auto z=run(st,{});
    int a=winner(z,mask), b=winner(z,mask^(1ULL<<a));
    assert(b>=0);
    auto init=trace[0];int N=init.size();
    std::mt19937_64 rng(76127+id);
    std::normal_distribution<double> gauss;
    basis.assign(dim,V(N));
    for(int h=0;h<model.sp.H;h++)for(int sq:{a,b}){
        int i=h*192+sq;
        V& v=basis[h%dim];
        double d=0,l=0;
        for(int j=i;j<i+192;j+=64){v[j]=gauss(rng);d+=init[j]*v[j];l+=init[j]*init[j];}
        for(int j=i;j<i+192;j+=64)v[j]-=init[j]*d/l;
    }
    for(auto&v:basis){double n=sqrt(dot(v,v));assert(n>0);for(auto&x:v)x/=n;}
    std::ostringstream out;out.precision(10);
    for(int t:{3,9}){
        stop_at=t;
        auto clean=t==3?z:final;
        int w=winner(clean,mask);
        std::vector<V> diff;
        for(int j=0;j<(mode=="fit"?24:4);j++){
            V x(24);
            if(mode=="fit")x[j]=1;else x=validation.at(4*id+j);
            assert(std::abs(dot(x,x)-1)<1e-8);
            for(double r: mode=="fit"?V{.025}:V{.1,.5,1.}){
                V e=x;for(auto&k:e)k*=r;
                auto plus=run(st,e);auto v=trace.back();auto u=trace.front();
                for(auto&k:e)k=-k;
                auto minus=run(st,e);
                for(int i=0;i<N;i++){
                    v[i]=(v[i]-trace.back()[i])/(2*r);
                    u[i]=(u[i]-trace.front()[i])/(2*r);
                }
                double sensitivity=0;
                out<<id<<','<<t<<','<<j;
                for(int k=0;k<64;k++)if(k!=w&&(mask>>k&1)){
                    double d=((plus[w]-plus[k])-(minus[w]-minus[k]))/(2*r);
                    sensitivity=std::max(sensitivity,std::abs(d));
                    if(mode=="fit")out<<','<<d;
                    if(mode=="fit"&&t==9&&j==0)out<<','<<clean[w]-clean[k];
                }
                if(mode=="fit"){
                    if(t==3){
                        diff.push_back(v);
                        for(auto& d:diff)out<<','<<dot(v,d);
                    }
                }else{
                    auto gap=[&](const V& l){return l[w]-l[winner(l,mask^(1ULL<<w))];};
                    out<<','<<r<<','<<sqrt(dot(v,v)/dot(u,u))<<','<<sensitivity<<','<<w<<','<<winner(plus,mask)<<','<<winner(minus,mask)<<','<<gap(clean)<<','<<gap(plus)<<','<<gap(minus);
                }
                out<<'\n';
            }
        }
    }
    return out.str();
}
int main(int argc,char** argv){
    mode=argv[1];
    if(mode=="validate"){
        std::ifstream in(argv[2]);V row(dim);
        while(in>>row[0]){
            for(int i=1;i<dim;i++){in>>row[i];assert(in);}
            validation.push_back(row);
        }
    }
    InitHostGeoTables();model.Load("weights/marsv4_champion.mars");
    assert(model.sp.K1==3&&model.sp.K2==6&&model.sp.H==24);
    std::string line;std::getline(std::cin,line);std::vector<std::string> input;
    while(std::getline(std::cin,line))input.push_back(line);
    input.resize(256);
    std::vector<std::string> data(input.size());
    #pragma omp parallel for schedule(dynamic)
    for(int i=0;i<int(input.size());i++)data[i]=test(i,input[i]);
    if(mode!="fit")std::cout<<"board,t,axis,radius,gain,sensitivity,winner,plus,minus,margin,gap_plus,gap_minus\n";
    for(auto& row:data)std::cout<<row;
}
