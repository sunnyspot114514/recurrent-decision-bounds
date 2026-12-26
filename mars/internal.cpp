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
static int dim=4;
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
    CpuV4Model::DumpTap tap{};tap.logits=z;tap.probe=probe;
    model.Eval(st,1.f,&tap);
    assert(int(trace.size())==model.sp.K1+model.sp.K2+1);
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
    auto z=run(st,{});
    int a=winner(z,mask), b=winner(z,mask^(1ULL<<a));
    assert(a==move(33)&&b>=0);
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
    if(mode=="fit"){
        std::vector<V> diff;
        constexpr double r=.025;
        for(int j=0;j<dim;j++){
            V e(dim);e[j]=r;auto plus=run(st,e);auto v=trace.back();
            e[j]=-r;auto minus=run(st,e);
            for(int i=0;i<N;i++)v[i]=(v[i]-trace.back()[i])/(2*r);
            double slope=((plus[a]-plus[b])-(minus[a]-minus[b]))/(2*r);
            diff.push_back(v);
            out<<id<<','<<j<<','<<slope;
            for(auto& u:diff)out<<','<<dot(u,v);
            out<<'\n';
        }
        return out.str();
    }
    auto pairrun=[&](V x,double amp,std::string name){
        for(auto&v:x)v*=amp;
        auto plus=run(st,x); auto p=trace;
        for(auto&v:x)v=-v;
        auto minus=run(st,x);
        double slope=std::abs((plus[a]-plus[b])-(minus[a]-minus[b]))/(2*amp);
        if(!name.empty()){
            double base=0;
            for(int t=0;t<int(trace.size());t++){
                double d=0;
                for(int i=0;i<N;i++){double v=p[t][i]-trace[t][i];d+=v*v;}
                if(!t)base=sqrt(d);
                double gain=sqrt(d)/base;
                assert(std::isfinite(gain)&&std::isfinite(slope));
                out<<id<<','<<name<<','<<amp<<','<<t<<','<<gain<<','<<slope<<','<<z[a]-z[b]<<','<<(winner(plus,mask)!=a)+(winner(minus,mask)!=a)<<'\n';
            }
        }
        return ((plus[a]-plus[b])-(minus[a]-minus[b]))/(2*amp);
    };
    if(mode=="validate"){
        for(int j=0;j<4;j++){
            V x=validation.at(4*id+j);
            assert(std::abs(dot(x,x)-1)<1e-8);
            for(double r:{.1,1.})pairrun(x,r,std::array<std::string,4>{"gap","min_null","max_null","random_null"}[j]);
        }
        return out.str();
    }
    V u(4);
    for(int j=0;j<4;j++){V e(4);e[j]=1;u[j]=pairrun(e,.025,"");}
    double n=sqrt(dot(u,u));assert(n>0);for(auto&v:u)v/=n;
    V v={-u[1],u[0],-u[3],u[2]};
    V w={-u[2],u[3],u[0],-u[1]};
    V y={-u[3],-u[2],u[1],u[0]};
    for(double r:{.1,1.}){
        pairrun(u,r,"gap");pairrun(v,r,"null1");pairrun(w,r,"null2");pairrun(y,r,"null3");
    }
    return out.str();
}
int main(int argc,char** argv){
    if(argc>1){
        mode=argv[1];dim=24;
        if(mode=="validate"){
            std::ifstream in(argv[2]);V row(dim);
            while(in>>row[0]){
                for(int i=1;i<dim;i++){in>>row[i];assert(in);}
                validation.push_back(row);
            }
        }
    }
    InitHostGeoTables();model.Load("weights/marsv4_champion.mars");
    std::cerr<<"H D K1 K2 "<<model.sp.H<<" "<<model.sp.D<<" "<<model.sp.K1<<" "<<model.sp.K2<<"\n";
    std::string line;std::getline(std::cin,line);std::vector<std::string> input;
    while(std::getline(std::cin,line))input.push_back(line);
    if(dim==24)input.resize(256);
    std::vector<std::string> data(input.size());
    #pragma omp parallel for schedule(dynamic)
    for(int i=0;i<int(input.size());i++)data[i]=test(i,input[i]);
    if(mode!="fit")std::cout<<"board,axis,radius,t,gain,gap_sensitivity,margin,flips\n";
    for(auto& row:data)std::cout<<row;
}
