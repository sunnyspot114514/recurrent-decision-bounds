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
static bool fresh=false,op=false,joint=false;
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
    if(mode=="fit"){
        std::vector<V> diff,prev;
        double r=.025;
        for(int j=0;j<24;j++){
            V e(24);e[j]=r;auto plus=run(st,e);auto v=trace.back();auto u=trace[2];
            e[j]=-r;auto minus=run(st,e);
            for(int i=0;i<N;i++)v[i]=(v[i]-trace.back()[i])/(2*r);
            if(op){
                for(int i=0;i<N;i++)u[i]=(u[i]-trace[2][i])/(2*r);
                prev.push_back(u);
            }
            diff.push_back(v);
            out<<id<<','<<j;
            for(int k=0;k<64;k++)if(k!=a&&(mask>>k&1))
                out<<','<<((plus[a]-plus[k])-(minus[a]-minus[k]))/(2*r);
            for(auto&d:diff)out<<','<<dot(v,d);
            out<<'\n';
        }
        if(op){
            for(int j=0;j<24;j++){
                out<<id<<','<<j;
                for(auto&u:prev)out<<','<<dot(prev[j],u);
                for(auto&v:diff)out<<','<<dot(prev[j],v);
                out<<'\n';
            }
            out<<id;
            for(int k=0;k<64;k++)if(k!=a&&(mask>>k&1))out<<','<<z[a]-z[k];
            out<<'\n';
        }
        return out.str();
    }
    if(mode=="curve"){
        // Probe the early margin map on normalized projected directions.
        for(int j=0;j<18;j++){
            V e=validation.at((id-2404)*18+j);
            double norm=sqrt(dot(e,e));assert(norm>0);
            for(double step:{.05,.025}){
                V u=e;
                for(auto&x:u)x*=step/norm;
                auto plus=run(st,u);
                for(auto&x:u)x=-x;
                auto minus=run(st,u);
                out<<id<<','<<j<<','<<step;
                for(int k=0;k<64;k++)if(k!=a&&(mask>>k&1)){
                    double g=z[a]-z[k];
                    double gp=plus[a]-plus[k],gm=minus[a]-minus[k];
                    out<<','<<(.5*(gp+gm)-g)*norm*norm/(step*step);
                }
                out<<'\n';
            }
        }
        return out.str();
    }
    auto base=trace;
    std::ofstream binary;
    if(joint){
        binary.open(mode+"_"+std::to_string(id)+".bin",std::ios::binary);
        assert(binary);
    }
    auto record=[&](const V& scores,const V& spins){
        if(!joint)return;
        for(int sq=0;sq<64;sq++)if(mask>>sq&1){
            float row[74];row[0]=sq;row[1]=scores[sq];
            for(int k=0;k<72;k++)row[2+k]=spins[64*k+sq];
            binary.write(reinterpret_cast<const char*>(row),sizeof(row));
        }
        assert(binary);
    };
    bool early=mode=="early";
    for(int t=early?3:4;t<=(early?3:9);t++){
        stop_at=t;
        auto clean=early?z:run(st,{});
        record(clean,trace.back());
        int w=winner(clean,mask);
        if(t==9&&!fresh)assert(w==move(33));
        for(int j=0;j<3;j++)for(double r:{.5,1.})for(int sign:{1,-1}){
            V e=validation.at(3*id+j);
            assert(std::abs(dot(e,e)-1)<1e-8);
            for(auto&v:e)v*=sign*r;
            auto y=run(st,e);
            record(y,trace.back());
            int m=winner(y,mask);
            out<<id<<','<<j<<','<<r<<','<<sign<<','<<t<<','<<w<<','<<m;
            if(early){
                auto margin=[&](const V& l){return l[w]-l[winner(l,mask^(1ULL<<w))];};
                double change=0,entropy=0;
                for(int k=0;k<64;k++)if(mask>>k&1){
                    change=std::max(change,std::abs((y[w]-y[k])-(z[w]-z[k])));
                    entropy+=std::exp(z[k]-z[w]);
                }
                out<<','<<margin(z)<<','<<margin(y)<<','<<change<<','<<log(entropy)<<','<<std::popcount(mask);
                if(fresh){
                    for(int sq:{a,b})for(int d=0;d<72;d++){
                        int l=d*64+sq;
                        out<<','<<base[3][l]<<','<<trace[3][l]-base[3][l];
                    }
                }
                for(int k=fresh?3:1;k<=3;k++){
                    double ds=0,along=0,velocity=0,local=0,peak=0;
                    for(int h=0;h<24;h++){
                        double power=0;
                        for(int l=192*h;l<192*(h+1);l++){
                            double u=trace[k][l]-base[k][l],v=base[k][l]-base[k-1][l];
                            power+=u*u;velocity+=v*v;along+=u*v;
                            if(l%64==a||l%64==b)local+=u*u;
                        }
                        ds+=power;peak=std::max(peak,power);
                    }
                    if(fresh){out<<','<<sqrt(ds)<<','<<local/ds<<','<<peak/ds;continue;}
                    out<<','<<sqrt(ds)/r<<','<<along/sqrt(ds*velocity)<<','<<sqrt(velocity)<<','<<local/ds<<','<<peak/ds;
                }
            }
            out<<'\n';
        }
    }
    return out.str();
}
int main(int argc,char**argv){
    mode=argv[1];
    if(mode!="fit"){
        std::ifstream in(argv[2]);V row(24);
        while(in>>row[0]){
            for(int i=1;i<24;i++){in>>row[i];assert(in);}
            validation.push_back(row);
        }
    }
    InitHostGeoTables();model.Load(argc>3?argv[3]:"weights/marsv4_champion.mars");
    assert(model.sp.K1==3&&model.sp.K2==6&&model.sp.H==24);
    std::string line;std::getline(std::cin,line);std::vector<std::string> input;
    while(std::getline(std::cin,line))input.push_back(line);
    joint=input.size()==3172;
    op=joint||input.size()==2404;
    fresh=op||input.size()==1636;
    assert(fresh||input.size()==1124);
    std::vector<std::string> data(input.size());
    int split=joint?2404:op?1636:(fresh?1124:768);
    int start=(mode=="test"||mode=="curve")?split:0,end=mode=="train"?split:int(input.size());
    #pragma omp parallel for schedule(dynamic)
    for(int i=start;i<end;i++) data[i]=test(i,input[i]);
    for(auto& row:data)std::cout<<row;
}
