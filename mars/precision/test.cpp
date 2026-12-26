#include <set>
#include "othello8.h"
#include "codec.h"
#include "wire_ref.h"
#include <bit>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace marsv4::othello8;
using namespace marsv4::cpu;
using std::vector;
struct Example {
    uint64_t us, them, nearset;
    int target;
    double value;
    vector<int> disc;
};
static void require(bool ok) { if (!ok) throw std::runtime_error("Unexpected file, board, or model output"); }
static vector<Example> examples(bool probe,bool dagger) {
    static_assert(std::endian::native == std::endian::little);
    std::ifstream f(probe ? "data/othello8_val_probe_400.bin" : dagger?"data/val_l22_dagger_1k.egd4":"data/val_l22_clean.egd4",std::ios::binary);
    uint32_t header[4]{};
    f.read((char*)header,16);
    const int n=probe?400:1000, width=probe?304:88;
    require(f.good() && header[0]==(probe?0x38544f53U:0x34444745U) && header[1]==(dagger?22u:1u) &&
            header[2]==uint32_t(n) && header[3]==uint32_t(width));
    vector<Example> out;
    for(int i=0;i<n;i++){
        unsigned char bytes[304]{};
        f.read((char*)bytes,width);
        require(f.good());
        Example e{};
        std::memcpy(&e.us,bytes,8);
        std::memcpy(&e.them,bytes+8,8);
        const auto legal=LegalMovesBitboard(e.us,e.them);
        require(legal && !(e.us&e.them));
        if(probe) {
            uint64_t expected;
            std::memcpy(&expected,bytes+16,8);
            require(legal==expected);
            std::memcpy(&e.nearset,bytes+24,8);
            float v;
            std::memcpy(&v,bytes+32,4);
            e.value=v;
            e.target=bytes[36];
        } else {
            for(int j=0;j<64;j++) e.disc.push_back(int8_t(bytes[16+j]));
            e.value=int8_t(bytes[80]);
            e.target=bytes[81];
            require(*std::max_element(e.disc.begin(),e.disc.end())==e.value);
        }
        require(e.target<64 && ((legal>>e.target)&1));
        out.push_back(e);
    }
    require(f.peek()==EOF);
    return out;
}
#include <array>
#include <random>
#include <numeric>
#include <filesystem>
using std::string;
using Pair=std::pair<uint64_t,uint64_t>;
using Scores=std::array<float,65>;
struct Board {
 uint64_t us,them,legal;
 string ds;int id;
 Scores ref{}; int w=-1,second=-1; double gap=1e100;
};
static Pair key(uint64_t a,uint64_t b){
 Pair p{a,b};
 for(int j=1;j<=7;j++)p=std::min(p,Pair{D4MapMask(j,a),D4MapMask(j,b)});
 return p;
}
static CpuV4Model net;
static int eval(const Board &d,Scores& z){
 Othello8State s{};s.my=d.us;s.opp=d.them;s.black_to_move=true;
 CpuV4Model::DumpTap tap{};tap.logits=z.data();
 net.Eval(s,1.f,&tap);
 int best=-1;
 for(int i=0;i<64;i++)if(d.legal>>i&1){
    require(std::isfinite(z[i]));
    if(best<0||z[i]>z[best])best=i;
 }
 return best;
}
static vector<Board> load(string path){
 std::ofstream hist(path+"/histories.csv");hist<<"row,history\n";
 vector<Board> v;std::set<Pair> seen;
 for(int ds=0;ds<3;++ds){
  auto x=examples(ds==0,ds==2);
  for(int i=0;i<int(x.size());i++){
   auto &p=x[i];bool fresh=seen.insert(key(p.us,p.them)).second;
   if(ds==2&&!fresh)continue;
   v.push_back({p.us,p.them,LegalMovesBitboard(p.us,p.them),ds==0?"probe":ds==1?"l22":"dagger",i});
  }
 }
 require(v.size()==2370);
 std::mt19937_64 rng(20261226);
 auto randomN=[&](int n){uint64_t z,cutoff=(-uint64_t(n))%n;do{z=rng();}while(z<cutoff);return z%n;};
 for(int i=0;i<4096;){
    string history;auto s=Othello8State::Initial();int steps=8+randomN(45);
    for(int j=0;j<steps&&!s.IsTerminal();j++){
      auto moves=s.LegalMask();if(!moves){history+=" --";s=s.Apply(-1);--j;continue;}
      int idx=randomN(std::popcount(moves));while(idx--)moves&=moves-1;
      int mv=std::countr_zero(moves);history+=" ";history+=char(97+mv%8);history+=char(49+mv/8);s=s.Apply(mv);
    }
    if(std::popcount(s.LegalMask())<2||!seen.insert(key(s.my,s.opp)).second)continue;
    hist<<v.size()<<","<<history.substr(1)<<"\n";v.push_back({s.my,s.opp,s.LegalMask(),"fresh",i++});
 }
 return v;
}
static void setup(int a,int b){wire::mode={"oct",a<0?0:2,a,b};}
static void init(vector<Board>& v,string path){
 setup(-1,-1);
 #pragma omp parallel for
 for(int i=0;i<int(v.size());i++){
    Board& d=v[i]; d.w=eval(d,d.ref);
    for(int j=0;j<64;j++)if(j!=d.w&&(d.legal>>j&1)){
       double g=double(d.ref[d.w])-d.ref[j];
       if(g<d.gap){d.gap=g;d.second=j;}
    }
 }
 std::ofstream f(path+"/baseline.csv");f<<std::setprecision(17)<<"row,set,id,my,opp,legal,winner,runner,gap\n";
 std::ofstream l(path+"/legal_logits.csv");l<<std::setprecision(17)<<"row,square,logit\n";
 for(int i=0;i<int(v.size());++i){auto& d=v[i];
  f<<i<<','<<d.ds<<','<<d.id<<','<<d.us<<','<<d.them<<','<<d.legal<<','<<d.w<<','<<d.second<<','<<d.gap<<'\n';
  for(int k=0;k<64;k++)if(d.legal>>k&1)l<<i<<','<<k<<','<<d.ref[k]<<'\n';
 }
}
static void scan(vector<Board>& v,string path){
 std::ofstream f(path+"/scan.csv");f<<std::setprecision(17)<<"a,b,row,move,min_gap_after,challenger,max_abs_error,error_range\n";
 vector<std::pair<int,int>> grid{{14,12},{11,12},{11,9},{10,9}};
 for(int b=1;b<=16;++b)grid.push_back({b,b});
 for(auto [a,b]:grid){
   setup(a,b);
   struct R{int move,j;double gap,err,span;};vector<R> table(v.size());
   #pragma omp parallel for
   for(int i=0;i<int(v.size());i++){
     auto &d=v[i];Scores z{};int w=eval(d,z);
     double lo=1e100,hi=-1e100,gap=1e100;int other=-1;
     for(int j=0;j<64;++j)if(d.legal>>j&1){
        double e=double(z[j])-d.ref[j];lo=std::min(lo,e);hi=std::max(hi,e);
        if(j!=d.w&&double(z[d.w])-z[j]<gap){gap=double(z[d.w])-z[j];other=j;}
     }
     table[i]={w,other,gap,std::max(-lo,hi),hi-lo};
   }
   for(int i=0;i<int(v.size());++i){auto r=table[i];
      f<<a<<','<<b<<','<<i<<','<<r.move<<','<<r.gap<<','<<r.j<<','<<r.err<<','<<r.span<<'\n';}
   f.flush();std::cerr<<"scan "<<a<<' '<<b<<std::endl;
 }
}
#include "search.inc"
static void replay(vector<Board>& v,string path){
 std::ofstream f(path+"/replay.csv");
 f<<std::setprecision(17)<<"a,b,row,ref,move,ref_logit,new_logit\n";
 for(int c=0;c<=38;c++)for(int b=0;2*b<=c;b++){
   int a=c-2*b;setup(a,b);
   for(int i:{2591,2740,3233,3659,4287,4757,4937}){
    auto& d=v[i];Scores z{};int m=eval(d,z);
    f<<a<<','<<b<<','<<i<<','<<d.w<<','<<m<<','<<z[d.w]<<','<<z[m]<<'\n';
   }
 }
}
int main(int argc,char**argv){
 require(argc==2);InitHostGeoTables();net.Load("weights/marsv4_champion.mars");
 auto v=load(argv[1]);init(v,argv[1]);replay(v,argv[1]);scan(v,argv[1]);search(v,argv[1]);
}
