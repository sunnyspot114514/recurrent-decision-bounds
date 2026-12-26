// Find two legal streams whose first moves differ and all later moves agree.
#include "othello8.h"
#include "marsv4_cpu_ref.h"
#include <bit>
#include <iostream>
#include <random>
#include <stdexcept>
#include <set>
#include <string>
using namespace marsv4::othello8;
using namespace marsv4::cpu;
using State=Othello8State;
using std::string;
static CpuV4Model net;
static string label(int i){
 return string{char('a'+i%8),char('1'+i/8)};
}
static int policy(State s,float* scores) {
 CpuV4Model::DumpTap tap{};tap.logits=scores;
 net.Eval(s,1.f,&tap);
 int a=-1;
 for(int i=0;i<64;i++)if(s.LegalMask()>>i&1){
    if(!std::isfinite(scores[i]))throw std::runtime_error("invalid score");
    if(a<0||scores[i]>scores[a])a=i;
 }
 return a;
}
static double gap(State s,const float* z,int w){
 double g=1e99;
 for(int i=0;i<64;i++)if(i!=w&&(s.LegalMask()>>i&1))
    g=std::min(g,double(z[w])-z[i]);
 return g;
}
struct Case {string a,b;State x,y;};
int main(){
 InitHostGeoTables();net.Load("weights/marsv4_champion.mars");
 std::mt19937_64 gen(20261228);
 std::vector<Case> candidates;
 std::set<std::pair<uint64_t,uint64_t>> seen;
 for(int trial=0;trial<20000;trial++){
    auto s=State::Initial();
    State x=s.Apply(19),y=s.Apply(26);
    string a=label(19),b=label(26);
    for(int ply=2;ply<=58;ply++){
       auto mask=x.LegalMask()&y.LegalMask();
       if(!mask)break;
       int skip=gen()%std::popcount(mask);
       while(skip--)mask&=mask-1;
       int action=std::countr_zero(mask);
       a+=label(action);b+=label(action);
       x=x.Apply(action);y=y.Apply(action);
       if(x.my==y.my&&x.opp==y.opp)break;
       if(x.LegalMask()==y.LegalMask() && std::popcount(x.LegalMask())>=2 &&
          seen.emplace(x.my,y.my).second)
          candidates.push_back({a,b,x,y});
    }
 }
 std::cerr<<"candidate count "<<candidates.size()<<"\n";
 std::stable_sort(candidates.begin(),candidates.end(),[](const Case&u,const Case&v){return u.a.size()>v.a.size();});
 std::cout<<"prefix_a,prefix_b,shared_moves,legal_mask,winner_a,winner_b,gap_a,gap_b,a_advantage_a,b_advantage_b\n";
 std::cout.precision(17);
 int accepted=0;
 for(auto& c:candidates){
    float u[65]{},v[65]{};
    int i=policy(c.x,u),j=policy(c.y,v);
    if(i==j||std::min(gap(c.x,u,i),gap(c.y,v,j))<.01)continue;
    std::cout<<c.a<<','<<c.b<<','<<c.a.size()/2-1<<','<<c.x.LegalMask()<<','<<label(i)<<','<<label(j)<<','<<gap(c.x,u,i)<<','<<gap(c.y,v,j)<<','<<double(u[i])-u[j]<<','<<double(v[j])-v[i]<<'\n';
    if(++accepted==32)break;
 }
 if(!accepted)throw std::runtime_error("no witness");
}
