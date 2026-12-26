// A one-cut test of the MarsMV4 policy viewed as a function of move history.
// The query (STOP or a single legal move) arrives after the prefix.
#include "othello8.h"
#include "marsv4_cpu_ref.h"
#include <array>
#include <bit>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
using namespace marsv4::othello8;
using namespace marsv4::cpu;
struct Row{Othello8State s;std::string history;};
struct Answer{int move;double gap;};
static CpuV4Model model;
static Answer answer(Othello8State s){
 float z[65]{};
 CpuV4Model::DumpTap tap{};tap.logits=z;
 model.Eval(s,1.f,&tap);
 auto legal=s.LegalMask();
 int a=-1,b=-1;
 for(int i=0;i<64;++i)if(legal>>i&1){
  if(!std::isfinite(z[i]))throw std::runtime_error("nonfinite policy");
  if(a<0||z[i]>z[a]){b=a;a=i;}else if(b<0||z[i]>z[b]) b=i;
 }
 if(b<0)throw std::runtime_error("fewer than two legal actions");
 return {a,double(z[a])-z[b]};
}
static std::string label(int i){
 std::string s; s+=char('a'+i%8);s+=char('1'+i/8);return s;
}
int main(){
 InitHostGeoTables();model.Load("weights/marsv4_champion.mars");
 std::mt19937_64 g(20261227);
 std::vector<Row> pool;
 std::set<std::pair<uint64_t,uint64_t>> seen;
 for(int n=0;n<80000;n++){
  Row r{Othello8State::Initial(),""};
  for(int i=0;i<16;i++){
   auto m=r.s.LegalMask();if(!m)break;
   int k=g()%std::popcount(m);while(k--)m&=m-1;
   int a=std::countr_zero(m);
   r.history+=label(a);r.s=r.s.Apply(a);
  }
  if(r.history.size()==32&&std::popcount(r.s.LegalMask())>=2&&seen.emplace(r.s.my,r.s.opp).second)pool.push_back(r);
 }
 std::vector<int> q{-1};
 auto valid=[](const Row& r,int a){return (r.s.LegalMask()>>a&1)&&std::popcount(r.s.Apply(a).LegalMask())>=2;};
 for(int it=0;it<10;it++){
  int best=-1,score=0;
  for(int a=0;a<64;a++){
   if(std::find(q.begin(),q.end(),a)!=q.end())continue;
   int n=0;for(auto &r:pool)n+=valid(r,a);
   if(n>score){best=a;score=n;}
  }
  if(score<1024)break;
  q.push_back(best);
  std::erase_if(pool,[&](const Row& r){return !valid(r,best);});
 }
 std::cerr<<pool.size()<<" histories, "<<q.size()<<" queries\n";
 std::vector<std::vector<Answer>> y(pool.size(),std::vector<Answer>(q.size()));
 #pragma omp parallel for schedule(static)
 for(int i=0;i<int(pool.size());i++)for(int j=0;j<int(q.size());j++){
  auto s=pool[i].s;
  y[i][j]=answer(j?s.Apply(q[j]):s);
 }
 std::cout<<"prefix";for(int a:q)std::cout<<","<<(a<0?"stop":label(a));std::cout<<",min_gap\n";
 std::cout.precision(17);
 for(size_t i=0;i<pool.size();i++){
  std::cout<<pool[i].history;double gap=1e100;
  for(auto a:y[i]){std::cout<<","<<label(a.move);gap=std::min(gap,a.gap);}
  std::cout<<","<<gap<<"\n";
 }
}
