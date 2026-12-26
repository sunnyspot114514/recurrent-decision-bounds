// Re-evaluate the first pair in all eight D4 orientations with both upstream CPU paths.
#include "othello8.h"
#include "marsv4_cpu_ref.h"
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
using namespace marsv4::othello8;
using namespace marsv4::cpu;
int index_of(const std::string& x){return (x.at(1)-'1')*8+x.at(0)-'a';}
int main(int argc,char**argv){
 if(argc!=2)return 1;
 InitHostGeoTables();
 CpuV4Model net;net.Load("weights/marsv4_champion.mars");
 std::vector<double> weights(net.P.begin(),net.P.end());
 std::ifstream f(argv[1]);std::string s;getline(f,s);getline(f,s);std::istringstream row(s);
 std::vector<std::string> fields;
 while(getline(row,s,','))fields.push_back(s);
 std::cout.precision(15);
 std::cout<<"side,sym,winner,other,gap32,gap64\n";
 for(int side=0;side<2;side++){
  Othello8State b=Othello8State::Initial();
  auto h=fields.at(side);
  for(size_t i=0;i<h.size();i+=2){
    int a=index_of(h.substr(i,2));
    if(a<0||a>63||!(b.LegalMask()>>a&1))throw std::runtime_error("bad move");
    b=b.Apply(a);
  }
  for(int t=0;t<8;t++){
    auto x=b;x.my=D4MapMask(t,b.my);x.opp=D4MapMask(t,b.opp);
    int w=D4MapSq(t,index_of(fields.at(4+side))),j=D4MapSq(t,index_of(fields.at(5-side)));
    if(x.LegalMask()!=((1ULL<<w)|(1ULL<<j)))throw std::runtime_error("mask mismatch");
    float z[65]{};CpuV4Model::DumpTap tap{};tap.logits=z;net.Eval(x,1.f,&tap);
    uint8_t bd[64];PackBoardSym(x.my,x.opp,0,bd);
    double ref[65]{},v=0,m=0;
    ForwardLossFp64V4(net.sp,weights,bd,net.sp.K1,net.sp.K2,nullptr,nullptr,0,0,0,0,0,ref,&v,&m);
    if(!(z[w]>z[j]&&ref[w]>ref[j]))throw std::runtime_error("winner changed");
    std::cout<<side<<','<<t<<','<<w<<','<<j<<','<<double(z[w])-z[j]<<','<<ref[w]-ref[j]<<'\n';
  }
 }
}
