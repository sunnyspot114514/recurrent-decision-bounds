// Independent legal prefixes with the same eligibility filters and no D4 overlap.
#include "othello8.h"
#include <bit>
#include <iostream>
#include <fstream>
#include <random>
#include <set>
#include <cassert>
using namespace marsv4::othello8;
using Key=std::pair<uint64_t,uint64_t>;
Key canonical(Othello8State s){
    Key best{~0ULL,~0ULL};
    for(int t=0;t<8;t++){
        Key z{};
        for(int i=0;i<64;i++){
            int x=i%8,y=i/8;
            if(t&1)std::swap(x,y);
            if(t&2)x=7-x;
            if(t&4)y=7-y;
            z.first|=((s.my>>i)&1ULL)<<(8*y+x);
            z.second|=((s.opp>>i)&1ULL)<<(8*y+x);
        }
        best=std::min(best,z);
    }
    return best;
}
int main(int argc,char** argv){
    bool crossing=argc==2&&std::string(argv[1])=="crossing";
    bool structured=crossing||(argc==2&&std::string(argv[1])=="structured");
    bool horizon=structured||(argc==2&&std::string(argv[1])=="horizon");
    bool quad=horizon||(argc==2&&std::string(argv[1])=="quad");
    bool joint=argc==2&&std::string(argv[1])=="joint";
    bool extra=argc==2&&std::string(argv[1])=="operator";
    std::set<Key> seen;
    std::string line;
    std::getline(std::cin,line);std::cout<<"prefix\n";
    int n=0;
    while(std::getline(std::cin,line)){
        auto s=Othello8State::Initial();
        for(int i=0;i<32;i+=2)s=s.Apply(line[i]-'a'+8*(line[i+1]-'1'));
        seen.insert(canonical(s));if(!quad||n<2404)std::cout<<line.substr(0,32)<<"\n";++n;
    }
    if(horizon){
        assert(argc==2);
        std::ifstream extra_rows("exclude.csv");
        assert(extra_rows);
        std::getline(extra_rows,line);
        while(std::getline(extra_rows,line)){
            auto s=Othello8State::Initial();
            for(int i=0;i<32;i+=2)s=s.Apply(line[i]-'a'+8*(line[i+1]-'1'));
            seen.insert(canonical(s));
        }
    }
    assert(n==(quad?3172:joint?2404:extra?1636:1124));
    std::mt19937_64 rng(crossing?800721:structured?509317:horizon?380125:quad?264317:joint?785921:extra?971523:540192);
    while(n<(quad?3940:joint?3172:extra?2404:1636)){
        auto s=Othello8State::Initial();
        std::string prefix;
        for(int t=0;t<16;t++){
            auto m=s.LegalMask();if(!m)break;
            int k=rng()%std::popcount(m);while(k--)m&=m-1;
            int a=std::countr_zero(m);
            prefix+=char('a'+a%8);prefix+=char('1'+a/8);s=s.Apply(a);
        }
        bool good=prefix.size()==32;
        for(int a:{30,22,38,46})good=good&&(s.LegalMask()>>a&1)&&std::popcount(s.Apply(a).LegalMask())>=2;
        if(good&&seen.insert(canonical(s)).second){std::cout<<prefix<<"\n";n++;}
    }
}
