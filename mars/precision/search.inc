// Collect a counterexample per cheaper allocation, or evaluate the whole set.
static bool orbit(const Board& d,int square){
 if(d.w==square)return true;
 for(int k=1;k<=7;++k)
   if(D4MapSq(k,d.w)==square&&D4MapMask(k,d.us)==d.us&&D4MapMask(k,d.them)==d.them)return true;
 return false;
}
static void search(const vector<Board>& v,string path){
 std::ofstream f(path+"/bounds.csv");f<<std::setprecision(17)<<"set,rule,a,b,cost_index,checked,witness,ref,alt,ref_margin,alt_advantage\n";
 vector<int> order(v.size());std::iota(order.begin(),order.end(),0);
 std::stable_sort(order.begin(),order.end(),[&](int i,int j){return v[i].gap<v[j].gap;});
 int best[3][2]={{99,99},{99,99},{99,99}};
 for(int cost=0;cost<=48;cost++){
  if(cost>*std::max_element(best[0],best[0]+2)&&cost>*std::max_element(best[1],best[1]+2)&&cost>*std::max_element(best[2],best[2]+2)) break;
  for(int b=0;2*b<=cost;b++){
   int a=cost-2*b; setup(a,b);
   vector<int> moves(v.size(),-1);vector<double> adv(v.size());
   auto run=[&](int i){Scores z{};moves[i]=eval(v[i],z);adv[i]=double(z[moves[i]])-z[v[i].w];};
   // Search in ascending uncompressed margin. Skip boards only after a witness.
   for(int group=0;group<3;++group)for(int rule=0;rule<2;++rule){
    if(best[group][rule]<cost)continue;
    int checked=0,w=-1;
    for(int i:order){
     if((group==0&&i>=2370)||(group==1&&i<2370))continue;
     ++checked;
     if(moves[i]<0)run(i);
     if(rule? !orbit(v[i],moves[i]):moves[i]!=v[i].w){w=i;break;}
    }
    f<<(group==0?"public":group==1?"fresh":"all")<<','<<(rule?"orbit":"exact")<<','<<a<<','<<b<<','<<cost<<','<<checked<<','<<w;
    if(w<0){
     f<<",-1,-1,0,0\n";best[group][rule]=cost;
     std::cerr<<"PASS "<<group<<" "<<rule<<" "<<a<<" "<<b<<std::endl;
    }else{
     auto& d=v[w];f<<','<<d.w<<','<<moves[w]<<','<<double(d.ref[d.w])-d.ref[moves[w]]<<','<<adv[w]<<'\n';
    }
   }
  }
  f.flush();std::cerr<<"finished cost "<<cost<<std::endl;
 }
}
