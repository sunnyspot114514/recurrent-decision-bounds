#include "base.h"
static auto board=Othello8State::Initial();
extern "C" void init_model(){
    InitHostGeoTables(); model.Load("weights/marsv4_champion.mars");
    assert(model.sp.K1==3 && model.sp.K2==6 && model.sp.H==24);
}
extern "C" uint64_t setup(int id,const char* prefix){
    std::string line(prefix);
    #include "setup.h"
    board=st;
    return mask;
}
extern "C" void evaluate(int t,double* x,double* out,double* state){
    stop_at=t;
    auto z=run(board,V(x,x+24));
    std::copy(z.begin(),z.end(),out);
    if(state){
        assert(trace.back().size()==72*64);
        std::copy(trace.back().begin(),trace.back().end(),state);
    }
}
