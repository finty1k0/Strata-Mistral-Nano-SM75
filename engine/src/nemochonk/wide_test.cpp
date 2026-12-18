#include "wide.hpp"
#include <cstdio>
#include <cmath>
#include <random>

using namespace strata::nano;
int main(int argc,char** argv) {
    if(argc!=2) return 1;
    DeviceArena a(0);
    Checkpoint source(argv[1]);
    Grouped group(a);
    auto* x=a.reserve<Scratch>(Large);
    auto* base=a.reserve<Byte>(Top*ExpertBytes);
    std::vector<Byte> weight(Top*ExpertBytes);
    for(int i=0;i<Top;++i) source.expert("layers.5.",i,weight.data()+i*ExpertBytes);
    NANO_CU(cudaMemcpy(base,weight.data(),weight.size(),cudaMemcpyHostToDevice));
    const int per=Top*Latent;
    std::vector<float> input(Large*Latent), expected(Large*per),out(Large*per);
    std::mt19937 g(5);
    std::normal_distribution<float> norm;
    for(float& z:input) z=norm(g);
    NANO_CU(cudaMemcpy2D(x->route.input,sizeof(Scratch),input.data(),Latent*4,Latent*4,Large,cudaMemcpyHostToDevice));
    auto get=[&](float* dst) {
        NANO_CU(cudaMemcpy2D(dst,per*4,x->work.result,sizeof(Scratch),per*4,Large,cudaMemcpyDeviceToHost));
    };
    for(bool tensor:{false,true}) {
        cudaEvent_t start,stop;
        NANO_CU(cudaEventCreate(&start)); NANO_CU(cudaEventCreate(&stop));
        NANO_CU(cudaEventRecord(start));
        for(int i=0;i<Large;++i) {
            Hot p{base,{}};
            p.selected.n=Top;
            for(int j=0;j<Top;++j)p.selected.slot[j]=(j+i)%Top;
            gpu::experts(p,x+i,nullptr,tensor);
        }
        NANO_CU(cudaEventRecord(stop)); NANO_CU(cudaEventSynchronize(stop));
        float elapsed;
        NANO_CU(cudaEventElapsedTime(&elapsed,start,stop));
        NANO_CU(cudaEventDestroy(start)); NANO_CU(cudaEventDestroy(stop));
        get(tensor?out.data():expected.data());
        printf("decode %s us/10 experts=%.2f\n",tensor?"IMMA":"DP4A",elapsed*1000/Large);
    }
    if(out!=expected) {
        std::fprintf(stderr,"decode mismatch\n");
        return 3;
    }
    puts("decode elementwise parity PASS");
    for(int span:{8,5,3,1}) {
        Plan p{};
        p.list=group.host();
        for(int e=0;e<Top;++e) for(int i=0;i<Large;i+=span) {
            Group& t=p.list->groups[p.groups++];
            t.matrix=base+e*ExpertBytes;
            for(int c=0;c<8;++c) {
                int m=i+c;
                t.ids[c]=-1;
                if(c<span && m<Large) {
                    int id=m*Top+(e+Large*Top-m)%Top;
                    p.list->order[p.jobs++]=id;
                    t.ids[c]=id;
                }
            }
        }
        cudaEvent_t start,stop;
        NANO_CU(cudaEventCreate(&start)); NANO_CU(cudaEventCreate(&stop));
        NANO_CU(cudaEventRecord(start));
        for(int k=0;k<8;++k) group.run(x,p,Large,nullptr);
        NANO_CU(cudaEventRecord(stop)); NANO_CU(cudaEventSynchronize(stop));
        float elapsed;
        NANO_CU(cudaEventElapsedTime(&elapsed,start,stop));
        NANO_CU(cudaEventDestroy(start)); NANO_CU(cudaEventDestroy(stop));
        get(out.data());
        double err=0,ss=0;
        for(size_t i=0;i<out.size();++i) {
            err+=std::pow(double(expected[i])-out[i],2);
            ss+=double(expected[i])*expected[i];
        }
        printf("n=%d groups=%d us/token=%.2f relative_L2=%.8g\n",span,p.groups,elapsed*1000/(Large*8),sqrt(err/ss));
        if(!(sqrt(err/ss)<.001)) return 2;
    }
    puts("PASS");
}
