// Token-ID interface for the optional Nano text engine. One JSON request per
// line, one event per generated token. Human-readable diagnostics go to stderr.
#include "model.hpp"
#include "../mgpu/json_lite.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <vector>

namespace strata::nano {
namespace {
using Clock=std::chrono::steady_clock;
namespace json=mgpu::json;
volatile std::sig_atomic_t cancelled=0;
void cancel_request(int) {cancelled=1;}

int integer(const std::string& text) {
    int value=0;
    auto end=text.data()+text.size();
    auto r=std::from_chars(text.data(),end,value);
    require(r.ec==std::errc() && r.ptr==end,"expected integer: "+text);
    return value;
}
struct Request {
    std::vector<int> ids;
    std::vector<Image> images;
    int max_tokens=0,seed=0,top=0,chunk=MaxChunk;
    double temperature=0, top_p=1, min_p=0;
    bool cache=true;
    std::string cache_key;
    explicit Request(const std::string& line, int context) {
        std::string error;
        json::Value v;
        if(!json::Parser(line).parse(v,error)) throw std::runtime_error("bad request: "+error);
        cache=v.bool_or("prefix_cache",true);
        cache_key=v.str_or("prompt_cache_key","");
        auto* tokens=v.get("ids");
        require(tokens && tokens->type==json::Value::Array && !tokens->a.empty(),"missing input ids");
        require(tokens->a.size()<size_t(context),"prompt exceeds context");
        for(const auto& t:tokens->a) {
            require(t.type==json::Value::Number && t.n>=0 && t.n<Vocab && std::floor(t.n)==t.n,"invalid token id");
            ids.push_back(int(t.n));
        }
        if(auto* frames=v.get("images")) {
            require(frames->type==json::Value::Array && frames->a.size()<=MaxImages,
                    "expected up to eight images");
            for(const auto& frame : frames->a) {
                auto dim=[&](const char* k) {
                    auto x=frame.num_or(k,0);
                    require(x>=ImageCell && x<=ImageLimit && x==std::floor(x),"bad image size");
                    return int(x);
                };
                auto* data=frame.get("chw_f16");
                require(data && data->type==json::Value::String,"missing image pixels");
                images.push_back(parse_pixels(dim("height"),dim("width"),data->s));
            }
        }
        validate_placeholders(ids,images);
        auto get=[&](const std::string& name,double def,double lo,double hi,bool integral=false) {
            auto* z=v.get(name);
            if(!z) return def;
            require(z->type==json::Value::Number && z->n>=lo && z->n<=hi &&
                    (!integral || std::floor(z->n)==z->n),"invalid "+name);
            return z->n;
        };
        const int limit=std::min(131072,context-int(ids.size()));
        max_tokens=int(get("max_tokens",limit,1,limit,true));
        seed=int(get("seed",0,0,2147483647,true));
        top=int(get("top",0,0,100,true));
        chunk=int(get("chunk",MaxChunk,1,MaxChunk,true));
        require((chunk&(chunk-1))==0,"chunk must be 1,2,4 or 8");
        temperature=get("temperature",0,0,10);
        top_p=get("top_p",1,0,1);
        min_p=get("min_p",0,0,1);
        require(top_p>0,"top_p must be positive");
    }
};

int sample(const std::vector<float>& logits,const Request& req,std::mt19937& rng) {
    auto best=std::max_element(logits.begin(),logits.end());
    if(!std::all_of(logits.begin(),logits.end(),[](float x){return std::isfinite(x);}))
        throw std::runtime_error("nonfinite output logits");
    if(req.temperature==0) return int(best-logits.begin());
    std::vector<std::pair<double,int>> choices;
    double sum=0;
    for(int i=0;i<Vocab;++i) {
        double p=std::exp((logits[i]-*best)/req.temperature);
        if(p>=req.min_p && p>0) { choices.emplace_back(p,i); sum+=p; }
    }
    if(req.top_p<1) {
        std::sort(choices.begin(),choices.end(),std::greater<>());
        double threshold=sum*req.top_p;
        sum=0;
        size_t i=0;
        do { sum+=choices[i++].first; } while(i<choices.size() && sum<threshold);
        choices.resize(i);
    }
    double u=std::uniform_real_distribution<double>(0,sum)(rng);
    for(auto [p,id]:choices) if((u-=p)<=0) return id;
    return choices.back().second;
}

void generate(Model& model,const Request& req) {
    cancelled=0;
    std::mt19937 rng(req.seed);
    auto initial=model.counts();
    auto start=Clock::now(),first=start;
    const int reused=model.begin_prompt(req.ids,req.images,req.cache && req.chunk==MaxChunk,req.cache_key);
    std::vector<int> generated;
    std::fprintf(stderr,"[nano] prompt=%zu cached=%d remaining=%zu\n",req.ids.size(),reused,req.ids.size()-reused);
    auto encoded=Clock::now();
    int token=req.ids.back(), made=0;
    size_t cursor=reused;
    if(req.chunk==MaxChunk)
        cursor+=model.prefill(req.ids.data()+cursor,int(req.ids.size()-cursor),cancelled);
    int batch=req.chunk;
    while(cursor<req.ids.size() && !cancelled) {
        while(cursor+batch>req.ids.size()) batch/=2;
        if(cursor+batch==req.ids.size()) break;
        model.process(req.ids.data()+cursor,batch,false);
        cursor+=batch;
    }
    if(!cancelled) model.checkpoint();
    for(;made<req.max_tokens && !cancelled;) {
        int next=0;
        int* fast=req.temperature==0 && !req.top ? &next : nullptr;
        const auto& logits=made ? model.process(&token,1,true,fast)
                                : model.process(req.ids.data()+cursor,batch,true,fast);
        if(!made) first=Clock::now();
        token=fast ? next : sample(logits,req,rng);
        ++made;
        generated.push_back(token);
        std::cout<<"{\"token\":"<<token;
        if(req.top) {
            std::vector<int> order(Vocab);
            std::iota(order.begin(),order.end(),0);
            std::partial_sort(order.begin(),order.begin()+req.top,order.end(),
                              [&](int a,int b){return logits[a]>logits[b];});
            std::cout<<",\"top\":[";
            for(int i=0;i<req.top;++i) {
                if(i) std::cout<<',';
                std::cout<<'['<<order[i]<<','<<logits[order[i]]<<']';
            }
            std::cout<<']';
        }
        std::cout<<"}"<<std::endl;
        if(token==2) break;
    }
    auto end=Clock::now();
    model.complete(generated);
    auto count=model.counts();
    model.save_profile();
    std::cout<<"{\"done\":true,\"finish_reason\":\""<<(cancelled?"cancelled":token==2?"stop":"length")
             <<"\",\"prompt_tokens\":"<<req.ids.size()<<",\"completion_tokens\":"<<made
             <<",\"cached_tokens\":"<<reused
             <<",\"images\":"<<req.images.size()
             <<",\"vision_s\":"<<std::chrono::duration<double>(encoded-start).count()
             <<",\"prefill_s\":"<<std::chrono::duration<double>(first-start).count()
             <<",\"decode_s\":"<<std::chrono::duration<double>(end-first).count()
             <<",\"hot\":"<<count.hot-initial.hot<<",\"routes\":"<<count.total-initial.total
             <<"}"<<std::endl;
}
} // namespace

int run(int argc,char** argv) {
    Options opts;
    for(int i=1;i<argc;++i) {
        std::string arg=argv[i];
        auto next=[&]() -> std::string {require(i+1<argc,"missing value for "+arg);return argv[++i];};
        if(arg=="--self-test") return self_test();
        else if(arg=="--model") opts.model=next();
        else if(arg=="--context") opts.context=integer(next());
        else if(arg=="--devices") opts.devices=integer(next());
        else if(arg=="--hot-per-layer") opts.slots=integer(next());
        else if(arg=="--threads") opts.threads=integer(next());
        else if(arg=="--profile") opts.profile=next();
        else if(arg=="--vision-device") opts.vision_device=integer(next());
        else if(arg=="--host-staged") opts.host_staged=true;
        else if(arg=="--parallel-dense") opts.parallel_dense=true;
        else if(arg=="--pipeline-prefill") opts.pipeline=true;
        else if(arg=="--wide-prefill") opts.wide=opts.pipeline=opts.elastic_experts=opts.peer_experts=opts.parallel_dense=true;
        else if(arg=="--peer-experts") opts.peer_experts=opts.parallel_dense=true;
        else if(arg=="--elastic-experts") opts.elastic_experts=opts.peer_experts=opts.parallel_dense=true;
        else if(arg=="--help") {
            std::cout<<"strata-nemochonk --model DIR [--devices 4] [--threads 10] [--hot-per-layer 224] "
                       "[--context 8192] [--profile FILE] [--vision-device ORDINAL] [--host-staged] [--parallel-dense] "
                       "[--peer-experts] [--elastic-experts] [--pipeline-prefill] [--wide-prefill] | --self-test\n"
                       "Read JSONL requests on stdin, e.g. {\"ids\":[1,3,21424,4],\"max_tokens\":32}\n";
            return 0;
        } else throw std::runtime_error("unknown argument "+arg);
    }
    require(!opts.model.empty(),"--model is required");
    Model model(opts);
#ifdef SIGUSR1
    std::signal(SIGUSR1,cancel_request);
#endif
    std::cout<<"{\"ready\":true,\"context\":"<<model.capacity()
             <<",\"vision_device\":"<<opts.vision_device<<"}"<<std::endl;
    std::string line;
    while(std::getline(std::cin,line)) {
        if(line.empty()) continue;
        try {
            Request request(line,model.capacity());
            generate(model,request);
        } catch(const std::exception& e) {
            model.clear_prefix();
            std::cout<<"{\"error\":"<<json::quote(e.what())<<"}"<<std::endl;
        }
    }
    return 0;
}
} // namespace strata::nano

int main(int argc,char** argv) {
    std::ios::sync_with_stdio(false);
    try {return strata::nano::run(argc,argv);}
    catch(const std::exception& e) {std::cerr<<"[nano] "<<e.what()<<'\n';return 1;}
}
