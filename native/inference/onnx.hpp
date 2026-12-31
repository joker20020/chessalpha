#pragma once
#include "features.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#if defined(__MINGW32__) && !defined(_stdcall)
#define _stdcall __stdcall
#endif
#else
#include <dlfcn.h>
#endif
#include "../third_party/onnxruntime/onnxruntime_c_api.h"

namespace ca::pv {
using Batch=std::vector<Input>;
using Predictions=std::vector<Prediction>;
struct Backend {
    virtual ~Backend()=default;
    virtual Predictions run(const Batch& batch,bool auxiliary)=0;
    virtual std::string id() const=0;
};

// Resolve ORT lazily. No ONNX dependency for AB, NNUE or explicit bootstrap.
// Keep the runtime module loaded through process teardown (ORT owns TLS).
inline const OrtApi& ort_api(const std::string& path) {
    static const OrtApi* api=[&]() {
        auto file=nnue::utf8_path(path);
        if (!file.is_absolute()) throw nnue::ModelError("expected absolute ONNX Runtime path");
#ifdef _WIN32
        auto module=LoadLibraryExW(file.c_str(),nullptr,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        auto symbol=module?GetProcAddress(module,"OrtGetApiBase"):nullptr;
#else
        auto module=dlopen(file.c_str(),RTLD_NOW|RTLD_LOCAL);
        auto symbol=module?dlsym(module,"OrtGetApiBase"):nullptr;
#endif
        if (!symbol) throw nnue::ModelError("cannot load ONNX Runtime");
        decltype(&OrtGetApiBase) get;
        static_assert(sizeof(symbol)==sizeof(get));
        std::memcpy(&get,&symbol,sizeof(get));
        auto result=get()->GetApi(ORT_API_VERSION);
        if (!result) throw nnue::ModelError("unsupported ONNX Runtime");
        return result;
    }();
    return *api;
}

template<class T>
struct Owned {
    void (ORT_API_CALL *release)(T*);
    T* ptr=nullptr;
    ~Owned() { if (ptr) release(ptr); }
    Owned(const Owned&)=delete;
    explicit Owned(decltype(release) fn):release(fn){}
};

class Onnx final:public Backend {
    const OrtApi& api;
    Owned<OrtEnv> env{api.ReleaseEnv};
    Owned<OrtSession> session{api.ReleaseSession};
    Owned<OrtMemoryInfo> memory{api.ReleaseMemoryInfo};
    int channels,height,width,actions;
    size_t cuda_batch;
    // The session belongs to one batch worker. Reuse its host buffers.
    std::vector<float> input,policy,values,draws,remaining,factors,outcomes,regrets;
    bool rgsc=false,ranked=false;
    bool wdl=false,moves_left=false,rcas=false,action_wdl=false;
    std::string identity;

    void check(OrtStatus* status) const {
        if (!status) return;
        std::string error=api.GetErrorMessage(status);
        api.ReleaseStatus(status);
        throw nnue::ModelError(error);
    }
public:
    Onnx(const std::string& library,const std::string& file,const std::string& variant,int gpu,int batch):
        api(ort_api(library)),cuda_batch(gpu>=0?batch:0) {
        const bool xq=variant=="xiangqi";
        if (variant=="go" || variant=="gomoku") {
            channels=6;
            height=width=variant=="go"?19:15;
            actions=height*width+(variant=="go");
        } else {
            channels=xq?66:60;
            height=xq?10:8;
            width=xq?9:8;
            actions=xq?8100:4184;
        }
        std::ifstream stream(nnue::utf8_path(file),std::ios::binary|std::ios::ate);
        auto size=stream.tellg();
        if (size<=0 || size>512*1024*1024) throw nnue::ModelError("invalid ONNX model size");
        std::vector<char> data(static_cast<size_t>(size));
        if (!stream.seekg(0).read(data.data(),size)) throw nnue::ModelError("cannot read ONNX model");
        std::string format=std::string("ca-pv-v1-")+variant;
        identity=format+"-"+std::to_string(nnue::crc32(data.data(),data.size()));
        check(api.CreateEnv(ORT_LOGGING_LEVEL_ERROR,"ChessAlpha",&env.ptr));
        Owned<OrtSessionOptions> opt(api.ReleaseSessionOptions);
        check(api.CreateSessionOptions(&opt.ptr));
        check(api.SetIntraOpNumThreads(opt.ptr,1));
        check(api.SetInterOpNumThreads(opt.ptr,1));
        if (gpu>=0) {
            Owned<OrtCUDAProviderOptionsV2> cuda(api.ReleaseCUDAProviderOptions);
            check(api.CreateCUDAProviderOptions(&cuda.ptr));
            // Self-play produces many batch sizes. Avoid exhaustive cuDNN tuning
            // on each new size and keep FP32 parity with CPU search.
            auto device=std::to_string(gpu);
            const char* keys[]={"device_id","cudnn_conv_algo_search","use_tf32"};
            const char* values[]={device.c_str(),"HEURISTIC","0"};
            check(api.UpdateCUDAProviderOptions(cuda.ptr,keys,values,3));
            check(api.SessionOptionsAppendExecutionProvider_CUDA_V2(opt.ptr,cuda.ptr));
        }
        check(api.CreateSessionFromArray(env.ptr,data.data(),data.size(),opt.ptr,&session.ptr));
        check(api.CreateCpuMemoryInfo(OrtArenaAllocator,OrtMemTypeDefault,&memory.ptr));
        Owned<OrtModelMetadata> meta(api.ReleaseModelMetadata);
        check(api.SessionGetModelMetadata(session.ptr,&meta.ptr));
        OrtAllocator* alloc=nullptr;
        check(api.GetAllocatorWithDefaultOptions(&alloc));
        char* tag=nullptr;
        check(api.ModelMetadataLookupCustomMetadataMap(meta.ptr,alloc,"chessalpha",&tag));
        bool valid=tag && format==tag;
        if (tag) alloc->Free(alloc,tag);
        if (!valid) throw nnue::ModelError("wrong policy variant or encoding");
        size_t count=0;
        check(api.SessionGetOutputCount(session.ptr,&count));
        for (size_t i=0;i<count;++i) {
            char* name=nullptr;
            check(api.SessionGetOutputName(session.ptr,i,alloc,&name));
            wdl |= std::string_view(name)=="draw";
            rcas |= std::string_view(name)=="rcas";
            rgsc |= std::string_view(name)=="rgsc";
            action_wdl |= std::string_view(name)=="action_wdl";
            moves_left |= std::string_view(name)=="moves_left";
            alloc->Free(alloc,name);
        }
        tag=nullptr;
        check(api.ModelMetadataLookupCustomMetadataMap(meta.ptr,alloc,"chessalpha.value",&tag));
        bool valid_value=!tag || (std::string_view(tag)=="wdl" ? wdl : !wdl);
        if (tag) alloc->Free(alloc,tag);
        if (!valid_value) throw nnue::ModelError("inconsistent ONNX draw output");
        tag=nullptr;
        check(api.ModelMetadataLookupCustomMetadataMap(meta.ptr,alloc,"chessalpha.moves_left",&tag));
        bool valid_moves=!tag || (moves_left && std::string_view(tag)=="plies");
        if (tag) alloc->Free(alloc,tag);
        if (!valid_moves) throw nnue::ModelError("expected moves_left in plies");
        tag=nullptr;
        check(api.ModelMetadataLookupCustomMetadataMap(meta.ptr,alloc,"chessalpha.rcas",&tag));
        bool valid_rcas=tag ? (rcas && xq && std::string_view(tag)=="v1") : !rcas;
        if (tag) alloc->Free(alloc,tag);
        if (!valid_rcas) throw nnue::ModelError("inconsistent RCAS output or unsupported encoding");
        tag=nullptr;
        check(api.ModelMetadataLookupCustomMetadataMap(meta.ptr,alloc,"chessalpha.rgsc",&tag));
        ranked=tag && std::string_view(tag)=="v1";
        bool valid_rgsc=tag ? rgsc && (ranked || std::string_view(tag)=="cold-v1") : !rgsc;
        if (tag) alloc->Free(alloc,tag);
        if (!valid_rgsc) throw nnue::ModelError("inconsistent RGSC output or unsupported encoding");
        tag=nullptr;
        check(api.ModelMetadataLookupCustomMetadataMap(meta.ptr,alloc,"chessalpha.action_wdl",&tag));
        bool valid_outcomes=tag ? (action_wdl && std::string_view(tag)=="wdl-v1") : !action_wdl;
        if (tag) alloc->Free(alloc,tag);
        if (!valid_outcomes) throw nnue::ModelError("inconsistent action WDL output");
        auto probe=run(Batch(2,Input(channels*height*width)),true);
        for (const auto& row:probe) {
            if (!std::isfinite(row.value) || std::abs(row.value)>1 ||
                !std::all_of(row.logits.begin(),row.logits.end(),[](float x){ return std::isfinite(x); }))
                throw nnue::ModelError("invalid ONNX model output");
        }
    }
    std::string id() const override { return identity; }
    Predictions run(const Batch& batch,bool auxiliary) override {
        // Changing the batch size rebuilds cuDNN convolution plans. Keep CUDA
        // shapes stable without waiting for extra games or returning padded rows.
        int64_t n=std::max(cuda_batch,batch.size());
        input.clear();
        input.reserve(n*channels*height*width);
        for (const auto& row:batch) {
            if (row.size()!=size_t(channels*height*width)) throw nnue::ModelError("bad input shape");
            input.insert(input.end(),row.begin(),row.end());
        }
        input.resize(n*channels*height*width,0.f);
        policy.resize(n*actions);
        values.resize(n);
        Owned<OrtValue> x(api.ReleaseValue),pi(api.ReleaseValue),v(api.ReleaseValue),d(api.ReleaseValue);
        auto bind=[&](auto& t,auto& floats,std::initializer_list<int64_t> shape){
            check(api.CreateTensorWithDataAsOrtValue(memory.ptr,floats.data(),floats.size()*sizeof(float),
                shape.begin(),shape.size(),ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,&t.ptr));
        };
        bind(x,input,{n,channels,height,width});
        bind(pi,policy,{n,actions});
        bind(v,values,{n,1});
        const char* in[]={"planes"};
        Owned<OrtValue> ml(api.ReleaseValue),aux(api.ReleaseValue);
        Owned<OrtValue> w(api.ReleaseValue),r(api.ReleaseValue);
        const char* out[7]={"logits","value"};
        OrtValue* outputs[7]={pi.ptr,v.ptr};
        size_t count=2;
        if (wdl) {
            draws.resize(n);
            bind(d,draws,{n,1});
            out[count]="draw";
            outputs[count++]=d.ptr;
        }
        if (moves_left) {
            remaining.resize(n);
            bind(ml,remaining,{n,1});
            out[count]="moves_left";
            outputs[count++]=ml.ptr;
        }
        if (rcas && auxiliary) {
            factors.resize(n*1801);
            bind(aux,factors,{n,1801});
            out[count]="rcas";
            outputs[count++]=aux.ptr;
        }
        if (action_wdl && auxiliary) {
            outcomes.resize(n*actions*3);
            bind(w,outcomes,{n,actions,3});
            out[count]="action_wdl";
            outputs[count++]=w.ptr;
        }
        if (rgsc) {
            regrets.resize(n*2);
            bind(r,regrets,{n,2});
            out[count]="rgsc";
            outputs[count++]=r.ptr;
        }
        const OrtValue* inputs[]={x.ptr};
        check(api.Run(session.ptr,nullptr,in,inputs,1,out,count,outputs));
        Predictions result;
        result.reserve(batch.size());
        for (size_t i=0;i<batch.size();++i) {
            auto begin=policy.begin()+i*actions;
            if (wdl && !(draws[i]>=0 && draws[i]+std::abs(values[i])<=1.00001f))
                throw nnue::ModelError("invalid WDL probabilities");
            if (moves_left && (!std::isfinite(remaining[i]) || remaining[i]<0))
                throw nnue::ModelError("invalid remaining ply prediction");
            result.push_back({{begin,begin+actions},values[i],wdl?draws[i]:-1.f,moves_left?remaining[i]:-1.f});
            if (rgsc) {
                auto g=regrets[2*i],rank=regrets[2*i+1];
                if (!(g>=0 && g<=4 && std::isfinite(rank)))
                    throw nnue::ModelError("invalid RGSC prediction");
                result.back().regret=g;
                result.back().rank=rank;
                result.back().ranked=ranked;
            }
            if (rcas && auxiliary) {
                auto first=factors.begin()+1801*i;
                if (!std::all_of(first,first+1801,[](float x){return std::isfinite(x);}) ||
                    first[1800]<0 || first[1800]>1) throw nnue::ModelError("invalid RCAS prediction");
                result.back().rcas.assign(first,first+1801);
            }
            if (action_wdl && auxiliary) {
                auto first=outcomes.begin()+i*actions*3;
                for (int j=0;j<actions*3;j+=3) {
                    auto a=first+j;
                    if (!(a[0]>=0 && a[1]>=0 && a[2]>=0 && a[0]<=1 && a[1]<=1 && a[2]<=1 &&
                          std::abs(a[0]+a[1]+a[2]-1.f)<=1e-5f))
                        throw nnue::ModelError("invalid action WDL probabilities");
                }
                result.back().action_wdl.assign(first,first+actions*3);
            }
        }
        return result;
    }
};
} // namespace ca::pv
