// Publish bounded, current block liveness from native operation names.
// No profiling events, device waits, output reads, sample thread, or logs.
#define WIN32_LEAN_AND_MEAN
#define INTEL_NO_MACRO_BODY
#include <windows.h>
#include "itt-reference/ittnotify.h"
#include <array>
#include <type_traits>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <regex>
#include <string_view>
#include <bitset>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

using P=void*;
using I=int32_t;
using U=uint32_t;
using V=uint64_t;
struct CallbackData { I site; U correlation; V* stash; const char* name; const void* params; void* ret; };
using Callback=void (CALLBACK *)(I, CallbackData*, P);
using HookCreate=I (WINAPI *)(P,Callback,P,P*);
using HookPoint=I (WINAPI *)(P,I,U);
using HookControl=I (WINAPI *)(P);

struct Hook { P handle; HookControl disable, release; };
static std::array<Hook,2> hooks{};
constexpr int width=128, first=4, token=first+3*width, ngram=token+1, mtp=token+2, words=mtp+1;
static volatile LONG* view=nullptr;
static bool mtp_enabled=false, draft_labels_unique=false;
static std::string token_graph, draft_graph;
enum Role { unknown=0, token_role=1, draft_role=2 };
struct Round { Role role=unknown; std::bitset<words> published{}; };
static thread_local std::array<Round,16> gpu_rounds{}, cpu_rounds{};
static thread_local unsigned gpu_round=0, cpu_round=0;
static constexpr int infer_label=words, token_label=words+1, draft_label=words+2;
static std::atomic<bool> request_images{false};
static int classify(const std::string& n) {
    for(const char* prefix : {"SyncInferenceGPU::infer::","SyncInferenceCPU::infer::"}) {
        const auto size=std::strlen(prefix);
        if(n.compare(0,size,prefix)==0) {
            if(!token_graph.empty() && n.compare(size,std::string::npos,token_graph)==0)return token_label;
            if(!draft_graph.empty() && n.compare(size,std::string::npos,draft_graph)==0)return draft_label;
            return infer_label;
        }
    }
    if (n.rfind("result:",0)==0 || n.rfind("input_layout:",0)==0 || n.rfind("data:",0)==0 ||
        n.rfind("mutable_data:",0)==0 || n.rfind("reorder:",0)==0) return -1;
    const auto suffix=std::string("/ov_ext::embedding/Gather");
    if (n.rfind("__module.ngram_embeddings.",0)==0 && n.size()>=suffix.size() &&
        n.compare(n.size()-suffix.size(),suffix.size(),suffix)==0) return ngram;
    if (n=="ov_ext::embedding/Gather" || n=="gathercompressed:ov_ext::embedding/Gather" ||
        n=="gather:ov_ext::embedding/Gather") return token;
    static const std::regex draft(R"((^|^[a-z0-9_]+:)__module\.layers\.0\.(?:self_attn|mlp)\.)",std::regex::optimize);
    static const std::regex decoder(R"((?:language_model\.|model\.model\.|model\.)layers\.([0-9]{1,3})\.)",std::regex::optimize);
    static const std::regex encoder(R"((?:^|[^A-Za-z0-9_])(?:__module\.)?blocks\.([0-9]{1,3})(?:\.|/))",std::regex::optimize);
    static const std::regex expert(R"((?:language_model\.|model\.model\.|model\.)layers\.[0-9]{1,3}\.(?:mlp|block_sparse_moe)\.experts(?:[./]|$))",std::regex::optimize);
    if (std::regex_search(n,draft)) return mtp;
    const auto unique=[&](const std::regex& r) {
        auto id=-1;
        for (auto i=std::sregex_iterator(n.begin(),n.end(),r);i!=std::sregex_iterator{};++i) {
            const auto v=std::stoi((*i)[1].str());
            if (v>=width || (id>=0 && id!=v)) return -2;
            id=v;
        }
        return id;
    };
    const int d=unique(decoder), e=unique(encoder);
    if(d==-2 || e==-2 || (d>=0&&e>=0))return -1;
    if(d>=0)return first+d+(std::regex_search(n,expert)?width:0);
    if(e>=0)return first+2*width+e;
    return -1;
}
static void mark(int slot, Round* round) noexcept {
    if (!view || !view[0] || slot<0) return;
    const bool images=request_images.load(std::memory_order_relaxed);
    // CPU request phase names can be rewritten by OpenVINO. On image
    // requests a bare Gather is not evidence that the token graph ran.
    if (slot>=words || (slot==mtp && (!mtp_enabled || (!draft_labels_unique && (!round || round->role!=draft_role)))) ||
        (slot>=first+2*width && slot<token && !images) ||
        (slot==token && images && (!round || round->role!=token_role))) return;
    if(round) {
        if(round->published.test(slot))return;
        round->published.set(slot);
    }
    InterlockedIncrement(view+slot);
}

static thread_local unsigned depth=0, cpu_depth=0;
struct Named {
    __itt_string_handle itt{};
    std::string name;
    int slot;
    explicit Named(std::string s):name(std::move(s)),slot(classify(name)) { itt.strA=name.c_str(); }
};
static_assert(std::is_standard_layout_v<Named>);
struct Scope { Named* label; bool reported; };
static thread_local std::array<Scope,128> stack{};
static thread_local std::array<Named*,128> cpu_stack{};
static std::mutex intern_lock;
static std::unordered_map<std::string,std::unique_ptr<Named>> labels;
static __itt_domain domain_on{1,"ov::op::gpu",nullptr,0,nullptr,nullptr};
static __itt_domain domain_cpu{1,"ov::op::cpu::details",nullptr,0,nullptr,nullptr};
static __itt_domain domain_gpu_infer{1,"ov::phases::gpu::inference",nullptr,0,nullptr,nullptr};
static __itt_domain domain_cpu_infer{1,"ov::phases::cpu::inference",nullptr,0,nullptr,nullptr};
static __itt_domain domain_off{0,"unused",nullptr,0,nullptr,nullptr};
static __itt_string_handle* intern(const char* x) noexcept {
    if(!x)return nullptr;
    // OpenVINO may ask for the same handle on every dispatch. Reuse its
    // process-lifetime name on this thread without allocating or taking a lock.
    static thread_local std::array<Named*,8192> recent{};
    const std::string_view input{x};
    auto& hit=recent[std::hash<std::string_view>{}(input)&(recent.size()-1)];
    if(hit && std::string_view(hit->name)==input)return &hit->itt;
    try {
        std::lock_guard<std::mutex> l(intern_lock);
        auto i=labels.find(x);
        if(i!=labels.end()){hit=i->second.get();return &hit->itt;}
        if(labels.size()>=32768)return nullptr;
        auto n=std::make_unique<Named>(x);
        auto* raw=n.get();
        labels.emplace(x,std::move(n));
        hit=raw;
        return &hit->itt;
    } catch(...) {return nullptr;}
}
#define X extern "C" __declspec(dllexport)
X const char* ITTAPI lr_api__itt_api_version() { return "LazyRig host-ledger lab"; }
X __itt_domain* ITTAPI lr_api__itt_domain_createA(const char* name) {
    return name && std::strcmp(name,"ov::op::gpu")==0 ? &domain_on :
        name && std::strcmp(name,"ov::op::cpu::details")==0 ? &domain_cpu :
        name && std::strcmp(name,"ov::phases::gpu::inference")==0 ? &domain_gpu_infer :
        name && std::strcmp(name,"ov::phases::cpu::inference")==0 ? &domain_cpu_infer : &domain_off;
}
X __itt_domain* ITTAPI lr_api__itt_domain_createW(const wchar_t* name) {
    return name && std::wcscmp(name,L"ov::op::gpu")==0 ? &domain_on :
        name && std::wcscmp(name,L"ov::op::cpu::details")==0 ? &domain_cpu :
        name && std::wcscmp(name,L"ov::phases::gpu::inference")==0 ? &domain_gpu_infer :
        name && std::wcscmp(name,L"ov::phases::cpu::inference")==0 ? &domain_cpu_infer : &domain_off;
}
X __itt_string_handle* ITTAPI lr_api__itt_string_handle_createA(const char* n) { return intern(n); }
X __itt_string_handle* ITTAPI lr_api__itt_string_handle_createW(const wchar_t* n) {
    if(!n)return nullptr;
    char utf8[384]={};
    return WideCharToMultiByte(CP_UTF8,0,n,-1,utf8,sizeof(utf8),nullptr,nullptr)>0 ? intern(utf8) : nullptr;
}
X void ITTAPI lr_api__itt_task_begin(const __itt_domain* d,__itt_id,__itt_id,__itt_string_handle* n) {
    if(d==&domain_gpu_infer||d==&domain_cpu_infer){
        const auto label=n?reinterpret_cast<Named*>(n)->slot:-1;
        auto& current=d==&domain_gpu_infer?gpu_round:cpu_round;
        auto& pending=d==&domain_gpu_infer?gpu_rounds:cpu_rounds;
        const auto i=current++;
        if(i<pending.size()){
            auto& stage=pending[i];
            stage.role=label==token_label?token_role:label==draft_label?draft_role:unknown;
            stage.published.reset();
        }
        return;
    }
    if(d==&domain_cpu){
        const auto i=cpu_depth++;
        if(i<cpu_stack.size())cpu_stack[i]=n ? reinterpret_cast<Named*>(n) : nullptr;
        return;
    }
    if(d!=&domain_on)return;
    const auto i=depth++;
    if(i<stack.size())stack[i]={n ? reinterpret_cast<Named*>(n) : nullptr,false};
}
X void ITTAPI lr_api__itt_task_end(const __itt_domain* d) {
    if(d==&domain_on&&depth){--depth;return;}
    if(d==&domain_gpu_infer){if(gpu_round)--gpu_round;return;}
    if(d==&domain_cpu_infer){if(cpu_round)--cpu_round;return;}
    if(d!=&domain_cpu||!cpu_depth)return;
    const auto i=--cpu_depth;
    if(i<cpu_stack.size()&&cpu_stack[i]){
        const int slot=cpu_stack[i]->slot;
        // These are named operator completions, not CPU utilization.
        if(slot==token || slot==ngram || slot==mtp)
            mark(slot,cpu_round&&cpu_round<=cpu_rounds.size()?&cpu_rounds[cpu_round-1]:nullptr);
    }
}

static void (CALLBACK cl_edge)(I id, CallbackData* d, P) noexcept {
    if(id!=43||!d||d->site!=1||!d->ret||!view||!view[0]
       ||*static_cast<I*>(d->ret)!=0||!depth||depth>stack.size())return;
    auto& operation=stack[depth-1];
    if(!operation.label||operation.reported)return;
    operation.reported=true;
    mark(operation.label->slot,gpu_round&&gpu_round<=gpu_rounds.size()?&gpu_rounds[gpu_round-1]:nullptr);
}
static I start_tracer(const char* device_match, Hook& hook) {
    if(hook.handle)return 0;
    HMODULE cl=LoadLibraryExW(L"OpenCL.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
    if(!cl)return -11;
    auto p=[&](const char* n){return GetProcAddress(cl,n);};
    auto platform=reinterpret_cast<I(WINAPI *)(U,P*,U*)>(p("clGetPlatformIDs"));
    auto device=reinterpret_cast<I(WINAPI *)(P,V,U,P*,U*)>(p("clGetDeviceIDs"));
    auto info=reinterpret_cast<I(WINAPI *)(P,U,size_t,P,size_t*)>(p("clGetDeviceInfo"));
    auto ext=reinterpret_cast<P(WINAPI *)(P,const char*)>(p("clGetExtensionFunctionAddressForPlatform"));
    if(!platform||!device||!info||!ext)return -12;
    std::array<P,16> platforms{}; U np=0;
    if(platform(U(platforms.size()),platforms.data(),&np)||np>platforms.size())return -13;
    P match=nullptr,chosen=nullptr;
    for(U i=0;i<np;++i) {
        std::array<P,32> devices{}; U nd=0;
        if(device(platforms[i],4,U(devices.size()),devices.data(),&nd)||nd>devices.size())continue;
        for(U j=0;j<nd;++j){
            char name[256]={};
            if(!info(devices[j],0x102B,sizeof name,name,nullptr) && std::strstr(name,device_match)){
                if(match)return -15;
                chosen=platforms[i];match=devices[j];
            }
        }
    }
    if(!match)return -16; // lab is deliberately precise: no fallback to the B60
    auto create=reinterpret_cast<HookCreate>(ext(chosen,"clCreateTracingHandleINTEL"));
    auto point=reinterpret_cast<HookPoint>(ext(chosen,"clSetTracingPointINTEL"));
    auto on=reinterpret_cast<HookControl>(ext(chosen,"clEnableTracingINTEL"));
    auto off=reinterpret_cast<HookControl>(ext(chosen,"clDisableTracingINTEL"));
    auto destroy=reinterpret_cast<HookControl>(ext(chosen,"clDestroyTracingHandleINTEL"));
    if(!create||!point||!on||!off||!destroy)return -17;
    P h=nullptr;
    if(create(match,cl_edge,nullptr,&h)||!h)return -18;
    if(point(h,43,1)||on(h)){destroy(h);return -19;}
    hook={h,off,destroy};return 0;
}
X I lr_start_device(I device) {
    if (device<0 || device>=static_cast<I>(hooks.size()))return -1;
    return start_tracer(device==0?"B60":"Iris",hooks[device]);
}
X I lr_bind(void* buffer,I size,I use_mtp,const char* token_model,const char* draft_model) {
    try {
        token_graph=token_model?token_model:"";
        draft_graph=draft_model?draft_model:"";
    } catch(...) {return -2;}
    if(!buffer||size!=words||view)return -1;
    view=static_cast<volatile LONG*>(buffer);
    mtp_enabled=(use_mtp&1)!=0;
    draft_labels_unique=(use_mtp&2)!=0;
    return 0;
}
X void lr_begin(I has_images) {
    if(!view)return;
    InterlockedExchange(view,0);
    InterlockedIncrement(view+1); // Odd: request ownership is changing.
    for(int i=2;i<words;++i)view[i]=0;
    request_images.store(has_images!=0,std::memory_order_relaxed);
    InterlockedIncrement(view+1); // Even: the new request owns the buffer.
    InterlockedExchange(view,1);
}
X void lr_end() { if(view)InterlockedExchange(view,0); }
X void lr_stop() {
    lr_end();
    for(auto& hook:hooks)if(hook.handle && !hook.disable(hook.handle) &&
         !hook.release(hook.handle))hook={};
}
