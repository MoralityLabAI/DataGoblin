#include "async256.h"
#include "dynamic256_protocol.hh"
#include <array>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>

namespace {
using namespace dg_dynamic;
using Clock = std::chrono::steady_clock;
// FNV-1a over explicit little-endian fields; corruption check, not authentication.
void hash_word(uint64_t &h, uint64_t v, unsigned bytes) {
    for (unsigned i=0;i<bytes;++i) { h^=v&255u; h*=1099511628211ull; v>>=8; }
}
template<size_t N> uint64_t checksum(const Tag &t, const std::array<int32_t,N> &p) {
    uint64_t h=14695981039346656037ull;
    hash_word(h,t.epoch,8); hash_word(h,t.request,8); hash_word(h,t.step,4);
    hash_word(h,t.shard,4); hash_word(h,t.kind,4);
    for (auto v:p) hash_word(h,uint32_t(v),4);
    return h;
}
struct Command { Tag tag{}; std::array<int32_t,DG_S_WORDS> state{}; uint64_t check=0; unsigned fault=0; };
struct Reply { Tag tag{}; std::array<int32_t,DG_S_ROWS> dots{}; uint64_t check=0; bool ok=false; };
struct Slot {
    Worker worker;
    std::thread thread;
    Command command;
    Reply reply;
    bool pending=false, ready=false;
};
}
struct dg_async {
    std::mutex mu;
    std::condition_variable cv;
    Slot slots[DG_S_SHARDS];
    uint64_t epoch=0, request=0;
    bool stop=false, poisoned=false;

    void work(unsigned s) {
        auto &slot=slots[s];
        Reply previous{};
        for (;;) {
            Command cmd;
            {
                std::unique_lock<std::mutex> lock(mu);
                cv.wait(lock,[&]{return stop || slot.pending;});
                if (stop) return;
                cmd=slot.command; slot.pending=false;
                if (cmd.fault==DG_A_STALL) { cv.wait(lock,[&]{return stop;}); return; }
            }
            if (cmd.fault==DG_A_DROP_COMMAND) continue;
            Reply r;
            if (cmd.fault==DG_A_BAD_COMMAND) { ++cmd.tag.request; cmd.check=checksum(cmd.tag,cmd.state); }
            if (cmd.fault==DG_A_CORRUPT_COMMAND) cmd.state[0]^=1;
            r.ok=cmd.check==checksum(cmd.tag,cmd.state) &&
                 slot.worker.accept(cmd.tag,cmd.state.data(),r.dots.data(),r.tag);
            if (cmd.fault==DG_A_DROP_REPLY) continue;
            if (cmd.fault==DG_A_STALE_REPLY) ++r.tag.epoch;
            if (cmd.fault==DG_A_BAD_DOT) r.dots[0]=INT32_MAX;
            r.check=checksum(r.tag,r.dots);
            if (cmd.fault==DG_A_CORRUPT_REPLY) r.dots[0]^=1;
            if (cmd.fault==DG_A_DUPLICATE_REPLY) r=previous;
            previous=r;
            {
                std::lock_guard<std::mutex> lock(mu);
                if (stop) return;
                if (slot.ready) { stop=true; cv.notify_all(); return; }
                slot.reply=r; slot.ready=true;
            }
            cv.notify_all();
        }
    }
    void halt() {
        { std::lock_guard<std::mutex> lock(mu); stop=true; }
        cv.notify_all();
        for (auto &s:slots) if (s.thread.joinable()) s.thread.join();
    }
    ~dg_async() { halt(); }
    int fail(int code) { // called by coordinator only; no lock held
        poisoned=true;
        { std::lock_guard<std::mutex> lock(mu); stop=true; }
        cv.notify_all();
        return code;
    }
    int exchange(Kind kind, unsigned k, const int32_t *state,
                 int32_t (&d)[DG_S_SHARDS][DG_S_ROWS], Clock::time_point deadline,
                 const dg_async_fault *f, bool &injected) {
        std::unique_lock<std::mutex> lock(mu);
        if (Clock::now()>=deadline) return -ETIMEDOUT;
        if (stop) return -EPROTO;
        for (auto &s:slots) if (s.pending || s.ready) return -EPROTO;
        for (unsigned s=0;s<DG_S_SHARDS;++s) {
            auto &slot=slots[s];
            slot.command={}; slot.command.tag={epoch,request,k,s,kind};
            if (state) std::memcpy(slot.command.state.data(),state,DG_S_WORDS*sizeof(int32_t));
            if (f && !injected && f->shard==s && f->phase==unsigned(kind) && f->step==k) {
                slot.command.fault=f->kind; injected=true;
            }
            slot.command.check=checksum(slot.command.tag,slot.command.state);
            slot.pending=true;
        }
        cv.notify_all();
        auto all_ready=[&]{ for (const auto &s:slots) if (!s.ready) return false; return true; };
        if (!cv.wait_until(lock,deadline,[&]{return stop || all_ready();}) || Clock::now()>=deadline)
            return -ETIMEDOUT;
        if (stop) return -EPROTO;
        for (unsigned s=0;s<DG_S_SHARDS;++s) {
            auto &slot=slots[s]; const auto &r=slot.reply;
            const Tag expected{epoch,request,k,s,kind==round?dots:ack};
            if (!r.ok || !equal(r.tag,expected) || r.check!=checksum(r.tag,r.dots)) return -EPROTO;
            for (auto v:r.dots) {
                if (kind==round ? (v<-(1<<30) || v>(1<<30)) : v!=0) return -EPROTO;
            }
            std::memcpy(d[s],r.dots.data(),sizeof(d[s])); slot.ready=false;
        }
        return 0;
    }
};
extern "C" dg_async *dg_async_create(void) {
    try { return new dg_async; } catch (...) { return nullptr; }
}
extern "C" void dg_async_free(dg_async *c) { delete c; }
extern "C" int dg_async_load(dg_async *c,const int8_t *w) {
    if (!c || !w) return -EINVAL;
    if (c->poisoned) return -EPROTO;
    if (c->epoch==UINT64_MAX) return -EOVERFLOW;
    c->halt(); // no concurrent worker mutation during reload
    for (unsigned s=0;s<DG_S_SHARDS;++s) {
        auto &slot=c->slots[s]; slot.pending=false; slot.ready=false;
        if (!slot.worker.load(c->epoch+1,s,w)) return c->fail(-EPROTO);
    }
    ++c->epoch; c->request=0; c->stop=false;
    try {
        for (unsigned s=0;s<DG_S_SHARDS;++s) c->slots[s].thread=std::thread([c,s]{c->work(s);});
    } catch (...) { c->fail(-EAGAIN); c->halt(); return -EAGAIN; }
    return 0;
}
extern "C" int dg_async_run(dg_async *c,const int32_t *p,int32_t *out,dg_dyn_stats *stats,
                            unsigned timeout_ms,const dg_async_fault *f) {
    if (!c || !p || !out || p==out || !stats || !timeout_ms || timeout_ms>10000) return -EINVAL;
    if (c->poisoned) return -EPROTO;
    if (!c->epoch) return -ENODEV;
    const int lo=p[256],hi=p[257],tol=p[258];
    if (lo<1 || hi<lo || hi>DG_S_ROUNDS || tol<0 || tol>65535) return -EINVAL;
    for (int i=0;i<DG_S_N;++i) if (p[i]<-32768 || p[i]>32767) return -EINVAL;
    if (f && (f->kind<DG_A_DROP_COMMAND || f->kind>DG_A_CORRUPT_COMMAND || f->shard>=DG_S_SHARDS ||
              f->phase<begin || f->phase>end || (f->phase==begin ? f->step!=0 : !f->step || f->step>unsigned(hi)) ||
              (f->kind==DG_A_BAD_DOT && f->phase!=round) || (f->kind==DG_A_DUPLICATE_REPLY && f->phase==begin)))
        return -EINVAL;
    if (c->request==UINT64_MAX) return -EOVERFLOW;
    const auto deadline=Clock::now()+std::chrono::milliseconds(timeout_ms);
    ++c->request;
    bool injected=false;
    int32_t state[DG_S_WORDS]={},d[DG_S_SHARDS][DG_S_ROWS]={},result[DG_S_WORDS]={};
    std::memcpy(state,p,DG_S_N*sizeof(int32_t)); state[256]=1;
    int rc=c->exchange(begin,0,nullptr,d,deadline,f,injected);
    if (rc) return c->fail(rc);
    unsigned steps=0;
    for (int k=1;k<=hi;++k) {
        rc=c->exchange(round,unsigned(k),state,d,deadline,f,injected);
        if (rc) return c->fail(rc);
        int delta=0;
        for (int i=0;i<DG_S_N;++i) {
            int32_t v=state[i]+d[i/DG_S_ROWS][i%DG_S_ROWS]/256;
            if (v>32767) v=32767;
            if (v<-32768) v=-32768;
            int diff=v-state[i]; if (diff<0) diff=-diff;
            if (diff>delta) delta=diff;
            state[i]=v;
        }
        steps=unsigned(k); result[256]=k; result[257]=delta;
        if (k>=lo && delta<=tol) { result[258]=1; break; }
    }
    rc=c->exchange(end,steps,nullptr,d,deadline,f,injected);
    if (rc) return c->fail(rc);
    if (f && !injected) return c->fail(-ENOMSG);
    if (Clock::now()>=deadline) return c->fail(-ETIMEDOUT);
    std::memcpy(result,state,DG_S_N*sizeof(int32_t)); std::memcpy(out,result,sizeof(result));
    const uint64_t frames=2ull*DG_S_SHARDS*(steps+2);
    *stats={c->epoch,c->request,steps,frames,4ull*DG_S_SHARDS*(DG_S_WORDS+DG_S_ROWS)*steps,36ull*frames};
    return 0;
}
