#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// T4 INT8 GEMM: pair B rows in shared memory and carry one K=16 fragment across the block barrier.
// Tile sizes below are in elements; the dot products accumulate exactly in int32.
namespace {
#define DEV __device__ __forceinline__
using I8 = int8_t;
using U = unsigned;
constexpr int T=256, BM=128, BN=128, BK=64;
constexpr U ALL=0xffffffffu;

DEV uint4 read16(const I8* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p) : "memory");
    return v;
}
template<bool Full>
DEV uint4 tile16(const I8* p,int r,int c,int rows,int ld) {
    if (Full) return read16(p+r*ld+c);
    uint4 v={};
    if (r<rows && c<ld) {
        const I8* x=p+r*ld+c;
        if (c+16<=ld && !(uintptr_t(x)&15)) return read16(x);
        #pragma unroll
        for (int i=0;i<16;i++) if (c+i<ld) reinterpret_cast<I8*>(&v)[i]=x[i];
    }
    return v;
}
DEV int sum4(U x,int s) {
#if __CUDA_ARCH__ >= 610
    return __dp4a((int)x,0x01010101,s);
#else
    for(int i=0;i<4;i++) s+=(I8)(x>>(8*i));
    return s;
#endif
}

// sum((A-za)*(B-zb)) = sum(A*B) + zb*(K*za-sum(A)) - za*sum(B).
// Compute the last two terms once per row/column, outside the matrix multiply.
template<bool Full>
__global__ void qmm_corrections(const I8* A,const I8* B,int* row,int* col,
                                int M,int N,int K,int mp,int za,int zb) {
    __shared__ int partial[32][33];
    int t=threadIdx.x,l=t&31,w=t>>5,b=blockIdx.x;
    if (b<mp/8) {
        int r=8*b+w,s=0;
        if (r<M && zb) {
            if (Full) {
                for (int k=16*l;k<K;k+=512) {
                    uint4 v=read16(A+r*K+k);
                    s=sum4(v.x,s); s=sum4(v.y,s); s=sum4(v.z,s); s=sum4(v.w,s);
                }
            } else for (int k=l;k<K;k+=32) s+=int(A[r*K+k]);
        }
        for (int d=16;d;d/=2) s+=__shfl_down_sync(ALL,s,d);
        if (!l) row[r]=r<M?zb*(K*za-s):0;
    } else {
        int base=32*(b-mp/8), j=4*(l&7), rr=4*w+(l>>3);
        int v[4]={};
        if (za) for (int k=rr;k<K;k+=32) {
            if (Full) {
                U x=*reinterpret_cast<const U*>(B+k*N+base+j);
                #pragma unroll
                for (int h=0;h<4;h++) v[h]+=(I8)(x>>(8*h));
            } else {
                #pragma unroll
                for (int h=0;h<4;h++) if (base+j+h<N) v[h]+=int(B[k*N+base+j+h]);
            }
        }
        #pragma unroll
        for (int h=0;h<4;h++) partial[rr][j+h]=v[h];
        __syncthreads();
        if (t<32) {
            int s=0;
            #pragma unroll
            for (int r=0;r<32;r++) s+=partial[r][t];
            col[base+t]=-za*s;
        }
    }
}

// Rotate 16-byte segments so the eight row addresses supplied to LDMATRIX use distinct bank groups.
DEV int ai(int r,int v) { return 4*r+(v^((r>>1)&3)); }
// B has 32 row pairs and 16 vector slots per pair; v is an eight-column slot.
DEV int bi(int pair,int v) { return 16*pair+(v^(v>>3)^(pair&7)); }
struct __align__(16) Page { uint4 a[512],b[512]; };
struct Stage { uint4 a0,a1,b0,b1; };

template<bool Full>
DEV Stage fetch(const I8* A,const I8* B,int mr,int nc,int kk,
                int M,int N,int K,int t) {
    int ar=mr+(t>>2), ac=kk+16*(t&3), br=kk+2*(t>>3), bc=nc+16*(t&7);
    return {tile16<Full>(A,ar,ac,M,K),tile16<Full>(A,ar+64,ac,M,K),
            tile16<Full>(B,br,bc,K,N),tile16<Full>(B,br+1,bc,K,N)};
}
template<int Selector>
DEV uint4 pair_cols(uint4 a,uint4 b) {
    return make_uint4(__byte_perm(a.x,b.x,Selector),__byte_perm(a.y,b.y,Selector),
                      __byte_perm(a.z,b.z,Selector),__byte_perm(a.w,b.w,Selector));
}
DEV void publish(Page& p,int t,const Stage& v) {
    int a=ai(t>>2,t&3), pair=t>>3, n=2*(t&7);
    p.a[a]=v.a0; p.a[a+256]=v.a1;
    // 0x6240 -> [a0,b0,a2,b2]; 0x7351 -> [a1,b1,a3,b3].
    // Each halfword now contains two K bytes from the SAME B column.
    p.b[bi(pair,n)]   = pair_cols<0x6240>(v.b0,v.b1);
    p.b[bi(pair,n+1)] = pair_cols<0x7351>(v.b0,v.b1);
}

template<bool Trans>
DEV uint4 matrix4(const uint4* ptr) {
    uint4 f;
#if __CUDA_ARCH__ >= 750
    U p=(U)__cvta_generic_to_shared(ptr);
    if (Trans)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(f.x),"=r"(f.y),"=r"(f.z),"=r"(f.w) : "r"(p) : "memory");
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(f.x),"=r"(f.y),"=r"(f.z),"=r"(f.w) : "r"(p) : "memory");
#else
    int l=threadIdx.x&31; U x[4];
    #pragma unroll
    for(int m=0;m<4;m++) {
        int r=Trans?2*(l&3):l/4;
        auto p=__shfl_sync(ALL,(unsigned long long)(uintptr_t)ptr,8*m+r);
        if (Trans) {
            auto q=__shfl_sync(ALL,(unsigned long long)(uintptr_t)ptr,8*m+r+1);
            x[m]=((const uint16_t*)(uintptr_t)p)[l/4] |
                 (U(((const uint16_t*)(uintptr_t)q)[l/4])<<16);
        } else x[m]=((const U*)(uintptr_t)p)[l&3];
    }
    f=make_uint4(x[0],x[1],x[2],x[3]);
#endif
    return f;
}
DEV void mma8(int2& d,U a,U b) {
#if __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                 "{%0,%1},{%2},{%3},{%0,%1};"
                 : "+r"(d.x),"+r"(d.y) : "r"(a),"r"(b));
#else
    int l=threadIdx.x&31;
    for(int p=0;p<4;p++) {
        U x=__shfl_sync(ALL,a,(l&28)+p);
        U y=__shfl_sync(ALL,b,8*(l&3)+p), z=__shfl_sync(ALL,b,8*(l&3)+4+p);
        for(int h=0;h<4;h++) {
            d.x+=(I8)(x>>(8*h))*(I8)(y>>(8*h));
            d.y+=(I8)(x>>(8*h))*(I8)(z>>(8*h));
        }
    }
#endif
}

// Registers for one K=16 slice: four 8-row A fragments and eight 8-column B fragments.
struct Frag { uint4 a,b0,b1; };
template<int Q>
DEV Frag fragment(const Page& p,int w,int l) {
    int r=32*(w>>1)+l, pair=8*Q+(l&7), slot=8*(w&1)+(l>>3);
    return {matrix4<false>(&p.a[ai(r,Q)]),matrix4<true>(&p.b[bi(pair,slot)]),
            matrix4<true>(&p.b[bi(pair,slot+4)])};
}
DEV void apply(const Frag& f,int2 (&d)[4][8]) {
    U a[4]={f.a.x,f.a.y,f.a.z,f.a.w};
    U b[8]={f.b0.x,f.b0.y,f.b0.z,f.b0.w,f.b1.x,f.b1.y,f.b1.z,f.b1.w};
    #pragma unroll
    for(int j=0;j<8;j++) {
        #pragma unroll
        for(int i=0;i<4;i++) mma8(d[i][j],a[i],b[j]);
    }
}
template<int Q>
DEV void step(const Page& p,int w,int l,int2 (&d)[4][8]) {
    apply(fragment<Q>(p,w,l),d);
}

// Saturating to int16 before adding zC is exact for a final int8 result.
DEV int rounded(int x,float scale,int zc) {
    float v=__fmul_rn(__int2float_rn(x),scale);
    short q;
    asm("cvt.rni.s16.f32 %0,%1;" : "=h"(q) : "f"(v));
    return int(q)+zc;
}
DEV U pack4(int a,int b,int c,int d) {
#if __CUDA_ARCH__ >= 720
    U v;
    asm("{ .reg .b32 t; cvt.pack.sat.s8.s32.b32 t,%4,%3,0; "
        "cvt.pack.sat.s8.s32.b32 %0,%2,%1,t; }"
        : "=r"(v) : "r"(a),"r"(b),"r"(c),"r"(d));
    return v;
#else
    int x[4]={a,b,c,d}; U v=0;
    for(int i=0;i<4;i++) v|=U((uint8_t)min(127,max(-128,x[i])))<<(8*i);
    return v;
#endif
}
// Four lanes exchange their 4x4 words so each lane can store 16 adjacent outputs.
DEV uint4 transpose4(uint4 v,int l) {
    bool lo=l&1,hi=l&2;
    U a=__shfl_xor_sync(ALL,lo?v.x:v.y,1), b=__shfl_xor_sync(ALL,lo?v.z:v.w,1);
    if(lo) {v.x=a;v.z=b;} else {v.y=a;v.w=b;}
    a=__shfl_xor_sync(ALL,hi?v.x:v.z,2); b=__shfl_xor_sync(ALL,hi?v.y:v.w,2);
    if(hi) {v.x=a;v.y=b;} else {v.z=a;v.w=b;}
    return v;
}

template<bool Full,bool Bias>
__global__ __launch_bounds__(T,2) void qmm_carry(const I8* __restrict__ A,const I8* __restrict__ B,
        I8* __restrict__ C,const int* row,const int* col,int M,int N,int K,float scale,int zc) {
    int mr=BM*(8*blockIdx.y+(blockIdx.x&7)), nc=BN*(blockIdx.x>>3);
    if (mr>=M) return;
    __shared__ Page s[2];
    int t=threadIdx.x,l=t&31,w=t>>5,page=0;
    int2 d[4][8]={};

    publish(s[0],t,fetch<Full>(A,B,mr,nc,0,M,N,K,t));
    __syncthreads();

    // At the barrier, the old page's last 16 K values live in carry.
    // The first iteration has no carry; the final apply drains the last one.
    Frag carry;
    #pragma unroll 1
    for(int kk=0;;kk+=BK) {
        bool more=kk+BK<K;
        Stage next;
        if(more) next=fetch<Full>(A,B,mr,nc,kk+BK,M,N,K,t);

        // These reads are independent of the previous page's saved fragment.
        Frag head=fragment<0>(s[page],w,l);
        if(kk) apply(carry,d);
        apply(head,d);
        step<1>(s[page],w,l,d);

        if(more) publish(s[page^1],t,next);
        step<2>(s[page],w,l,d);
        carry=fragment<3>(s[page],w,l);

        if(!more) break;
        __syncthreads();
        page^=1;
    }
    apply(carry,d);

    int cb=nc+64*(w&1), rb=mr+32*(w>>1)+(l>>2);
    int4 bias[4];
    if(Bias) {
        #pragma unroll
        for(int j=0;j<4;j++) bias[j]=*reinterpret_cast<const int4*>(col+cb+16*j+4*(l&3));
    }
    #pragma unroll
    for(int i=0;i<4;i++) {
        int r=rb+8*i, adj=Bias?row[r]:0; U q[4];
        #pragma unroll
        for(int j=0;j<4;j++) {
            int2 e=d[i][2*j], o=d[i][2*j+1];
            if(Bias) {e.x+=adj+bias[j].x; o.x+=adj+bias[j].y;
                      e.y+=adj+bias[j].z; o.y+=adj+bias[j].w;}
            q[j]=pack4(rounded(e.x,scale,zc),rounded(o.x,scale,zc),
                       rounded(e.y,scale,zc),rounded(o.y,scale,zc));
        }
        uint4 out=transpose4(make_uint4(q[0],q[1],q[2],q[3]),l);
        int c=cb+16*(l&3);
        if(Full || (r<M&&c<N)) {
            I8* dst=C+r*N+c;
            if(Full || (c+16<=N && !(uintptr_t(dst)&15))) *reinterpret_cast<uint4*>(dst)=out;
            else for(int j=0;j<16 && c+j<N;j++) dst[j]=reinterpret_cast<const I8*>(&out)[j];
        }
    }
}

__global__ void qmm_small(const I8* A,const I8* B,I8* C,int M,int N,int K,
                          float scale,int za,int zb,int zc) {
    __shared__ int a[16][16], b[16][16];
    int x=threadIdx.x,y=threadIdx.y,r=16*blockIdx.y+y,c=16*blockIdx.x+x,sum=0;
    for(int k=0;k<K;k+=16) {
        a[y][x]=(r<M && k+x<K)?int(A[r*K+k+x])-za:0;
        b[y][x]=(k+y<K && c<N)?int(B[(k+y)*N+c])-zb:0;
        __syncthreads();
        #pragma unroll
        for(int j=0;j<16;j++) sum+=a[y][j]*b[j][x];
        __syncthreads();
    }
    if(r<M && c<N) C[r*N+c]=(I8)min(127,max(-128,rounded(sum,scale,zc)));
}

template<bool Full>
void run(const I8* A,const I8* B,I8* C,int M,int N,int K,float scale,int za,int zb,int zc,
         int* work,int mp,int np) {
    dim3 grid(8*(np/BN),(mp/BM+7)/8);
    if(work) {
        int* col=work+mp;
        qmm_corrections<Full><<<mp/8+np/32,T>>>(A,B,work,col,M,N,K,mp,za,zb);
        qmm_carry<Full,true><<<grid,T>>>(A,B,C,work,col,M,N,K,scale,zc);
    } else qmm_carry<Full,false><<<grid,T>>>(A,B,C,nullptr,nullptr,M,N,K,scale,zc);
}
#undef DEV
} // namespace

extern "C" void solve(const int8_t* A,const int8_t* B,int8_t* C,int M,int N,int K,
                      float scale_A,float scale_B,float scale_C,int zero_point_A,
                      int zero_point_B,int zero_point_C) {
    // For a positive scale >= 256, any nonzero integer dot already saturates
    // the int8 result, even after adding zC. Capping also handles scale overflow.
    float scale=fminf(256.0f,(scale_A*scale_B)/scale_C);
    int mp=((M+127)/128)*128, np=((N+127)/128)*128;
    bool large=M>=32 && N>=32 && K>=32 && 1LL*M*N*K>=524288;
    bool pooled=false; int* work=nullptr;
    if(large && (zero_point_A || zero_point_B)) {
        size_t bytes=size_t(mp+np)*sizeof(int);
        pooled=cudaMallocAsync((void**)&work,bytes,0)==cudaSuccess;
        if(!pooled && cudaMalloc((void**)&work,bytes)!=cudaSuccess) large=false;
    }
    if(!large) {
        qmm_small<<<dim3((N+15)/16,(M+15)/16),dim3(16,16)>>>
            (A,B,C,M,N,K,scale,zero_point_A,zero_point_B,zero_point_C);
        return;
    }
    bool full=M%128==0 && N%128==0 && K%64==0 &&
              !((uintptr_t(A)|uintptr_t(B)|uintptr_t(C))&15);
    if(full) run<true>(A,B,C,M,N,K,scale,zero_point_A,zero_point_B,zero_point_C,work,mp,np);
    else     run<false>(A,B,C,M,N,K,scale,zero_point_A,zero_point_B,zero_point_C,work,mp,np);
    if(work) {if(pooled) cudaFreeAsync(work,0); else cudaFree(work);}
}
