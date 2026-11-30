#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

namespace {
using I8 = int8_t;
using U = unsigned;
constexpr int T = 256, TILE = 128, BK = 64, V = TILE * BK / 16;
constexpr U ALL = 0xffffffffu;

__device__ __forceinline__ unsigned char quant(int acc, float scale, int z) {
    float x = __fmul_rn(__int2float_rn(acc), scale);
    x = fminf(float(127-z), fmaxf(float(-128-z), x));
    return (unsigned char)(__float2int_rn(x) + z);
}

__device__ __forceinline__ int dot4(U a, U b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a((int)a, (int)b, c);
#else
    for (int i=0; i<4; ++i) c += (I8)(a>>(8*i)) * (I8)(b>>(8*i));
    return c;
#endif
}

// Each packed vector is one lane's four 8x8x16 operand fragments.
struct Prep { U transpose[T/32][128]; int sums[T/32][32]; };

template<bool Right, bool Full, bool Bias>
__device__ __forceinline__ void pack_axis(
        const I8* p, uint4* packed, int* corr, int axis, int limit,
        int N, int K, int stages, int za, int zb, Prep& sm) {
    int t=threadIdx.x, lane=t&31, warp=t>>5, base=32*axis;
    int group=lane>>2, part=lane&3;
    int sums[4]={};

    for (int q=warp; q<4*stages; q+=T/32) {
        uint4 frag;
        if (Full && Right) {
            // Transpose a 4x4 byte patch in registers, then exchange across the warp.
            int rr=q*16+(lane>>3)*4, cc=base+4*(lane&7);
            const I8* ptr=p+rr*N+cc;
            U a=*reinterpret_cast<const U*>(ptr),     b=*reinterpret_cast<const U*>(ptr+N);
            U c=*reinterpret_cast<const U*>(ptr+2*N), d=*reinterpret_cast<const U*>(ptr+3*N);
            U e=__byte_perm(a,b,0x5140), f=__byte_perm(c,d,0x5140);
            U h=__byte_perm(a,b,0x7362), j=__byte_perm(c,d,0x7362);
            U cols[4]={__byte_perm(e,f,0x5410),__byte_perm(e,f,0x7632),
                       __byte_perm(h,j,0x5410),__byte_perm(h,j,0x7632)};
            #pragma unroll
            for (int i=0;i<4;++i) {
                int col=4*(lane&7)+i;
                sm.transpose[warp][((col&7)*4+(lane>>3))*4+(col>>3)]=cols[i];
            }
            __syncwarp();
            frag=reinterpret_cast<const uint4*>(sm.transpose[warp])[lane];
            __syncwarp();
        } else {
            U a[4];
            #pragma unroll
            for (int i=0;i<4;++i) {
                int rc=base+8*i+group, kk=16*q+4*part;
                if (Full) a[i]=*reinterpret_cast<const U*>(p+rc*K+kk);
                else {
                    U x=0;
                    #pragma unroll
                    for (int h=0;h<4;++h)
                        if (rc<limit && kk+h<K)
                            x |= U((unsigned char)p[Right?(kk+h)*N+rc:rc*K+kk+h]) << (8*h);
                    a[i]=x;
                }
            }
            frag=make_uint4(a[0],a[1],a[2],a[3]);
        }

        int at=((axis/4)*stages+q/4)*V+((q%4)*4+axis%4)*32+lane;
        packed[at]=frag;
        if (Bias) {
            sums[0]=dot4(frag.x,0x01010101u,sums[0]);
            sums[1]=dot4(frag.y,0x01010101u,sums[1]);
            sums[2]=dot4(frag.z,0x01010101u,sums[2]);
            sums[3]=dot4(frag.w,0x01010101u,sums[3]);
        }
    }

    if (Bias) {
        #pragma unroll
        for (int i=0;i<4;++i) {
            int x=sums[i];
            x+=__shfl_xor_sync(ALL,x,1);
            x+=__shfl_xor_sync(ALL,x,2);
            if (!part) sm.sums[warp][8*i+group]=x;
        }
        __syncthreads();
        if (t<32) {
            int total=0;
            #pragma unroll
            for (int w=0;w<T/32;++w) total+=sm.sums[w][t];
            corr[base+t]=Right ? -za*total : zb*(K*za-total);
        }
    }
}

template<bool Full,bool Bias>
__global__ void pack(const I8* A,const I8* B,uint4* ap,uint4* bp,int* ra,int* cb,
                     int M,int N,int K,int stages,int mt,int za,int zb) {
    __shared__ __align__(16) Prep sm;
    int id=blockIdx.x;
    if (id<4*mt) pack_axis<false,Full,Bias>(A,ap,ra,id,M,N,K,stages,za,zb,sm);
    else         pack_axis<true, Full,Bias>(B,bp,cb,id-4*mt,N,N,K,stages,za,zb,sm);
}

__device__ __forceinline__ void mma8(int2& d,U a,U b) {
#if __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                 "{%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(d.x),"+r"(d.y) : "r"(a),"r"(b));
#else
    int l=threadIdx.x&31;
    #pragma unroll
    for(int p=0;p<4;++p) {
        U av=__shfl_sync(ALL,a,(l&28)+p);
        U b0=__shfl_sync(ALL,b,8*(l&3)+p);
        U b1=__shfl_sync(ALL,b,8*(l&3)+4+p);
        d.x=dot4(av,b0,d.x);
        d.y=dot4(av,b1,d.y);
    }
#endif
}

union __align__(16) Slab {
    struct { uint4 a[2][V], b[2][V]; } k;
    unsigned short out[TILE][72]; // 144-byte pitch spreads rows across banks.
};

struct Stage { uint4 a0,a1,b0,b1; };

__device__ __forceinline__ uint4 load16(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ Stage fetch(const uint4* a,const uint4* b,int t) {
    Stage v={load16(a+t),load16(a+t+T),load16(b+t),load16(b+t+T)};
    return v;
}

__device__ __forceinline__ void put(Slab& s,int page,int t,const Stage& v) {
    s.k.a[page][t]=v.a0; s.k.a[page][t+T]=v.a1;
    s.k.b[page][t]=v.b0; s.k.b[page][t+T]=v.b1;
}

__device__ __forceinline__ void compute(
        Slab& s,int page,int am,int bn,int lane,int2 (&d)[4][8]) {
    #pragma unroll
    for (int q=0;q<4;++q) {
        uint4 a=s.k.a[page][(q*4+am)*32+lane];
        uint4 b=s.k.b[page][(q*4+bn)*32+lane];
        uint4 c=s.k.b[page][(q*4+bn+1)*32+lane];
        U av[4]={a.x,a.y,a.z,a.w};
        U bv[8]={b.x,b.y,b.z,b.w,c.x,c.y,c.z,c.w};
        #pragma unroll
        for (int i=0;i<4;++i) {
            #pragma unroll
            for (int j=0;j<8;++j) mma8(d[i][j],av[i],bv[j]);
        }
    }
}

template<bool Full,bool Bias>
__global__ __launch_bounds__(T,2) void gemm(
        const uint4* __restrict__ ap,const uint4* __restrict__ bp,
        const int* ra,const int* cb,I8* __restrict__ C,
        int M,int N,int stages,int mt,float scale,int zc) {
    int tm=8*blockIdx.y+(blockIdx.x&7), tn=blockIdx.x>>3;
    if (tm>=mt) return;
    __shared__ Slab sm;
    int t=threadIdx.x, warp=t>>5, lane=t&31, am=warp>>1, bn=2*(warp&1);
    const uint4* a=ap+tm*stages*V;
    const uint4* b=bp+tn*stages*V;
    int2 d[4][8]={};

    put(sm,0,t,fetch(a,b,t));
    __syncthreads();
    int page=0;
    for (int k=1;k<stages;++k) {
        a+=V; b+=V;
        Stage next=fetch(a,b,t);
        compute(sm,page,am,bn,lane,d);
        page^=1;
        put(sm,page,t,next);
        __syncthreads();
    }
    compute(sm,page,am,bn,lane,d);
    __syncthreads();

    int2 col[8];
    if (Bias) {
        #pragma unroll
        for(int j=0;j<8;++j)
            col[j]=*reinterpret_cast<const int2*>(cb+tn*TILE+bn*32+8*j+2*(lane&3));
    }
    #pragma unroll
    for(int i=0;i<4;++i) {
        int r=32*am+8*i+(lane>>2), row=Bias?ra[tm*TILE+r]:0;
        #pragma unroll
        for(int j=0;j<8;++j) {
            int a0=d[i][j].x, a1=d[i][j].y;
            if(Bias) { a0+=row+col[j].x; a1+=row+col[j].y; }
            unsigned x=quant(a0,scale,zc), y=quant(a1,scale,zc);
            sm.out[r][bn*16+4*j+(lane&3)]=(unsigned short)(x|(y<<8));
        }
    }
    __syncthreads();

    #pragma unroll
    for(int i=t;i<TILE*TILE/16;i+=T) {
        int r=i/8,c=(i%8)*16, gy=tm*TILE+r,gx=tn*TILE+c;
        if(Full || (gy<M && gx<N)) {
            I8* dst=C+gy*N+gx;
            const unsigned short* src=&sm.out[r][c/2];
            if(Full || (gx+15<N && !(uintptr_t(dst)&15u)))
                *reinterpret_cast<uint4*>(dst)=*reinterpret_cast<const uint4*>(src);
            else {
                #pragma unroll
                for(int u=0;u<16;++u)
                    if(gx+u<N) dst[u]=reinterpret_cast<const I8*>(src)[u];
            }
        }
    }
}

// Small or skinny inputs need no packing allocation.
__global__ void small(const I8* A,const I8* B,I8* C,int M,int N,int K,
                      float scale,int za,int zb,int zc) {
    __shared__ int a[16][16], b[16][16];
    int x=threadIdx.x,y=threadIdx.y,r=16*blockIdx.y+y,c=16*blockIdx.x+x,sum=0;
    for(int k=0;k<K;k+=16) {
        a[y][x]=(r<M && k+x<K)?int(A[r*K+k+x])-za:0;
        b[y][x]=(k+y<K && c<N)?int(B[(k+y)*N+c])-zb:0;
        __syncthreads();
        #pragma unroll
        for(int j=0;j<16;++j) sum+=a[y][j]*b[j][x];
        __syncthreads();
    }
    if(r<M && c<N) C[r*N+c]=(I8)quant(sum,scale,zc);
}

template<bool Full,bool Bias>
void run(const I8* A,const I8* B,I8* C,int M,int N,int K,int za,int zb,int zc,
         float scale,uint4* ap,uint4* bp,int* ra,int* cb,int mt,int nt,int stages) {
    pack<Full,Bias><<<4*(mt+nt),T>>>(A,B,ap,bp,ra,cb,M,N,K,stages,mt,za,zb);
    gemm<Full,Bias><<<dim3(8*nt,(mt+7)/8),T>>>(ap,bp,ra,cb,C,M,N,stages,mt,scale,zc);
}
} // namespace

extern "C" void solve(const int8_t* A,const int8_t* B,int8_t* C,int M,int N,int K,
                      float scale_A,float scale_B,float scale_C,int zero_point_A,
                      int zero_point_B,int zero_point_C) {
    // Above 256 every nonzero integer dot already saturates, for any legal zC.
    float scale=fminf(256.0f,(scale_A*scale_B)/scale_C);
    int mt=(M+127)/128, nt=(N+127)/128, ks=(K+63)/64;
    size_t va=size_t(mt)*ks*V, vb=size_t(nt)*ks*V;
    size_t bytes=(va+vb)*sizeof(uint4)+size_t(mt+nt)*TILE*sizeof(int);
    void* mem=nullptr;
    bool pooled=false;
    if(M>=32 && N>=32 && K>=32 && 1LL*M*N*K>=524288) {
        pooled=(cudaMallocAsync(&mem,bytes,0)==cudaSuccess);
        if(!pooled && cudaMalloc(&mem,bytes)!=cudaSuccess) mem=nullptr;
    }
    if(!mem) {
        small<<<dim3((N+15)/16,(M+15)/16),dim3(16,16)>>>
            (A,B,C,M,N,K,scale,zero_point_A,zero_point_B,zero_point_C);
        return;
    }

    auto ap=static_cast<uint4*>(mem), bp=ap+va;
    auto ra=reinterpret_cast<int*>(bp+vb), cb=ra+mt*TILE;
    bool full=!(M%128 || N%128 || K%64 || (uintptr_t(A)&3u) ||
                 (uintptr_t(B)&3u) || (uintptr_t(C)&15u));
    bool bias=zero_point_A!=0 || zero_point_B!=0;
    if(full && bias) run<true,true>(A,B,C,M,N,K,zero_point_A,zero_point_B,zero_point_C,scale,ap,bp,ra,cb,mt,nt,ks);
    else if(full)    run<true,false>(A,B,C,M,N,K,zero_point_A,zero_point_B,zero_point_C,scale,ap,bp,ra,cb,mt,nt,ks);
    else if(bias)    run<false,true>(A,B,C,M,N,K,zero_point_A,zero_point_B,zero_point_C,scale,ap,bp,ra,cb,mt,nt,ks);
    else             run<false,false>(A,B,C,M,N,K,zero_point_A,zero_point_B,zero_point_C,scale,ap,bp,ra,cb,mt,nt,ks);
    if(pooled) cudaFreeAsync(mem,0); else cudaFree(mem);
}
