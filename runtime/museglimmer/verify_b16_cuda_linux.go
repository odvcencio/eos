//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"fmt"
	"runtime"
	"unsafe"
)

const verifyB16CUDASrc = `
__constant__ float c_e2m1[16] = {0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f,-0.f,-.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f};
__device__ __forceinline__ float f16_to_f32(unsigned short h) { float x; asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h)); return x; }
__device__ __forceinline__ void decode_e2m1(unsigned int byteVal, float& a, float& b) { a=c_e2m1[byteVal&15]; b=c_e2m1[(byteVal>>4)&15]; }
__device__ __forceinline__ float ue4m3(unsigned char raw) { unsigned int b=raw&0x7f; if(b==0x7f)return 0.f; unsigned int e=b>>3; if(e==0)return (float)b*(1.f/512.f); return __uint_as_float(((e+120)<<23)|((b&7)<<20)); }
__device__ __forceinline__ float glimmer_block_sum_hd(float val, int tid, int headDim, float* wSum) {
    int warp=tid>>5, lane=tid&31, nWarps=(headDim+31)>>5;
    #pragma unroll
    for(int off=16;off>0;off>>=1) val+=__shfl_xor_sync(0xffffffffu,val,off);
    if(lane==0)wSum[warp]=val; __syncthreads(); float tot=0.f;
    for(int i=0;i<nWarps;++i)tot+=wSum[i]; return tot;
}
__device__ __forceinline__ float dot_group(uint2 c, const float* x) {
 float s=0.f,w0,w1; unsigned int words[2]={c.x,c.y};
 #pragma unroll
 for(int j=0;j<8;++j){decode_e2m1((words[j>>2]>>(8*(j&3)))&255,w0,w1); s=fmaf(w0,x[2*j],s);s=fmaf(w1,x[2*j+1],s);} return s;
}
extern "C" __global__ __launch_bounds__(128,4) void glimmer_nvfp4_gemv_b16(const unsigned char* __restrict__ wCodes,const unsigned char* __restrict__ wScales,float wGlobalScale,const float* __restrict__ x,float* __restrict__ out,int rows,int cols,int batch) {
 int warp=threadIdx.x>>5,lane=threadIdx.x&31,row=blockIdx.x*4+warp,bBase=blockIdx.y*16; if(row>=rows||bBase>=batch)return;
 int validB=min(16,batch-bBase),groups=cols>>4; const unsigned char* rc=wCodes+(size_t)row*(cols>>1); const unsigned char* rs=wScales+(size_t)row*groups;
 float acc[16]; #pragma unroll
 for(int b=0;b<16;++b)acc[b]=0.f;
 for(int g=lane;g<groups;g+=32){uint2 c=*reinterpret_cast<const uint2*>(rc+(g<<3));float sc=ue4m3(rs[g]);
  for(int b=0;b<validB;++b)acc[b]=fmaf(dot_group(c,x+(size_t)(bBase+b)*cols+(g<<4)),sc,acc[b]);}
 for(int b=0;b<validB;++b){float s=acc[b]; #pragma unroll
  for(int off=16;off>0;off>>=1)s+=__shfl_down_sync(0xffffffffu,s,off); if(lane==0)out[(size_t)(bBase+b)*rows+row]=s*wGlobalScale;}
}
// Uses the same block reduction helper as the serial gate kernel.
extern "C" __global__ void glimmer_gqa_decode_gate_batch128(const float* __restrict__ q,const float* __restrict__ gate,const unsigned short* __restrict__ kCache,const unsigned short* __restrict__ vCache,float* __restrict__ out,int nQ,int nKV,int headDim,int basePos,int maxSlots,int isSliding,int slidingWindow,float attnScale) {
 __shared__ float wSum[8]; __shared__ float scores[2048]; __shared__ float vals[2048]; int qh=blockIdx.x,row=blockIdx.y,tid=threadIdx.x,seqLen=basePos+row+1,kvh=qh/(nQ/nKV); if(tid>=headDim)return; float m=-1e30f,den=0.f,acc=0.f;
 int start=0;if(isSliding&&slidingWindow>0&&seqLen>slidingWindow)start=seqLen-slidingWindow;
 for(int pos=start;pos<seqLen;++pos){int slot=isSliding?pos%maxSlots:pos;size_t base=((size_t)kvh*maxSlots+slot)*headDim; float qd=q[(size_t)row*nQ*headDim+(size_t)qh*headDim+tid]; float part=glimmer_block_sum_hd(qd*f16_to_f32(kCache[base+tid]),tid,headDim,wSum); if(tid==0)scores[pos-start]=part*attnScale; __syncthreads(); float score=scores[pos-start]; float nm=fmaxf(m,score),a=__expf(m-nm),b=__expf(score-nm); float vv=f16_to_f32(vCache[base+tid]); acc=acc*a+vv*b; den=den*a+b;m=nm; __syncthreads(); }
 out[(size_t)row*nQ*headDim+(size_t)qh*headDim+tid]=(acc/den)*gate[(size_t)row*nQ+qh];
}
`

type verifyB16Ops struct { mod, kGEMVB16, kGQADecodeGateBatch128 uintptr }

func openVerifyB16Ops(d nvfp4Driver, info CUDAHardwareInfo) (*verifyB16Ops, error) {
 ptx, err := compileNVRTCSourceToPTX(verifyB16CUDASrc, "verify_b16.cu", info.SMMajor, info.SMMinor); if err != nil { return nil, err }
 var mod uintptr; if err = cudaErr("cuModuleLoadData", d.load(&mod, unsafe.Pointer(&ptx[0]))); err != nil { return nil, err }; runtime.KeepAlive(ptx)
 v:=&verifyB16Ops{mod:mod}; for _,s:=range []struct{name string; dst *uintptr}{{"glimmer_nvfp4_gemv_b16",&v.kGEMVB16},{"glimmer_gqa_decode_gate_batch128",&v.kGQADecodeGateBatch128}} { n:=append([]byte(s.name),0); if err=cudaErr("cuModuleGetFunction("+s.name+")",d.fn(s.dst,mod,&n[0]));err!=nil{v.Close(d);return nil,err};runtime.KeepAlive(n) }; return v,nil
}
func (v *verifyB16Ops) Close(d nvfp4Driver) { if v!=nil&&v.mod!=0 {_=d.unload(v.mod);v.mod=0} }

var _ = fmt.Sprintf

