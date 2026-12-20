package mistral

import (
	"fmt"
	"math"
)

// Q4VectorCache stores each vector as signed 4-bit values and one scale per group of 32.
type Q4VectorCache struct {
	dim, capacity, length, stride int
	values []byte
	scales []float32
}

func newQ4VectorCache(dim, capacity int) (*Q4VectorCache, error) {
	if dim <= 0 || capacity <= 0 || dim > math.MaxInt/ capacity { return nil, fmt.Errorf("mistral: invalid Q4 cache shape") }
	groups := (dim+31)/32
	return &Q4VectorCache{dim:dim, capacity:capacity, stride:(dim+1)/2, values:make([]byte, capacity*((dim+1)/2)), scales:make([]float32,capacity*groups)}, nil
}
func (c *Q4VectorCache) Append(v []float32) error {
	if c == nil || c.length >= c.capacity || len(v)!=c.dim { return fmt.Errorf("mistral: invalid Q4 vector append") }
	groups := (c.dim+31)/32
	base:=c.length*c.stride
	for g:=0;g<groups;g++ { lo,hi:=g*32,min(c.dim,(g+1)*32); maxv:=float32(0); for _,x:=range v[lo:hi] { if !finite(x) { return fmt.Errorf("mistral: non-finite Q4 input") }; maxv=max(maxv,float32(math.Abs(float64(x)))) }; scale:=maxv/7; c.scales[c.length*groups+g]=scale
		for i:=lo;i<hi;i++ { q:=0; if scale!=0 { q=int(math.Round(float64(v[i]/scale))); q=max(-8,min(7,q)) }; idx:=base+i/2; if i%2==0 { c.values[idx]=byte(q)&15 } else { c.values[idx]|=(byte(q)&15)<<4 } }
	}
	c.length++; return nil
}
func (c *Q4VectorCache) get(pos,i int) float32 { q:=int(c.values[pos*c.stride+i/2]>>uint((i%2)*4))&15; if q>=8 { q-=16 }; return float32(q)*c.scales[pos*((c.dim+31)/32)+i/32] }
func (c *Q4VectorCache) DecodeInto(pos int,dst []float32) error { if c==nil || pos<0 || pos>=c.length || len(dst)!=c.dim { return fmt.Errorf("mistral: invalid Q4 decode") }; for i:=range dst { dst[i]=c.get(pos,i) }; return nil }
func (c *Q4VectorCache) Dot(pos int,q []float32)(float32,error) { if c==nil || pos<0 || pos>=c.length || len(q)!=c.dim { return 0,fmt.Errorf("mistral: invalid Q4 dot") }; var s float64; for i,x:=range q { s+=float64(c.get(pos,i))*float64(x) }; return float32(s),nil }
func(c *Q4VectorCache) Len()int { if c==nil{return 0};return c.length }
func(c *Q4VectorCache) BytesUsed()int {if c==nil{return 0};return len(c.values)+4*len(c.scales)}
func(c *Q4VectorCache) FP32Bytes()int {if c==nil{return 0};return c.capacity*c.dim*4}

// MLAQ4 provides a compact latent cache and keeps rotary keys in FP32.
type MLAQ4 struct { base *MLA; latent *Q4VectorCache }
func NewMLAQ4(c Config,capacity int)(*MLAQ4,error){ m,e:=NewMLA(c,capacity);if e!=nil{return nil,e};q,e:=newQ4VectorCache(int(c.KVRank),capacity);if e!=nil{return nil,e};return &MLAQ4{base:m,latent:q},nil }
func(m *MLAQ4) Step(q,kv,kRope,kvB []float32,theta,scale float64)([]float32,error){ if m==nil{return nil,fmt.Errorf("mistral: nil MLAQ4")}; out,e:=m.base.Step(q,kv,kRope,kvB,theta,scale);if e!=nil{return nil,e};if e=m.latent.Append(kv);e!=nil{return nil,e};return out,nil }
func(m *MLAQ4) Len()int {if m==nil{return 0};return m.base.Len()}
func(m *MLAQ4) Reset(){if m==nil{return};m.base.Reset();m.latent.length=0}
func(m *MLAQ4) BytesUsed()int {if m==nil{return 0};return m.latent.BytesUsed()+len(m.base.rotary)*4}
