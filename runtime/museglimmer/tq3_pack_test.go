package museglimmer

import (
 "math"
 "math/rand"
 "testing"
)
func TestTQ3Pack(t *testing.T){w:=[]float32{1,-1,.5,0,2,-2,3,-3,1,2,3,4,5};m,e:=PackTQ3(w,1,len(w));if e!=nil{t.Fatal(e)};out:=make([]float32,len(w));if e=UnpackTQ3Row(m,0,out);e!=nil{t.Fatal(e)};if m.Rows!=1||m.Cols!=len(w)||len(m.Codes)!=(len(w)*3+7)/8{t.Fatal(m)};for _,x:=range out{if math.IsNaN(float64(x)){t.Fatal(x)}}
 r:=rand.New(rand.NewSource(8));w=make([]float32,4096);for i:=range w{w[i]=float32(r.NormFloat64())};m,_=PackTQ3(w,1,len(w));out=make([]float32,len(w));UnpackTQ3Row(m,0,out);if TQ3CosineSimilarity(w,out)<.97{t.Fatal(TQ3CosineSimilarity(w,out))};if float64(len(m.Codes)+2*len(m.Scales))/float64(len(w)*9/16)>=.8{t.Fatal("compression")}
}
func TestTQ3PackPlan(t *testing.T){p:=PlanSelectiveTQ3Layers(DefaultGlimmer15Config(),24,1<<30);if len(p.LayerIndices)!=44||p.SavedBytes<=0||p.NVFP4Bytes-p.TQ3Bytes!=p.SavedBytes{t.Fatal(p)} }
