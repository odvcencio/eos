package mistral

import (
 "math"
 "testing"
)
func cosine(a,b []float32)float64{var d,x,y float64;for i:=range a {d+=float64(a[i])*float64(b[i]);x+=float64(a[i])*float64(a[i]);y+=float64(b[i])*float64(b[i])};return d/math.Sqrt(x*y)}
func TestQ4RoundTripAndDot(t *testing.T){c,e:=newQ4VectorCache(128,4);if e!=nil{t.Fatal(e)};v:=make([]float32,128);q:=make([]float32,128);for i:=range v{v[i]=float32(math.Sin(float64(i)*.2));q[i]=float32(math.Cos(float64(i)*.13))};if e=c.Append(v);e!=nil{t.Fatal(e)};got:=make([]float32,len(v));if e=c.DecodeInto(0,got);e!=nil{t.Fatal(e)};if cosine(v,got)<.995{t.Fatal("round-trip cosine too low")};dot,e:=c.Dot(0,q);if e!=nil{t.Fatal(e)};var want float64;for i:=range v{want+=float64(v[i])*float64(q[i])};if math.Abs(float64(dot)-want)>0.25{t.Fatalf("dot error %g",float64(dot)-want)};if c.FP32Bytes()<4*c.BytesUsed(){t.Fatalf("poor compression %d/%d",c.BytesUsed(),c.FP32Bytes())}}
