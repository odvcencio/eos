package metal

import (
 "strings"
 "testing"
)

func TestMuseGlimmerDFlashMetalSource(t *testing.T) {
 s:=MuseGlimmerDFlashMetalSource(); if strings.TrimSpace(s)=="" { t.Fatal("empty DFlash Metal source") }
 for _,k:=range MuseGlimmerDFlashMetalKernels(){ if !strings.Contains(s,"kernel void "+k.Entry+"(") { t.Errorf("missing kernel %s",k.Entry) } }
 braces,parens:=0,0; for _,r:=range s { switch r {case '{':braces++;case '}':braces--;case '(':parens++;case ')':parens--};if braces<0||parens<0 {t.Fatal("unbalanced delimiters")} };if braces!=0||parens!=0 {t.Fatalf("unbalanced delimiters: braces=%d parens=%d",braces,parens)}
 if !strings.Contains(s,"exp2(-9.0f)"){t.Fatal("UE4M3 subnormal decode must use exp2(-9.0f)")}
}
