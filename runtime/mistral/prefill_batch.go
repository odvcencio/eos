package mistral

import "fmt"

// BatchExpertUnion builds a deterministic union and translates each route to union indexes.
func BatchExpertUnion(routes [][]int)([]int,[][]int){ set:=map[int]struct{}{};for _,r:=range routes {for _,id:=range r {set[id]=struct{}{}}}; ids:=make([]int,0,len(set));for id:=range set {ids=append(ids,id)};sortInts(ids); indexes:=make(map[int]int,len(ids));for i,id:=range ids {indexes[id]=i}; out:=make([][]int,len(routes));for i,r:=range routes {out[i]=make([]int,len(r));for j,id:=range r {out[i][j]=indexes[id]}};return ids,out }
func sortInts(a []int){for i:=1;i<len(a);i++ {v:=a[i];j:=i;for j>0&&a[j-1]>v {a[j]=a[j-1];j--};a[j]=v}}

// ApplyBatchedLinear uses a device batched kernel when available; false signals scalar fallback.
func ApplyBatchedLinear(dev Device,w *gpuWeight,rows,cols,batch int,x []float32)([]float32,bool,error){return applyMatMul(dev,w,rows,cols,batch,x)}

// PrefillPromptTokens evaluates prompt tokens in bounded tiles and returns final logits.
func PrefillPromptTokens(stepFn func(int)([]float32,error),tokens []int,tileSize int)([]float32,error){if stepFn==nil||len(tokens)==0||tileSize<=0{return nil,fmt.Errorf("mistral: invalid prefill arguments")};var logits []float32;for start:=0;start<len(tokens);start+=tileSize {end:=min(len(tokens),start+tileSize);for _,tok:=range tokens[start:end] {v,e:=stepFn(tok);if e!=nil{return nil,e};logits=v}};return logits,nil}

// MistralPromptLookupDraft finds a repeated recent 2/3-token n-gram and drafts its continuation.
func MistralPromptLookupDraft(history []int,maxDraft int)[]int {if maxDraft<=0||len(history)<4{return nil}; n:=len(history); for width:=3;width>=2;width-- {if n<width+1{continue}; suffix:=history[n-width-1:n-1]; for start:=0;start+width<n-width;start++ {match:=true;for j:=0;j<width;j++ {if history[start+j]!=suffix[j]{match=false;break}};if match {end:=min(maxDraft,n-(start+width));if end<=0{return nil};return append([]int(nil),history[start+width:start+width+end]...)}}};return nil}
