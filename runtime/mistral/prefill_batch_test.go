package mistral

import (
 "reflect"
 "testing"
)
func TestBatchExpertUnion(t *testing.T){ids,m:=BatchExpertUnion([][]int{{4,1,4},{2,1}});if !reflect.DeepEqual(ids,[]int{1,2,4})||!reflect.DeepEqual(m,[][]int{{2,0,2},{1,0}}){t.Fatalf("%v %v",ids,m)}}
func TestPrefillBatchTiles(t *testing.T){calls:=0;out,e:=PrefillPromptTokens(func(tok int)([]float32,error){calls++;return []float32{float32(tok)},nil},[]int{1,2,3,4,5},2);if e!=nil||calls!=5||out[0]!=5{t.Fatalf("%v %v %d",out,e,calls)};if _,e=PrefillPromptTokens(nil,[]int{1},1);e==nil{t.Fatal("expected invalid arguments")}}
func TestMistralPromptLookup(t *testing.T){got:=MistralPromptLookupDraft([]int{1,2,3,8,1,2,3,9},2);if !reflect.DeepEqual(got,[]int{8,1}){t.Fatalf("draft %v",got)};if MistralPromptLookupDraft([]int{1,2},3)!=nil{t.Fatal("unexpected draft")}}
