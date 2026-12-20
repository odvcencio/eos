package eosruntime

import (
 "reflect"
 "testing"
)

func TestRecurrentMoEBatchSpec(t *testing.T) {
 reqs:=[]recurrentMoEBatchSpecReq{
  {ID:1,Anchor:10,Draft:[]int{11,12},MaxRemaining:5,StopToken:99},
  {ID:2,Anchor:20,Draft:[]int{21,22,23},MaxRemaining:5,StopToken:99},
  {ID:3,Anchor:30,Draft:[]int{31,99},MaxRemaining:3,StopToken:99},
  {ID:4,Anchor:40,Draft:[]int{41,42},MaxRemaining:5,StopToken:99},
 }
 c:=newRecurrentMoEBatchSpecCoordinator(4)
 plan:=c.BuildPlan(reqs)
 if plan.TotalTokens!=4 {t.Fatalf("cap not honored: %+v",plan)}
 if !reflect.DeepEqual(plan.SeqIDs,[]uint64{1,2,3,4}) {t.Fatalf("allocation starved/unstable: %+v",plan.SeqIDs)}
 // Generate the solo greedy prediction for every anchor/draft input. Sequence 1
 // fully accepts; 2 rejects immediately; 3 partially accepts and reaches stop;
 // 4 is scheduled in the next capped round.
 predictions:=map[int]int{10:11,11:12,12:13,20:99,30:31,31:99,40:41,41:42,42:43}
 got,err:=c.VerifyStep(plan,reqs,func(tokens []int, ids []uint64)([]int,error){
  if len(tokens)!=4 || len(ids)!=4 {t.Fatal("verifyFn was not called on one combined capped batch")}
  out:=make([]int,len(tokens));for i,v:=range tokens{out[i]=predictions[v]};return out,nil
 })
 if err!=nil {t.Fatal(err)}
 if got[0].Accepted!=1 || !reflect.DeepEqual(got[0].Committed,[]int{11}) {t.Fatalf("full acceptance mismatch: %+v",got[0])}
 if got[1].Accepted!=0 || !reflect.DeepEqual(got[1].Committed,[]int{99}) {t.Fatalf("immediate rejection mismatch: %+v",got[1])}
 // Continue remaining two sequences with a fresh plan and matching predictions.
 second:=c.BuildPlan(reqs[2:]); got2,err:=c.VerifyStep(second,reqs[2:],func(tokens []int,ids []uint64)([]int,error){out:=make([]int,len(tokens));for i,v:=range tokens{out[i]=predictions[v]};return out,nil})
 if err!=nil {t.Fatal(err)}
 if got2[0].Accepted!=2 || !got2[0].Stopped {t.Fatalf("stop/partial acceptance mismatch: %+v",got2[0])}
 if got2[1].Accepted!=2 {t.Fatalf("full acceptance mismatch: %+v",got2[1])}
 rounds,proposed,accepted,mean:=c.Stats();if rounds!=2 || proposed!=13 || accepted!=7 || mean!=4 {t.Fatalf("unexpected stats: %d %d %d %g",rounds,proposed,accepted,mean)}
}

