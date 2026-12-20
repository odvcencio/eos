package main

import "testing"

func TestSpecBatchFairBudget(t *testing.T) {
	for slots := 4; slots <= 8; slots++ {
		ds:=make([]specSlotDraft,slots)
		for i:=range ds { ds[i]=specSlotDraft{Slot:i,AnchorTok:100+i,Draft:[]int{1,2,3,4,5,6},BasePos:10} }
		p, admitted:=buildSpecBatchPlan(ds,slots+slots*2)
		if len(admitted)!=slots || p.TotalTokens!=slots*3 { t.Fatalf("slots %d plan %+v admitted %d",slots,p,len(admitted)) }
		for i,c:=range p.Counts { if c!=3 { t.Fatalf("slot %d received %d tokens; counts %v",i,c,p.Counts) } }
	}
}

func TestSpecBatchIndependentAcceptance(t *testing.T) {
	ds:=[]specSlotDraft{{Slot:1,AnchorTok:9,Draft:[]int{10,11},BasePos:4},{Slot:2,AnchorTok:8,Draft:[]int{20,21},BasePos:7}}
	p,_:=buildSpecBatchPlan(ds,8)
	got:=acceptSpecBatchPredictions(p,ds,[]int{10,11,12,99,20,55,56,77})
	if len(got)!=2 || got[0].Accepted!=2 || got[0].NextAnchor!=12 || got[1].Accepted!=0 || got[1].NextAnchor!=99 { t.Fatalf("independent outcomes: %+v",got) }
}

func TestSpecBatchSerialParity(t *testing.T) {
	ds:=[]specSlotDraft{{Slot:0,AnchorTok:1,Draft:[]int{2,3,4},BasePos:0},{Slot:1,AnchorTok:5,Draft:[]int{6,7},BasePos:0}}
	p,_:=buildSpecBatchPlan(ds,20)
	preds:=[]int{2,3,4,8,6,9,10}
	got:=acceptSpecBatchPredictions(p,ds,preds)
	for i,d:=range ds {
		o:=got[i]; serialAccepted:=0
		for j:=range d.Draft { if preds[p.Offsets[i]+j]==d.Draft[j] { serialAccepted++ } else { break } }
		if o.Accepted!=serialAccepted { t.Fatalf("slot %d: accepted %d serial %d",d.Slot,o.Accepted,serialAccepted) }
	}
}

func TestTreeVerifyTrunkAndFork(t *testing.T) {
	p:=treeVerifySpec(1,[]int{2,3},[]int{7,8},0,1)
	if len(p.Tokens)!=5 || p.ParentIndices[3]!=1 || !p.CausalMask[4][1] || p.CausalMask[4][2] { t.Fatalf("tree layout: %+v",p) }
	// Predictions indexed at tree nodes; trunk path matches two tokens, fork matches three.
	preds:=[]int{1,2,9,2,7}
	o:=acceptTreeVerify(p,preds,1,0)
	if !o.Fork || o.Accepted!=2 || len(o.Emitted)!=2 || o.NextAnchor!=7 { t.Fatalf("fork outcome: %+v",o) }
	preds=[]int{1,2,3,0,0}
	o=acceptTreeVerify(p,preds,1,0)
	if o.Fork || o.Accepted!=3 || o.NextAnchor!=3 { t.Fatalf("trunk outcome: %+v",o) }
}
