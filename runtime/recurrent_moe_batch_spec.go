package eosruntime

import "fmt"

type recurrentMoEBatchSpecReq struct {
	ID uint64
	Anchor int
	Draft []int
	MaxRemaining int
	StopToken int
}
type recurrentMoEBatchSpecPlan struct { Tokens []int; SeqIDs []uint64; Offsets []int; Lengths []int; TotalTokens int }
type recurrentMoEBatchSpecOutcome struct { ID uint64; Accepted int; Committed []int; NextAnchor int; Stopped bool; Rollback int }
type recurrentMoEBatchSpecCoordinator struct { maxVerifyTokens int; rounds, totalProposed, totalAccepted, totalBatchTokens int }
func newRecurrentMoEBatchSpecCoordinator(maxVerifyTokens int) *recurrentMoEBatchSpecCoordinator { return &recurrentMoEBatchSpecCoordinator{maxVerifyTokens:maxVerifyTokens} }

// BuildPlan allocates verification positions fairly, then stores each sequence contiguously.
func (c *recurrentMoEBatchSpecCoordinator) BuildPlan(reqs []recurrentMoEBatchSpecReq) recurrentMoEBatchSpecPlan {
 p:=recurrentMoEBatchSpecPlan{Offsets:make([]int,len(reqs)),Lengths:make([]int,len(reqs))}; capTokens:=c.maxVerifyTokens
 for i,r:=range reqs { n:=1+len(r.Draft); if r.MaxRemaining>0 && n>r.MaxRemaining { n=r.MaxRemaining }; p.Lengths[i]=n }
 counts:=make([]int,len(reqs))
 for { progress:=false; for i:=range reqs { if counts[i]>=p.Lengths[i] || (capTokens>0 && p.TotalTokens>=capTokens) {continue}; counts[i]++; p.TotalTokens++; progress=true }; if !progress || (capTokens>0 && p.TotalTokens>=capTokens) {break} }
 p.Lengths=counts
 for i,r:=range reqs { p.Offsets[i]=len(p.Tokens); for pos:=0;pos<counts[i];pos++ { v:=r.Anchor; if pos>0 {v=r.Draft[pos-1]}; p.Tokens=append(p.Tokens,v); p.SeqIDs=append(p.SeqIDs,r.ID) } }
 return p
}

func (c *recurrentMoEBatchSpecCoordinator) VerifyStep(plan recurrentMoEBatchSpecPlan, reqs []recurrentMoEBatchSpecReq, verifyFn func(tokens []int, seqIDs []uint64) ([]int,error)) ([]recurrentMoEBatchSpecOutcome,error) {
 pred,err:=verifyFn(plan.Tokens,plan.SeqIDs); if err!=nil{return nil,err}; if len(pred)!=len(plan.Tokens){return nil,fmt.Errorf("verification returned %d predictions for %d tokens",len(pred),len(plan.Tokens))}
 out:=make([]recurrentMoEBatchSpecOutcome,len(reqs))
 for i,r:=range reqs { o:=recurrentMoEBatchSpecOutcome{ID:r.ID,NextAnchor:r.Anchor}; acceptedDraft:=0
  for pos:=0;pos<plan.Lengths[i];pos++ { j:=plan.Offsets[i]+pos; next:=pred[j]
   if pos==0 { if len(r.Draft)>0 && next==r.Draft[0] {o.Accepted++;acceptedDraft++;o.Committed=append(o.Committed,next);o.NextAnchor=next} else {o.Committed=append(o.Committed,next);o.NextAnchor=next;if len(r.Draft)>0{o.Rollback=len(r.Draft)};break} } else if pos<len(r.Draft) { if next==r.Draft[pos] {o.Accepted++;acceptedDraft++;o.Committed=append(o.Committed,next);o.NextAnchor=next} else {o.Committed=append(o.Committed,next);o.NextAnchor=next;o.Rollback=len(r.Draft)-pos;break} } else {o.Committed=append(o.Committed,next);o.NextAnchor=next}
   if next==r.StopToken || (pos<len(r.Draft) && r.Draft[pos]==r.StopToken) {o.Stopped=true;break}; if r.MaxRemaining>0 && len(o.Committed)>=r.MaxRemaining {break}
  }
  out[i]=o;c.totalProposed+=len(r.Draft);c.totalAccepted+=acceptedDraft
 }
 c.rounds++;c.totalBatchTokens+=plan.TotalTokens;return out,nil
}
func (c *recurrentMoEBatchSpecCoordinator) Stats()(rounds,totalProposed,totalAccepted int,meanBatchTokens float64){if c==nil{return};return c.rounds,c.totalProposed,c.totalAccepted,float64(c.totalBatchTokens)/float64(max(c.rounds,1))}

