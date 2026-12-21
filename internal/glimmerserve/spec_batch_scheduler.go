package glimmerserve

type specSlotDraft struct {
	Slot int
	AnchorTok int
	Draft []int
	BasePos int
}

type specBatchPlan struct {
	Tokens []int
	SlotIDs []int
	Positions []int
	Offsets []int
	Counts []int
	TotalTokens int
}

type specSlotOutcome struct {
	Slot int
	Accepted int
	Emitted []int
	NextAnchor int
	NewSeqLen int
}

// buildSpecBatchPlan admits slots in input order and distributes remaining draft
// capacity round-robin, so no early slot consumes another slot's draft budget.
func buildSpecBatchPlan(drafts []specSlotDraft, maxBatchTokens int) (specBatchPlan, []specSlotDraft) {
	var plan specBatchPlan
	admitted := make([]specSlotDraft, 0, len(drafts))
	if maxBatchTokens <= 0 { return plan, admitted }
	for _, d := range drafts {
		if len(admitted) == maxBatchTokens { break }
		admitted = append(admitted, d)
	}
	remaining := maxBatchTokens-len(admitted)
	lengths := make([]int, len(admitted))
	for remaining > 0 {
		progress := false
		for i := range admitted {
			if lengths[i] < len(admitted[i].Draft) && remaining > 0 {
				lengths[i]++; remaining--; progress = true
			}
		}
		if !progress { break }
	}
	for i, d := range admitted {
		plan.Offsets = append(plan.Offsets, len(plan.Tokens))
		count := lengths[i]+1
		plan.Counts = append(plan.Counts, count)
		plan.Tokens = append(plan.Tokens, d.AnchorTok)
		plan.SlotIDs = append(plan.SlotIDs, d.Slot)
		plan.Positions = append(plan.Positions, d.BasePos)
		for j := 0; j < lengths[i]; j++ {
			plan.Tokens = append(plan.Tokens, d.Draft[j])
			plan.SlotIDs = append(plan.SlotIDs, d.Slot)
			plan.Positions = append(plan.Positions, d.BasePos+j+1)
		}
	}
	plan.TotalTokens = len(plan.Tokens)
	return plan, admitted
}

// Predictions correspond positionally to each slot's anchor followed by its draft.
func acceptSpecBatchPredictions(plan specBatchPlan, drafts []specSlotDraft, preds []int) []specSlotOutcome {
	out := make([]specSlotOutcome, 0, len(drafts))
	for i, d := range drafts {
		if i >= len(plan.Offsets) { break }
		off, count := plan.Offsets[i], plan.Counts[i]
		o := specSlotOutcome{Slot:d.Slot, NextAnchor:d.AnchorTok, NewSeqLen:d.BasePos}
		for j := 0; j < count && off+j < len(preds); j++ {
			tok := preds[off+j]
			o.Emitted = append(o.Emitted, tok)
			o.NewSeqLen++
			if j < count-1 {
				if tok != d.Draft[j] { o.NextAnchor = tok; break }
				o.Accepted++
			} else { o.NextAnchor = tok }
		}
		out = append(out, o)
	}
	return out
}

type treeVerifyPlan struct {
	Tokens []int
	Positions []int
	ParentIndices []int
	CausalMask [][]bool
	TrunkLen int
	ForkParent int
}
type treeVerifyOutcome struct { Accepted int; Emitted []int; NextAnchor int; NewSeqLen int; Fork bool }

// treeVerifySpec lays out anchor+trunk first, then a fork whose parent is a
// trunk node. Parent indices are absolute indices into Tokens (-1 for root).
func treeVerifySpec(anchor int, trunk, fork []int, basePos, forkParent int) treeVerifyPlan {
	p := treeVerifyPlan{TrunkLen:len(trunk), ForkParent:forkParent}
	p.Tokens = append(p.Tokens, anchor)
	p.Positions = append(p.Positions, basePos)
	p.ParentIndices = append(p.ParentIndices, -1)
	parent := 0
	for i, tok := range trunk {
		p.Tokens = append(p.Tokens, tok); p.Positions = append(p.Positions, basePos+i+1)
		p.ParentIndices = append(p.ParentIndices, parent); parent = len(p.Tokens)-1
	}
	fp := forkParent
	if fp < 0 || fp > len(trunk) { fp = len(trunk) }
	parent = fp
	for i, tok := range fork {
		p.Tokens = append(p.Tokens, tok); p.Positions = append(p.Positions, basePos+fp+i+1)
		p.ParentIndices = append(p.ParentIndices, parent); parent = len(p.Tokens)-1
	}
	p.CausalMask = make([][]bool, len(p.Tokens))
	for i := range p.Tokens { p.CausalMask[i] = make([]bool, len(p.Tokens)); for n:=i; n>=0; n=p.ParentIndices[n] { p.CausalMask[i][n]=true; if n==0 { break } } }
	return p
}

// acceptTreeVerify selects whichever path matches the longest exact prefix.
func acceptTreeVerify(plan treeVerifyPlan, preds []int, anchor int, basePos int) treeVerifyOutcome {
	check := func(indices []int) treeVerifyOutcome {
		o := treeVerifyOutcome{NextAnchor:anchor, NewSeqLen:basePos}
		for _, idx := range indices {
			if idx >= len(preds) { break }
			tok := preds[idx]; o.Emitted=append(o.Emitted,tok); o.NewSeqLen++
			if tok != plan.Tokens[idx] { o.NextAnchor=tok; break }
			o.Accepted++
			o.NextAnchor=tok
		}
		return o
	}
	trunk := make([]int, plan.TrunkLen+1); for i:=range trunk { trunk[i]=i }
	best := check(trunk)
	for i := plan.TrunkLen + 1; i < len(plan.Tokens); i++ {
		branch := make([]int, 0)
		for n := i; n >= 0; n = plan.ParentIndices[n] {
			branch = append(branch, n)
			if n == 0 {
				break
			}
		}
		for a, b := 0, len(branch)-1; a < b; a, b = a+1, b-1 {
			branch[a], branch[b] = branch[b], branch[a]
		}
		candidate := check(branch)
		if candidate.Accepted > best.Accepted {
			candidate.Fork = true
			best = candidate
		}
	}
	return best
}
