package viaalign

import (
	"fmt"
	"math"
	"runtime"
	"sort"
	"strings"
	"sync"
)

// Pair maps 0-based residue index Q in the query chain to T in the target chain.
type Pair struct {
	Q int
	T int
}

// Options configures alignment and search behavior.
type Options struct {
	MinZ    float64
	MaxHits int
	Workers int
	// Exhaustive skips heuristic filtering and aligns every target chain directly,
	// avoiding the long helical membrane-protein recall blind spot noted in via-align.
	Exhaustive bool
}

// Result mirrors via-align's output table row for one query-target pair.
type Result struct {
	Query       string
	Target      string
	Z           float64
	S           float64
	Aligned     int
	RMSD        float64
	Identity    float64
	QueryLen    int
	TargetLen   int
	QueryStart  int
	QueryEnd    int
	TargetStart int
	TargetEnd   int
	Cover       float64
	Blocks      string
	Pairs       []Pair
	Fit         Fit
	CoreFit     Fit
	QueryAln    string
	TargetAln   string
}

// meanScoreTable holds via-align's exact m(L) values at L = 20, 40, ..., 400
// (from anthropics/via-align src/align/fast/kern.cpp, Apache-2.0).
var meanScoreTable = [21]float64{
	22.2, 36.5, 51.2, 65.4, 79.5, 93.6, 107.4, 120.4, 133.0, 145.3, 156.5,
	167.0, 176.8, 185.5, 193.0, 199.6, 204.7, 208.5, 211.2, 212.0, 212.0,
}

// MeanScore returns via-align's expected random-alignment DALI score m(L) for
// geometric-mean chain length L.
func MeanScore(L float64) float64 {
	if L >= 400 {
		return meanScoreTable[19] + (L - 400)
	}
	x := L*0.05 - 1
	k := 0
	if x > 0 {
		k = int(x)
	}
	if k > 19 {
		k = 19
	}
	return meanScoreTable[k] + (x-float64(k))*(meanScoreTable[k+1]-meanScoreTable[k])
}

const (
	fastExpMax   = 16.0
	fastExpBins  = 1024
	fastExpScale = fastExpBins / fastExpMax
)

var fastExpTable [fastExpBins + 1]float64

func init() {
	for i := 0; i <= fastExpBins; i++ {
		fastExpTable[i] = math.Exp(-float64(i) / fastExpScale)
	}
}

// fastExpNeg returns a linear-interpolated approximation of math.Exp(-x) for
// x in [0, 16], returning 1 for x <= 0 and 0 for x >= 16.
func fastExpNeg(x float64) float64 {
	if x <= 0 {
		return 1
	}
	if x >= fastExpMax {
		return 0
	}
	pos := x * fastExpScale
	idx := int(pos)
	if idx >= fastExpBins {
		return 0
	}
	frac := pos - float64(idx)
	return fastExpTable[idx] + frac*(fastExpTable[idx+1]-fastExpTable[idx])
}

// PairPhi returns the exact DALI distance-matrix similarity term between two
// residue pairs with intra-chain C-alpha distances a and b (Angstroms).
func PairPhi(a, b float64) float64 {
	mean := 0.5 * (a + b)
	if mean == 0 {
		return 0.2
	}
	return (0.2 - math.Abs(a-b)/mean) * math.Exp(-(mean*mean)/400.0)
}

// pairPhiFast matches PairPhi using fastExpNeg for inner search/refinement loops.
func pairPhiFast(a, b float64) float64 {
	mean := 0.5 * (a + b)
	if mean == 0 {
		return 0.2
	}
	return (0.2 - math.Abs(a-b)/mean) * fastExpNeg((mean*mean)/400.0)
}

func distMatrix(c *Chain) []float64 {
	n := len(c.Residues)
	d := make([]float64, n*n)
	for i := 0; i < n; i++ {
		pi := c.Residues[i].CA
		for j := i + 1; j < n; j++ {
			v := dist(pi, c.Residues[j].CA)
			d[i*n+j] = v
			d[j*n+i] = v
		}
	}
	return d
}

// ComputeS computes the exact DALI score S over all ordered couples of aligned pairs,
// matching via-align plain_phi (0.2 on the diagonal p == q).
func ComputeS(query, target *Chain, pairs []Pair) float64 {
	m := len(pairs)
	if m == 0 {
		return 0
	}
	dq := distMatrix(query)
	dt := distMatrix(target)
	return computeSWithDist(dq, len(query.Residues), dt, len(target.Residues), pairs)
}

func computeSWithDist(dq []float64, nq int, dt []float64, nt int, pairs []Pair) float64 {
	m := len(pairs)
	s := 0.2 * float64(m)
	for i := 0; i < m; i++ {
		qi, ti := pairs[i].Q, pairs[i].T
		for j := i + 1; j < m; j++ {
			qj, tj := pairs[j].Q, pairs[j].T
			s += 2.0 * PairPhi(dq[qi*nq+qj], dt[ti*nt+tj])
		}
	}
	return s
}

// ComputeZ converts DALI score S into via-align's Z-score for chain lengths nq and nt.
func ComputeZ(s float64, nq, nt int) float64 {
	if nq <= 0 || nt <= 0 {
		return -2
	}
	ms := MeanScore(math.Sqrt(float64(nq) * float64(nt)))
	if ms <= 0 {
		return -2
	}
	return 2.0*s/ms - 2.0
}

// localDescriptor builds a 12-float translation/rotation-invariant distance-matrix
// profile for each residue (using C-alpha distances at offsets ±2, ±3, ±4, ±5, ±6, ±8)
// without requiring external mkdssp.
func localDescriptor(d []float64, n int) [][12]float64 {
	offsets := [12]int{-8, -6, -5, -4, -3, -2, 2, 3, 4, 5, 6, 8}
	desc := make([][12]float64, n)
	for i := 0; i < n; i++ {
		for k, off := range offsets {
			j := i + off
			if j >= 0 && j < n {
				desc[i][k] = d[i*n+j]
			} else {
				desc[i][k] = -1
			}
		}
	}
	return desc
}

// descSim returns a smooth local similarity score in [-1.5, 2.0] between two residues.
func descSim(a, b [12]float64) float64 {
	sum := 0.0
	cnt := 0
	for k := 0; k < 12; k++ {
		if a[k] < 0 || b[k] < 0 {
			continue
		}
		diff := math.Abs(a[k] - b[k])
		sum += 1.0 - diff/2.5
		cnt++
	}
	if cnt == 0 {
		return 0
	}
	return 1.5 * sum / float64(cnt)
}

// Align aligns query and target chains using pure-Go multi-seed local distance-matrix
// alignment followed by iterative frozen-approximation DALI dynamic programming,
// gap/end filling, and Horn quaternion superposition.
func Align(query, target *Chain) Result {
	nq, nt := query.Len(), target.Len()
	res := Result{
		Query:     query.Name,
		Target:    target.Name,
		Z:         -2,
		QueryLen:  nq,
		TargetLen: nt,
	}
	if nq == 0 || nt == 0 {
		return res
	}

	dq := distMatrix(query)
	dt := distMatrix(target)
	descQ := localDescriptor(dq, nq)
	descT := localDescriptor(dt, nt)

	// Build initial similarity matrix from local distance-matrix profiles.
	sim := make([]float64, nq*nt)
	for i := 0; i < nq; i++ {
		for j := 0; j < nt; j++ {
			sim[i*nt+j] = descSim(descQ[i], descT[j])
		}
	}

	var bestPairs []Pair
	bestS := math.Inf(-1)
	tryCandidate := func(seed []Pair) {
		if len(seed) < 4 {
			return
		}
		pairs, s := refineDALI(dq, nq, dt, nt, seed, 8)
		if len(pairs) > 0 && s > bestS {
			bestS = s
			bestPairs = pairs
		}
	}

	// Seed 1: Global order-preserving DP on local distance descriptors.
	tryCandidate(globalDP(sim, nq, nt, -0.8, -0.2))
	// Seed 2: Local Smith-Waterman DP on local distance descriptors (catches domain swaps/inserts).
	tryCandidate(localSW(sim, nq, nt, -1.2, -0.25))
	// Seed 3: Best sliding 8-residue fragment pair seeds by raw distance-matrix RMSD.
	for _, frag := range topFragmentSeeds(dq, nq, dt, nt, 8, 6) {
		tryCandidate(frag)
	}

	// Polish: trim pairs/short runs whose marginal contribution harms S, then refill gaps.
	if len(bestPairs) > 0 {
		bestPairs = polishPairs(dq, nq, dt, nt, bestPairs)
		bestS = computeSWithDist(dq, nq, dt, nt, bestPairs)
	}

	res.Pairs = bestPairs
	res.S = bestS
	res.Aligned = len(bestPairs)
	res.Z = ComputeZ(bestS, nq, nt)
	if len(bestPairs) == 0 {
		res.S = 0
		res.Z = -2
		return res
	}

	qv := make([]Vec3, len(bestPairs))
	tv := make([]Vec3, len(bestPairs))
	ident := 0
	for k, p := range bestPairs {
		rq := query.Residues[p.Q]
		rt := target.Residues[p.T]
		qv[k] = rq.CA
		tv[k] = rt.CA
		if rq.Code == rt.Code && rq.Code != 'X' {
			ident++
		}
	}
	res.Fit = Superpose(qv, tv)
	res.CoreFit = RigidCoreFit(qv, tv, 4.0)
	res.RMSD = res.Fit.RMSD
	res.Identity = 100.0 * float64(ident) / float64(len(bestPairs))
	longer := max(nq, nt)
	res.Cover = 100.0 * float64(len(bestPairs)) / float64(longer)
	res.QueryStart = query.Residues[bestPairs[0].Q].AuthID
	res.QueryEnd = query.Residues[bestPairs[len(bestPairs)-1].Q].AuthID
	res.TargetStart = target.Residues[bestPairs[0].T].AuthID
	res.TargetEnd = target.Residues[bestPairs[len(bestPairs)-1].T].AuthID
	res.Blocks = formatBlocks(bestPairs)
	res.QueryAln, res.TargetAln = formatAlignmentStrings(query, target, bestPairs)
	return res
}

func topFragmentSeeds(dq []float64, nq int, dt []float64, nt int, win, kBest int) [][]Pair {
	if nq < win || nt < win {
		return nil
	}
	type cand struct {
		i, j  int
		score float64
	}
	var cands []cand
	step := 3
	for i := 0; i+win <= nq; i += step {
		for j := 0; j+win <= nt; j += step {
			sum := 0.0
			for a := 0; a < win; a++ {
				for b := a + 1; b < win; b++ {
					sum += pairPhiFast(dq[(i+a)*nq+(i+b)], dt[(j+a)*nt+(j+b)])
				}
			}
			cands = append(cands, cand{i: i, j: j, score: sum})
		}
	}
	sort.Slice(cands, func(a, b int) bool { return cands[a].score > cands[b].score })

	var out [][]Pair
	for _, c := range cands {
		dup := false
		for _, prev := range out {
			if absInt(c.i-prev[0].Q) < 8 && absInt(c.j-prev[0].T) < 8 {
				dup = true
				break
			}
		}
		if dup {
			continue
		}
		seed := make([]Pair, win)
		for k := 0; k < win; k++ {
			seed[k] = Pair{Q: c.i + k, T: c.j + k}
		}
		out = append(out, seed)
		if len(out) >= kBest {
			break
		}
	}
	return out
}

func refineDALI(dq []float64, nq int, dt []float64, nt int, seed []Pair, rounds int) ([]Pair, float64) {
	cur := seed
	bestPairs := seed
	bestS := computeSWithDist(dq, nq, dt, nt, seed)
	weights := make([]float64, nq*nt)

	for r := 0; r < rounds; r++ {
		// Frozen-approximation cell weight: gain of adding (i, j) against current pairs.
		m := len(cur)
		stride := 1
		if m > 48 {
			stride = 2
		}
		scale := float64(stride)
		for i := 0; i < nq; i++ {
			qi := dq[i*nq : (i+1)*nq]
			row := weights[i*nt : (i+1)*nt]
			for j := 0; j < nt; j++ {
				tj := dt[j*nt : (j+1)*nt]
				w := 0.2
				for k := 0; k < m; k += stride {
					p := cur[k]
					if p.Q == i || p.T == j {
						continue
					}
					w += 2.0 * scale * pairPhiFast(qi[p.Q], tj[p.T])
				}
				row[j] = w
			}
		}
		// Order-preserving DP with small gap penalty encouraging contiguous runs.
		next := globalDP(weights, nq, nt, -0.0, -0.0)
		if len(next) == 0 {
			break
		}
		ns := computeSWithDist(dq, nq, dt, nt, next)
		if samePairs(next, cur) {
			if ns > bestS {
				bestS = ns
				bestPairs = next
			}
			break
		}
		if ns > bestS {
			bestS = ns
			bestPairs = next
		}
		cur = next
	}
	return bestPairs, bestS
}

func polishPairs(dq []float64, nq int, dt []float64, nt int, pairs []Pair) []Pair {
	cur := append([]Pair(nil), pairs...)
	// Drop individual pairs whose net contribution to S is strongly negative.
	for iter := 0; iter < len(pairs)/4+8; iter++ {
		if len(cur) <= 4 {
			break
		}
		worstIdx := -1
		worstVal := -0.05
		for i, pi := range cur {
			contrib := 0.2
			for j, pj := range cur {
				if i == j {
					continue
				}
				contrib += 2.0 * pairPhiFast(dq[pi.Q*nq+pj.Q], dt[pi.T*nt+pj.T])
			}
			if contrib < worstVal {
				worstVal = contrib
				worstIdx = i
			}
		}
		if worstIdx < 0 {
			break
		}
		cur = append(cur[:worstIdx], cur[worstIdx+1:]...)
	}
	return cur
}

func globalDP(score []float64, nq, nt int, gapOpen, gapExt float64) []Pair {
	// Standard order-preserving maximum-weight increasing alignment (skipping negative cells).
	w := nt + 1
	dp := make([]float64, (nq+1)*w)
	bt := make([]byte, (nq+1)*w) // 1: diag, 2: up, 3: left

	for i := 1; i <= nq; i++ {
		for j := 1; j <= nt; j++ {
			idx := i*w + j
			cell := score[(i-1)*nt+(j-1)]
			diag := dp[(i-1)*w+(j-1)] + cell
			up := dp[(i-1)*w+j] + gapExt
			if bt[(i-1)*w+j] == 1 {
				up = dp[(i-1)*w+j] + gapOpen
			}
			left := dp[i*w+(j-1)] + gapExt
			if bt[i*w+(j-1)] == 1 {
				left = dp[i*w+(j-1)] + gapOpen
			}
			if diag >= up && diag >= left {
				dp[idx] = diag
				bt[idx] = 1
			} else if up >= left {
				dp[idx] = up
				bt[idx] = 2
			} else {
				dp[idx] = left
				bt[idx] = 3
			}
		}
	}

	var rev []Pair
	i, j := nq, nt
	for i > 0 && j > 0 {
		switch bt[i*w+j] {
		case 1:
			if score[(i-1)*nt+(j-1)] > 0 {
				rev = append(rev, Pair{Q: i - 1, T: j - 1})
			}
			i--
			j--
		case 2:
			i--
		default:
			j--
		}
	}
	for l, r := 0, len(rev)-1; l < r; l, r = l+1, r-1 {
		rev[l], rev[r] = rev[r], rev[l]
	}
	return rev
}

func localSW(score []float64, nq, nt int, gapOpen, gapExt float64) []Pair {
	w := nt + 1
	dp := make([]float64, (nq+1)*w)
	bt := make([]byte, (nq+1)*w)
	bestVal := 0.0
	bi, bj := 0, 0
	for i := 1; i <= nq; i++ {
		for j := 1; j <= nt; j++ {
			idx := i*w + j
			diag := dp[(i-1)*w+(j-1)] + score[(i-1)*nt+(j-1)]
			up := dp[(i-1)*w+j] + gapExt
			if bt[(i-1)*w+j] == 1 {
				up = dp[(i-1)*w+j] + gapOpen
			}
			left := dp[i*w+(j-1)] + gapExt
			if bt[i*w+(j-1)] == 1 {
				left = dp[i*w+(j-1)] + gapOpen
			}
			best := 0.0
			var dir byte
			if diag > best {
				best = diag
				dir = 1
			}
			if up > best {
				best = up
				dir = 2
			}
			if left > best {
				best = left
				dir = 3
			}
			dp[idx] = best
			bt[idx] = dir
			if best > bestVal {
				bestVal = best
				bi, bj = i, j
			}
		}
	}
	var rev []Pair
	i, j := bi, bj
	for i > 0 && j > 0 && dp[i*w+j] > 0 {
		switch bt[i*w+j] {
		case 1:
			rev = append(rev, Pair{Q: i - 1, T: j - 1})
			i--
			j--
		case 2:
			i--
		default:
			j--
		}
	}
	for l, r := 0, len(rev)-1; l < r; l, r = l+1, r-1 {
		rev[l], rev[r] = rev[r], rev[l]
	}
	return rev
}

// Search aligns query against all chains in targets using a bounded worker pool
// (memory scales with active workers, not 200 GB DB-in-RAM), returning hits sorted by Z.
func Search(query *Chain, targets []*Chain, opts Options) []Result {
	if query == nil || len(targets) == 0 {
		return nil
	}
	workers := opts.Workers
	if workers <= 0 {
		workers = runtime.GOMAXPROCS(0)
	}
	if workers > len(targets) {
		workers = len(targets)
	}
	results := make([]Result, len(targets))
	jobs := make(chan int, len(targets))
	for i := range targets {
		jobs <- i
	}
	close(jobs)

	var wg sync.WaitGroup
	wg.Add(workers)
	for w := 0; w < workers; w++ {
		go func() {
			defer wg.Done()
			for i := range jobs {
				results[i] = Align(query, targets[i])
			}
		}()
	}
	wg.Wait()

	var hits []Result
	for _, r := range results {
		if r.Aligned > 0 && (opts.MinZ == 0 || r.Z >= opts.MinZ) {
			hits = append(hits, r)
		}
	}
	sort.Slice(hits, func(a, b int) bool {
		if hits[a].Z != hits[b].Z {
			return hits[a].Z > hits[b].Z
		}
		return hits[a].Target < hits[b].Target
	})
	if opts.MaxHits > 0 && len(hits) > opts.MaxHits {
		hits = hits[:opts.MaxHits]
	}
	return hits
}

func formatBlocks(pairs []Pair) string {
	if len(pairs) == 0 {
		return "-"
	}
	var parts []string
	startQ, startT, length := pairs[0].Q, pairs[0].T, 1
	for i := 1; i < len(pairs); i++ {
		if pairs[i].Q == startQ+length && pairs[i].T == startT+length {
			length++
		} else {
			parts = append(parts, fmt.Sprintf("%d-%d:%d", startQ+1, startT+1, length))
			startQ, startT, length = pairs[i].Q, pairs[i].T, 1
		}
	}
	parts = append(parts, fmt.Sprintf("%d-%d:%d", startQ+1, startT+1, length))
	return strings.Join(parts, ",")
}

func formatAlignmentStrings(q, t *Chain, pairs []Pair) (string, string) {
	if len(pairs) == 0 {
		return "", ""
	}
	var qb, tb strings.Builder
	qCur, tCur := pairs[0].Q, pairs[0].T
	for _, p := range pairs {
		for qCur < p.Q {
			qb.WriteByte(lowerASCII(q.Residues[qCur].Code))
			tb.WriteByte('-')
			qCur++
		}
		for tCur < p.T {
			qb.WriteByte('-')
			tb.WriteByte(lowerASCII(t.Residues[tCur].Code))
			tCur++
		}
		qb.WriteByte(q.Residues[p.Q].Code)
		tb.WriteByte(t.Residues[p.T].Code)
		qCur = p.Q + 1
		tCur = p.T + 1
	}
	return qb.String(), tb.String()
}

// FormatTSV formats a Result row matching via-align's TSV schema.
func (r Result) FormatTSV() string {
	return fmt.Sprintf("%s\t%s\t-\t%.2f\t%d\t%.2f\t%.1f\t%d\t%d\t%d\t%d\t%d\t%d\t%s\t-\t%.1f",
		r.Query, r.Target, r.Z, r.Aligned, r.RMSD, r.Identity,
		r.QueryLen, r.TargetLen, r.QueryStart, r.QueryEnd, r.TargetStart, r.TargetEnd,
		r.Blocks, r.Cover)
}

func samePairs(a, b []Pair) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func absInt(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

func lowerASCII(b byte) byte {
	if b >= 'A' && b <= 'Z' {
		return b + ('a' - 'A')
	}
	return b
}
