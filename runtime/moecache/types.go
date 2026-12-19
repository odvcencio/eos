// Package moecache plans bounded expert residency and replays routes on the
// host. Slots refer to a caller-owned arena. No GPU memory is allocated here.
package moecache

import "m31labs.dev/eos/runtime/backend"

type Key struct{ Layer, Expert int }
type SlotID int
type SlotState uint8

const (
	Free SlotState = iota
	Loading
	Ready
	InUse
)

type Slot struct {
	Key        Key
	Generation uint64
	State      SlotState
}

type Config struct {
	Layers, Experts, TopK                            int
	ExpertBytes, GateUpBytes, DownBytes, BudgetBytes uint64
	TransientSlots, SharedExperts, DecayEvery        int
	AdmitMargin                                      float64
	RebalanceEvery                                   int
	MaxMovePerEpoch                                  float64
	LayerQuota                                       []int
	Hook, Unified                                    bool
}

type Prediction struct {
	Key        Key
	Confidence uint16
}

// Rows indexes Routes in original reduction order. Slot -1 means tiled
// scratch. Pending means wait for an existing reservation without refilling.
type Assignment struct {
	Key            Key
	Slot           SlotID
	Generation     uint64
	Rows           []int
	Admit, Pending bool
}

type Plan struct {
	Routes        []backend.ExpertRoute
	lease         *lease
	Hits, Misses  []Assignment
	Evict         []SlotID
	Ops           []Op
	TransferBytes uint64
}

type Stats struct {
	Routes, HitRoutes, Unique, Hits, Evictions, Admissions uint64
	DemandBytes, PrefetchBytes, Prefetched, Useful, Wasted uint64
}

type OpKind uint8

const (
	HitGateUp OpKind = iota
	HitDown
	Hook
	CopyGateUp
	CopyDown
	MissGateUp
	MissDown
	Reduce
)

type Lane uint8

const (
	Compute Lane = iota
	Copy
	Auxiliary
)

type Bank uint8

const (
	GateUp Bank = iota
	Down
)

type Op struct {
	Kind         OpKind
	Lane         Lane
	Group        int
	Bank         Bank
	Wait         []int
	Bytes        uint64
	Start, Count int
}
