//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"errors"
	"fmt"
	"os"
	"runtime"
)

type routedDecodeGraphs struct {
	stream          uintptr
	auxStream       uintptr
	pagedAux        bool
	forkEvent       uintptr
	joinEvent       uintptr
	commitStream    uintptr
	commitForkEvent uintptr
	commitJoinEvent uintptr
	executables     map[uintptr]struct{}
	createStream    func(*uintptr, uint32) int32
	destroyStream   func(uintptr) int32
	createEvent     func(*uintptr, uint32) int32
	destroyEvent    func(uintptr) int32
	recordEvent     func(uintptr, uintptr) int32
	waitEvent       func(uintptr, uintptr, uint32) int32
	beginCapture    func(uintptr, int32) int32
	endCapture      func(uintptr, *uintptr) int32
	instantiate     func(*uintptr, uintptr, uint64) int32
	destroyGraph    func(uintptr) int32
	launch          func(uintptr, uintptr) int32
	destroyExec     func(uintptr) int32
}

func (r *RoutedQ4) graphDriver() (*routedDecodeGraphs, error) {
	g := &routedDecodeGraphs{executables: make(map[uintptr]struct{})}
	for _, symbol := range []struct {
		name string
		fn   any
	}{
		{"cuStreamCreate", &g.createStream}, {"cuStreamDestroy_v2", &g.destroyStream},
		{"cuEventCreate", &g.createEvent}, {"cuEventDestroy_v2", &g.destroyEvent},
		{"cuEventRecord", &g.recordEvent}, {"cuStreamWaitEvent", &g.waitEvent},
		{"cuStreamBeginCapture_v2", &g.beginCapture}, {"cuStreamEndCapture", &g.endCapture},
		{"cuGraphInstantiateWithFlags", &g.instantiate}, {"cuGraphDestroy", &g.destroyGraph},
		{"cuGraphLaunch", &g.launch}, {"cuGraphExecDestroy", &g.destroyExec},
	} {
		addr, err := lookupCUDASym(r.lib, symbol.name)
		if err != nil {
			return nil, fmt.Errorf("load CUDA graph symbol %s: %w", symbol.name, err)
		}
		registerCUDAFunc(symbol.fn, addr)
	}
	return g, nil
}

// Draft verification requires resident banks. Ordinary decode batches
// can also run with a mapped group pager, checked by residentBatchLimitLocked.
func (m *ResidentExperts) supportsBatchGraphsLocked() bool {
	return m.paged == nil && m.r.decodeGraphs != nil
}

func (m *ResidentExperts) EnableRoutedDecodeGraph() error {
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if m.paged != nil && (m.paged.device == nil || m.paged.device.decode == nil) {
		return fmt.Errorf("paged Q4 capture requires mapped decode staging")
	}
	if r.lib == 0 {
		return fmt.Errorf("CUDA resident experts are closed")
	}
	if r.decodeGraphs != nil {
		return nil
	}
	g, err := r.graphDriver()
	if err != nil {
		return err
	}
	return r.withContext(func() error {
		if err := g.open(m); err != nil {
			return err
		}
		r.decodeGraphs = g
		return nil
	})
}

func (g *routedDecodeGraphs) open(m *ResidentExperts) (err error) {
	r := m.r
	const streamNonBlocking = 1
	const eventDisableTiming = 2
	// The blocking stream orders graph work with the synchronous copies
	// on the legacy stream that supply and receive each token.
	if err := routedCUDAError("create routed decode stream", g.createStream(&g.stream, 0)); err != nil {
		return err
	}
	// Release partial setup while the CUDA context is still current.
	// Once setup succeeds, the resident model owns all the handles.
	defer func() {
		if err != nil {
			err = errors.Join(err, g.close())
		}
	}()
	// For paging, reserve the auxiliary stream exclusively for a ready
	// prefix. Never fork the shared expert or DFlash on this stream.
	if m.paged != nil {
		g.pagedAux = m.paged.device.decode.pipeline != 0
		if !g.pagedAux {
			return nil
		}
	}
	// Multi-stream MoE fork-join adds ~60 MiB of CUDA graph driver memory;
	// auto-enabled on Linux when >= 512 MiB free VRAM headroom exists (kill switch: EOS_RECURRENT_MOE_GRAPH_FORK=0).
	forkEnv := os.Getenv("EOS_RECURRENT_MOE_GRAPH_FORK")
	wantFork := forkEnv == "1"
	if !wantFork && forkEnv != "0" && runtime.GOOS == "linux" && r.d.memInfo != nil {
		var freeB, totalB uintptr
		if r.d.memInfo(&freeB, &totalB) == 0 && freeB >= (512<<20) {
			wantFork = true
		}
	}
	if wantFork {
		if err := routedCUDAError("create routed decode aux stream", g.createStream(&g.auxStream, streamNonBlocking)); err != nil {
			return err
		}
		if err := routedCUDAError("create routed decode fork event", g.createEvent(&g.forkEvent, eventDisableTiming)); err != nil {
			return err
		}
		if err := routedCUDAError("create routed decode join event", g.createEvent(&g.joinEvent, eventDisableTiming)); err != nil {
			return err
		}
	}
	if !g.pagedAux && os.Getenv("EOS_RECURRENT_MOE_DFLASH_NO_OVERLAP") != "1" {
		if err := routedCUDAError("create DFlash2 commit stream", g.createStream(&g.commitStream, streamNonBlocking)); err != nil {
			return err
		}
		if err := routedCUDAError("create DFlash2 commit fork event", g.createEvent(&g.commitForkEvent, eventDisableTiming)); err != nil {
			return err
		}
		if err := routedCUDAError("create DFlash2 commit join event", g.createEvent(&g.commitJoinEvent, eventDisableTiming)); err != nil {
			return err
		}
	}
	return nil
}

func (g *routedDecodeGraphs) canFork(r *RoutedQ4) bool {
	return g != nil && !g.pagedAux && g.auxStream != 0 && r.launchStream == g.stream
}

// canForkPrefill reports whether normal prefill on the legacy default stream
// may fork onto auxStream.
func (g *routedDecodeGraphs) canForkPrefill(r *RoutedQ4) bool {
	return g != nil && !g.pagedAux && g.auxStream != 0 && r.launchStream == 0
}

// fork records a CUDA graph branch onto auxStream that executes concurrently with
// subsequent main-stream work until join is called.
func (g *routedDecodeGraphs) fork(r *RoutedQ4, work func() error) error {
	if err := routedCUDAError("record graph fork event", g.recordEvent(g.forkEvent, r.launchStream)); err != nil {
		return err
	}
	if err := routedCUDAError("wait graph fork event", g.waitEvent(g.auxStream, g.forkEvent, 0)); err != nil {
		return err
	}
	prev := r.launchStream
	r.launchStream = g.auxStream
	err := work()
	r.launchStream = prev
	if err != nil {
		return err
	}
	return routedCUDAError("record graph join event", g.recordEvent(g.joinEvent, g.auxStream))
}

func (g *routedDecodeGraphs) join() error {
	return g.joinOn(g.stream)
}

func (g *routedDecodeGraphs) joinOn(stream uintptr) error {
	return routedCUDAError("wait graph join event", g.waitEvent(stream, g.joinEvent, 0))
}

func (g *routedDecodeGraphs) canForkCommit(r *RoutedQ4) bool {
	return g != nil && g.commitStream != 0 && r.launchStream == g.stream
}

// forkCommit records a concurrent DFlash2 context-commit branch onto commitStream
// (for overlapping layers 36..39 + VocabHead with FC + K/V projection of verified tokens).
func (g *routedDecodeGraphs) forkCommit(r *RoutedQ4, work func() error) error {
	if err := routedCUDAError("record DFlash2 commit fork event", g.recordEvent(g.commitForkEvent, g.stream)); err != nil {
		return err
	}
	if err := routedCUDAError("wait DFlash2 commit fork event", g.waitEvent(g.commitStream, g.commitForkEvent, 0)); err != nil {
		return err
	}
	prev := r.launchStream
	r.launchStream = g.commitStream
	err := work()
	r.launchStream = prev
	if err != nil {
		return err
	}
	return routedCUDAError("record DFlash2 commit join event", g.recordEvent(g.commitJoinEvent, g.commitStream))
}

func (g *routedDecodeGraphs) joinCommit() error {
	return routedCUDAError("wait DFlash2 commit join event", g.waitEvent(g.stream, g.commitJoinEvent, 0))
}

// capture runs with an active CUDA context and the routed workspace locked.
// Kernels use fixed buffer addresses owned by this decode session.
func (g *routedDecodeGraphs) capture(r *RoutedQ4, enqueue func() error) (exec uintptr, err error) {
	const threadLocalCapture = 1
	if err := routedCUDAError("begin routed decode capture", g.beginCapture(g.stream, threadLocalCapture)); err != nil {
		return 0, err
	}
	r.launchStream = g.stream
	var graph uintptr
	defer func() {
		if r.launchStream != 0 {
			r.launchStream = 0
			_ = g.endCapture(g.stream, &graph)
		}
		if graph != 0 {
			err = errors.Join(err, routedCUDAError("destroy routed decode graph", g.destroyGraph(graph)))
		}
	}()
	enqueueErr := enqueue()
	r.launchStream = 0
	endErr := routedCUDAError("end routed decode capture", g.endCapture(g.stream, &graph))
	if err := errors.Join(enqueueErr, endErr); err != nil {
		return 0, err
	}
	if err := routedCUDAError("instantiate routed decode graph", g.instantiate(&exec, graph, 0)); err != nil {
		return 0, err
	}
	g.executables[exec] = struct{}{}
	return exec, nil
}

func (g *routedDecodeGraphs) release(exec uintptr) error {
	if err := routedCUDAError("destroy routed decode executable", g.destroyExec(exec)); err != nil {
		return err
	}
	delete(g.executables, exec)
	return nil
}

func (g *routedDecodeGraphs) close() error {
	var err error
	for exec := range g.executables {
		err = errors.Join(err, g.release(exec))
	}
	if g.commitJoinEvent != 0 {
		err = errors.Join(err, routedCUDAError("destroy DFlash2 commit join event", g.destroyEvent(g.commitJoinEvent)))
	}
	if g.commitForkEvent != 0 {
		err = errors.Join(err, routedCUDAError("destroy DFlash2 commit fork event", g.destroyEvent(g.commitForkEvent)))
	}
	if g.commitStream != 0 {
		err = errors.Join(err, routedCUDAError("destroy DFlash2 commit stream", g.destroyStream(g.commitStream)))
	}
	if g.joinEvent != 0 {
		err = errors.Join(err, routedCUDAError("destroy routed decode join event", g.destroyEvent(g.joinEvent)))
	}
	if g.forkEvent != 0 {
		err = errors.Join(err, routedCUDAError("destroy routed decode fork event", g.destroyEvent(g.forkEvent)))
	}
	if g.auxStream != 0 {
		err = errors.Join(err, routedCUDAError("destroy routed decode aux stream", g.destroyStream(g.auxStream)))
	}
	return errors.Join(err, routedCUDAError("destroy routed decode stream", g.destroyStream(g.stream)))
}
