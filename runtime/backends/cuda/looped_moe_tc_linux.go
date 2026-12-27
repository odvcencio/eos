//go:build linux && (amd64 || arm64)

package cuda

import "sync"

// Each program has fixed source and compiler options. Cache the compiled
// PTX by compute capability. Module and function handles belong to the
// workspace that loaded the PTX and must never cross a context lifetime.
type loopedTCProgram struct {
	name, src string
	mu        sync.Mutex
	ptx       map[[2]int]string
}

func (p *loopedTCProgram) load(r *RoutedQ4) (uintptr, error) {
	code, err := p.compile(r)
	if err != nil {
		return 0, err
	}
	return loadNVRTCPTX(r, p.name, code)
}

func (p *loopedTCProgram) compile(r *RoutedQ4) (string, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	key := [2]int{r.smMajor, r.smMinor}
	if code, ok := p.ptx[key]; ok {
		return code, nil
	}
	code, err := compileNVRTCPTX(r, p.name, p.src)
	if err != nil {
		return "", err
	}
	if p.ptx == nil {
		p.ptx = make(map[[2]int]string)
	}
	p.ptx[key] = code
	return code, nil
}
