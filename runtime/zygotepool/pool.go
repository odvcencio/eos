package zygotepool

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"sync"
	"sync/atomic"
	"time"
)

// EvalRequest is a JSON-line RPC message sent to a persistent pre-warmed worker.
type EvalRequest struct {
	ID      uint64            `json:"id"`
	Op      string            `json:"op"`
	Payload json.RawMessage   `json:"payload,omitempty"`
	Meta    map[string]string `json:"meta,omitempty"`
}

// EvalResponse is the worker's reply to an EvalRequest.
type EvalResponse struct {
	ID        uint64          `json:"id"`
	OK        bool            `json:"ok"`
	Result    json.RawMessage `json:"result,omitempty"`
	Error     string          `json:"error,omitempty"`
	ElapsedMS float64         `json:"elapsed_ms"`
}

type workerConn struct {
	cmd      *exec.Cmd
	conn     net.Conn
	enc      *json.Encoder
	dec      *bufio.Reader
	sockPath string
	mu       sync.Mutex
	dead     bool
}

// Pool manages persistent pre-warmed eval workers communicating over Unix sockets.
// Workers are spawned cleanly via exec.Command (never os.fork()) to prevent CUDA
// fork-poisoning while eliminating cold startup overhead (~3.3s -> ~30ms or less).
type Pool struct {
	workerBin  string
	workerArgs []string
	lockPath   string
	sockDir    string
	workers    []*workerConn
	idle       chan *workerConn
	nextID     atomic.Uint64
	closed     atomic.Bool
	mu         sync.Mutex
}

// NewPool starts size persistent workers executing workerBin [workerArgs... --socket <path>].
func NewPool(size int, workerBin string, workerArgs []string, lockPath string) (*Pool, error) {
	if size <= 0 {
		size = 1
	}
	if workerBin == "" {
		return nil, errors.New("zygotepool: workerBin is required")
	}
	dir, err := os.MkdirTemp("", "eos-zygote-*")
	if err != nil {
		return nil, err
	}
	p := &Pool{
		workerBin:  workerBin,
		workerArgs: append([]string(nil), workerArgs...),
		lockPath:   lockPath,
		sockDir:    dir,
		idle:       make(chan *workerConn, size),
	}
	for i := 0; i < size; i++ {
		wc, serr := p.spawnWorker(i)
		if serr != nil {
			_ = p.Close()
			return nil, serr
		}
		p.workers = append(p.workers, wc)
		p.idle <- wc
	}
	return p, nil
}

func (p *Pool) spawnWorker(idx int) (*workerConn, error) {
	sock := filepath.Join(p.sockDir, fmt.Sprintf("w-%d-%d.sock", idx, time.Now().UnixNano()))
	args := append(append([]string(nil), p.workerArgs...), "--socket", sock)
	cmd := exec.Command(p.workerBin, args...)
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	deadline := time.Now().Add(5 * time.Second)
	var conn net.Conn
	var err error
	for time.Now().Before(deadline) {
		conn, err = net.DialTimeout("unix", sock, 200*time.Millisecond)
		if err == nil {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if conn == nil {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return nil, fmt.Errorf("zygotepool: worker %d socket %s failed to come up: %v", idx, sock, err)
	}
	return &workerConn{
		cmd:      cmd,
		conn:     conn,
		enc:      json.NewEncoder(conn),
		dec:      bufio.NewReaderSize(conn, 64*1024),
		sockPath: sock,
	}, nil
}

func (p *Pool) killWorker(wc *workerConn) {
	if wc == nil {
		return
	}
	wc.dead = true
	if wc.conn != nil {
		_ = wc.conn.Close()
	}
	if wc.cmd != nil && wc.cmd.Process != nil {
		_ = wc.cmd.Process.Kill()
		_ = wc.cmd.Wait()
	}
	_ = os.Remove(wc.sockPath)
}

// Call dispatches an EvalRequest to a warm worker. If useGPULock is true and lockPath
// is configured, execution is serialized across processes via WithGPULock.
func (p *Pool) Call(req EvalRequest, useGPULock bool) (EvalResponse, error) {
	if p.closed.Load() {
		return EvalResponse{}, errors.New("zygotepool: pool is closed")
	}
	if req.ID == 0 {
		req.ID = p.nextID.Add(1)
	}
	wc := <-p.idle
	defer func() {
		if p.closed.Load() {
			p.killWorker(wc)
			return
		}
		p.idle <- wc
	}()

	execCall := func() (EvalResponse, error) {
		wc.mu.Lock()
		defer wc.mu.Unlock()
		start := time.Now()
		_ = wc.conn.SetDeadline(time.Now().Add(30 * time.Second))
		if err := wc.enc.Encode(req); err != nil {
			p.killWorker(wc)
			if nw, serr := p.spawnWorker(0); serr == nil {
				wc = nw
				if err2 := wc.enc.Encode(req); err2 != nil {
					return EvalResponse{}, err2
				}
			} else {
				return EvalResponse{}, err
			}
		}
		line, err := wc.dec.ReadBytes('\n')
		if err != nil {
			return EvalResponse{}, err
		}
		var resp EvalResponse
		if err := json.Unmarshal(line, &resp); err != nil {
			return EvalResponse{}, err
		}
		if resp.ElapsedMS == 0 {
			resp.ElapsedMS = float64(time.Since(start)) / float64(time.Millisecond)
		}
		return resp, nil
	}

	if useGPULock && p.lockPath != "" {
		var resp EvalResponse
		var callErr error
		lerr := WithGPULock(p.lockPath, func() error {
			resp, callErr = execCall()
			return callErr
		})
		if lerr != nil && callErr == nil {
			return resp, lerr
		}
		return resp, callErr
	}
	return execCall()
}

// ServeUnixWorker runs the worker-side JSON-line RPC loop on sockPath.
func ServeUnixWorker(sockPath string, handler func(EvalRequest) EvalResponse) error {
	_ = os.Remove(sockPath)
	ln, err := net.Listen("unix", sockPath)
	if err != nil {
		return err
	}
	defer func() {
		_ = ln.Close()
		_ = os.Remove(sockPath)
	}()
	conn, err := ln.Accept()
	if err != nil {
		return err
	}
	defer conn.Close()
	sc := bufio.NewScanner(conn)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	enc := json.NewEncoder(conn)
	for sc.Scan() {
		var req EvalRequest
		if err := json.Unmarshal(sc.Bytes(), &req); err != nil {
			_ = enc.Encode(EvalResponse{OK: false, Error: err.Error()})
			continue
		}
		resp := handler(req)
		if resp.ID == 0 {
			resp.ID = req.ID
		}
		if err := enc.Encode(resp); err != nil {
			return err
		}
	}
	return sc.Err()
}

func (p *Pool) Close() error {
	if p.closed.Swap(true) {
		return nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, wc := range p.workers {
		p.killWorker(wc)
	}
	p.workers = nil
	return os.RemoveAll(p.sockDir)
}
