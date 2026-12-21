package glimmerserve

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"m31labs.dev/eos/runtime/museglimmer"
)

const (
	// DisaggPrefillPath is the internal HTTP endpoint for disaggregated KV prefill.
	DisaggPrefillPath = "/v1/internal/prefill_kv"

	headerFirstToken = "X-Eos-First-Token"
	headerSeqLen     = "X-Eos-Seq-Len"
	headerPrefillMS  = "X-Eos-Prefill-Ms"
)

// DisaggPrefillRequest is the JSON request body accepted by POST /v1/internal/prefill_kv.
type DisaggPrefillRequest struct {
	PromptIDs []int `json:"prompt_ids"`
	KVBits    int   `json:"kv_bits,omitempty"`
}

// RemotePrefillResult reports metadata and timings returned by a disaggregated prefill call.
type RemotePrefillResult struct {
	FirstToken int
	SeqLen     int
	PrefillMS  float64
	TransferMS float64
	Bytes      int64
}

type disaggSlotPool struct {
	mu      sync.Mutex
	free    []int
	cond    *sync.Cond
	closed  bool
	isBatch bool
}

func newDisaggSlotPool(maxSlots int, isBatch bool) *disaggSlotPool {
	if maxSlots < 1 {
		maxSlots = 1
	}
	free := make([]int, maxSlots)
	for i := 0; i < maxSlots; i++ {
		free[i] = i
	}
	p := &disaggSlotPool{free: free, isBatch: isBatch}
	p.cond = sync.NewCond(&p.mu)
	return p
}

func (p *disaggSlotPool) acquire(ctx context.Context) (int, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	for len(p.free) == 0 && !p.closed {
		if ctx != nil && ctx.Err() != nil {
			return -1, ctx.Err()
		}
		done := make(chan struct{})
		if ctx != nil && ctx.Done() != nil {
			go func() {
				select {
				case <-ctx.Done():
					p.mu.Lock()
					p.cond.Broadcast()
					p.mu.Unlock()
				case <-done:
				}
			}()
		}
		p.cond.Wait()
		close(done)
	}
	if p.closed {
		return -1, fmt.Errorf("disagg slot pool closed")
	}
	n := len(p.free) - 1
	slot := p.free[n]
	p.free = p.free[:n]
	return slot, nil
}

func (p *disaggSlotPool) release(slot int) {
	p.mu.Lock()
	p.free = append(p.free, slot)
	p.cond.Signal()
	p.mu.Unlock()
}

// RegisterDisaggPrefillHandler exposes POST /v1/internal/prefill_kv on mux.
// Incoming requests safely acquire an exclusive KV slot from the engine's slot pool
// so concurrent prefill requests never overwrite slot 0, prefill the prompt, export
// the KV cache as an EOSKV1 binary stream, and return it with X-Eos-* headers.
func RegisterDisaggPrefillHandler(mux *http.ServeMux, eng GlimmerEngine) {
	exporter, hasExporter := eng.(museglimmer.SlotKVExporter)
	batchEng, hasBatch := eng.(museglimmer.BatchEngine)
	maxSlots := 1
	if hasBatch && batchEng.MaxBatchSlots() > 0 {
		maxSlots = batchEng.MaxBatchSlots()
	}
	pool := newDisaggSlotPool(maxSlots, hasBatch && batchEng.MaxBatchSlots() > 0)

	mux.HandleFunc(DisaggPrefillPath, func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		if !hasExporter {
			http.Error(w, "engine does not support EOSKV1 export", http.StatusNotImplemented)
			return
		}
		var req DisaggPrefillRequest
		if err := json.NewDecoder(io.LimitReader(r.Body, 16<<20)).Decode(&req); err != nil {
			http.Error(w, fmt.Sprintf("invalid json: %v", err), http.StatusBadRequest)
			return
		}
		if len(req.PromptIDs) == 0 {
			http.Error(w, "prompt_ids must be non-empty", http.StatusBadRequest)
			return
		}
		if req.KVBits != 0 && req.KVBits != 4 && req.KVBits != 16 {
			http.Error(w, fmt.Sprintf("unsupported kv_bits=%d (want 4 or 16)", req.KVBits), http.StatusBadRequest)
			return
		}
		if engBits := eng.Stats().FullKVBits; req.KVBits != 0 && engBits != 0 && req.KVBits != engBits {
			http.Error(w, fmt.Sprintf("requested kv_bits=%d does not match engine kv_bits=%d", req.KVBits, engBits), http.StatusBadRequest)
			return
		}

		slot, err := pool.acquire(r.Context())
		if err != nil {
			http.Error(w, fmt.Sprintf("acquire slot: %v", err), http.StatusServiceUnavailable)
			return
		}
		defer pool.release(slot)

		start := time.Now()
		var firstTok int
		if pool.isBatch {
			batchEng.ResetSlot(slot)
			firstTok, err = batchEng.PrefillSlot(slot, req.PromptIDs, nil)
		} else {
			eng.Reset()
			for i, tok := range req.PromptIDs {
				if i == len(req.PromptIDs)-1 {
					firstTok, err = eng.ForwardTokenGreedy(tok)
				} else {
					_, err = eng.ForwardToken(tok)
				}
				if err != nil {
					break
				}
			}
		}
		if err != nil {
			http.Error(w, fmt.Sprintf("prefill failed: %v", err), http.StatusInternalServerError)
			return
		}
		snap, err := exporter.ExportSlotKV(slot, firstTok)
		if err != nil {
			http.Error(w, fmt.Sprintf("kv export failed: %v", err), http.StatusInternalServerError)
			return
		}
		prefillMS := float64(time.Since(start).Microseconds()) / 1000.0

		var buf bytes.Buffer
		if err := museglimmer.EncodeSlotKV(&buf, snap); err != nil {
			http.Error(w, fmt.Sprintf("eoskv1 encode failed: %v", err), http.StatusInternalServerError)
			return
		}

		w.Header().Set("Content-Type", "application/octet-stream")
		w.Header().Set("Content-Length", strconv.Itoa(buf.Len()))
		w.Header().Set(headerFirstToken, strconv.Itoa(firstTok))
		w.Header().Set(headerSeqLen, strconv.Itoa(snap.SeqLen))
		w.Header().Set(headerPrefillMS, fmt.Sprintf("%.3f", prefillMS))
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(buf.Bytes())
	})
}

// RemotePrefillClient calls a disaggregated prefill node over HTTP, decodes the
// EOSKV1 payload, and optionally imports it into a local decode slot.
type RemotePrefillClient struct {
	BaseURL    string
	HTTPClient *http.Client
}

// NewRemotePrefillClient constructs a client targeting baseURL (e.g. "http://prefill:8081").
func NewRemotePrefillClient(baseURL string, client *http.Client) *RemotePrefillClient {
	if client == nil {
		client = &http.Client{Timeout: 60 * time.Second}
	}
	return &RemotePrefillClient{
		BaseURL:    strings.TrimRight(baseURL, "/"),
		HTTPClient: client,
	}
}

// Prefill requests remote prefill of promptIDs and returns the decoded EOSKV1 snapshot.
func (c *RemotePrefillClient) Prefill(ctx context.Context, promptIDs []int, kvBits int) (*museglimmer.SlotKVSnapshot, RemotePrefillResult, error) {
	if c == nil || c.BaseURL == "" {
		return nil, RemotePrefillResult{}, fmt.Errorf("remote prefill client: empty BaseURL")
	}
	if len(promptIDs) == 0 {
		return nil, RemotePrefillResult{}, fmt.Errorf("remote prefill client: prompt_ids must be non-empty")
	}
	body, err := json.Marshal(DisaggPrefillRequest{
		PromptIDs: promptIDs,
		KVBits:    kvBits,
	})
	if err != nil {
		return nil, RemotePrefillResult{}, fmt.Errorf("remote prefill marshal: %w", err)
	}
	httpClient := c.HTTPClient
	if httpClient == nil {
		httpClient = http.DefaultClient
	}
	t0 := time.Now()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.BaseURL+DisaggPrefillPath, bytes.NewReader(body))
	if err != nil {
		return nil, RemotePrefillResult{}, fmt.Errorf("remote prefill request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := httpClient.Do(req)
	if err != nil {
		return nil, RemotePrefillResult{}, fmt.Errorf("remote prefill unreachable (%s): %w", c.BaseURL, err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return nil, RemotePrefillResult{}, fmt.Errorf("remote prefill status %d: %s", resp.StatusCode, strings.TrimSpace(string(msg)))
	}

	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, RemotePrefillResult{}, fmt.Errorf("remote prefill read body: %w", err)
	}
	snap, err := museglimmer.DecodeSlotKV(bytes.NewReader(raw))
	if err != nil {
		return nil, RemotePrefillResult{}, fmt.Errorf("remote prefill decode eoskv1: %w", err)
	}
	transferMS := float64(time.Since(t0).Microseconds()) / 1000.0

	res := RemotePrefillResult{
		FirstToken: snap.FirstToken,
		SeqLen:     snap.SeqLen,
		TransferMS: transferMS,
		Bytes:      int64(len(raw)),
	}
	if v := resp.Header.Get(headerFirstToken); v != "" {
		if ft, err := strconv.Atoi(v); err == nil {
			res.FirstToken = ft
		}
	}
	if v := resp.Header.Get(headerSeqLen); v != "" {
		if sl, err := strconv.Atoi(v); err == nil {
			res.SeqLen = sl
		}
	}
	if v := resp.Header.Get(headerPrefillMS); v != "" {
		if pm, err := strconv.ParseFloat(v, 64); err == nil {
			res.PrefillMS = pm
		}
	}
	return snap, res, nil
}

// PrefillIntoSlot calls the remote prefill node, decodes EOSKV1, and imports the KV
// state directly into dstSlot on importer.
func (c *RemotePrefillClient) PrefillIntoSlot(ctx context.Context, dstSlot int, importer museglimmer.SlotKVImporter, promptIDs []int, kvBits int) (RemotePrefillResult, error) {
	if importer == nil {
		return RemotePrefillResult{}, fmt.Errorf("remote prefill client: nil importer")
	}
	snap, res, err := c.Prefill(ctx, promptIDs, kvBits)
	if err != nil {
		return RemotePrefillResult{}, err
	}
	if err := importer.ImportSlotKV(dstSlot, snap); err != nil {
		return RemotePrefillResult{}, fmt.Errorf("remote prefill import slot %d: %w", dstSlot, err)
	}
	return res, nil
}
