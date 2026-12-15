package eosruntime

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strings"
	"sync/atomic"
	"time"
)

const upstreamOpenAIBackend = "upstream_openai"

type upstreamLMSlot struct {
	proxy      *httputil.ReverseProxy
	transport  *http.Transport
	requests   atomic.Int64
	errors     atomic.Int64
	totalNanos atomic.Int64
}

func newUpstreamLMSlot(address string) (*upstreamLMSlot, error) {
	endpoint, err := url.Parse(strings.TrimSpace(address))
	if err != nil || endpoint.Scheme != "http" || endpoint.Host == "" || endpoint.User != nil ||
		endpoint.RawQuery != "" || endpoint.Fragment != "" || (endpoint.Path != "" && endpoint.Path != "/") {
		return nil, fmt.Errorf("upstream must be an HTTP origin on loopback, for example http://127.0.0.1:8081")
	}
	if ip := net.ParseIP(endpoint.Hostname()); ip == nil || !ip.IsLoopback() {
		return nil, fmt.Errorf("upstream must use a loopback IP address")
	}
	transport := &http.Transport{
		DialContext:     (&net.Dialer{Timeout: 10 * time.Second, KeepAlive: 30 * time.Second}).DialContext,
		IdleConnTimeout: 90 * time.Second,
	}
	slot := &upstreamLMSlot{transport: transport}
	slot.proxy = &httputil.ReverseProxy{
		Transport:     transport,
		FlushInterval: -1,
		Rewrite: func(req *httputil.ProxyRequest) {
			req.SetURL(endpoint)
			req.Out.Header.Del("Authorization")
			req.Out.Header.Del("Cookie")
		},
		ModifyResponse: func(resp *http.Response) error {
			resp.Header.Del("Set-Cookie")
			resp.Header.Set("X-Eos-Backend", upstreamOpenAIBackend)
			if resp.StatusCode >= 400 {
				slot.errors.Add(1)
			}
			return nil
		},
		ErrorHandler: func(w http.ResponseWriter, _ *http.Request, _ error) {
			slot.errors.Add(1)
			w.Header().Set("X-Eos-Backend", upstreamOpenAIBackend)
			writeJSONError(w, http.StatusBadGateway, "upstream LM connection failed")
		},
	}
	return slot, nil
}

func (s *EmbedServer) routeLMRequest(native http.HandlerFunc) http.HandlerFunc {
	if len(s.upstreamLMs) == 0 && len(s.recurrentMoELMs) == 0 {
		return native
	}
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || s.closed.Load() {
			native(w, r)
			return
		}
		body := http.MaxBytesReader(w, r.Body, defaultEmbedServerMaxBodyBytes)
		defer body.Close()
		data, err := io.ReadAll(body)
		if err != nil {
			var limit *http.MaxBytesError
			if errors.As(err, &limit) {
				writeJSONError(w, http.StatusRequestEntityTooLarge, "completion request is too large")
			} else {
				writeJSONError(w, http.StatusBadRequest, "could not read completion request")
			}
			return
		}
		var fields map[string]json.RawMessage
		if err := json.Unmarshal(data, &fields); err != nil || fields == nil {
			writeJSONError(w, http.StatusBadRequest, "completion request must be a JSON object")
			return
		}
		var requested string
		if raw, ok := fields["model"]; ok {
			if err := json.Unmarshal(raw, &requested); err != nil {
				writeJSONError(w, http.StatusBadRequest, "model must be a string")
				return
			}
		}
		alias := strings.TrimSpace(requested)
		if alias == "" {
			alias = s.defaultAlias
			if s.upstreamLMs[alias] == nil && s.recurrentMoELMs[alias] == nil {
				if _, isProf := s.recurrentMoEProfiles[alias]; !isProf && len(s.lmOrdered) == 0 && len(s.lmNames) > 0 {
					alias = s.lmNames[0]
				}
			}
		}
		if slot := s.recurrentMoELMs[alias]; slot != nil {
			s.handleRecurrentMoECompletion(w, r, alias, slot, data)
			return
		}
		if binding, ok := s.recurrentMoEProfiles[alias]; ok {
			p := binding.profile
			s.handleRecurrentMoECompletionWithProfile(w, r, alias, binding.slot, &p, data)
			return
		}
		slot := s.upstreamLMs[alias]
		if slot == nil {
			r.Body = io.NopCloser(bytes.NewReader(data))
			native(w, r)
			return
		}
		if requested != alias {
			fields["model"], _ = json.Marshal(alias)
			data, _ = json.Marshal(fields)
		}
		r.Body = io.NopCloser(bytes.NewReader(data))
		r.ContentLength = int64(len(data))
		start := time.Now()
		slot.requests.Add(1)
		slot.proxy.ServeHTTP(w, r)
		slot.totalNanos.Add(time.Since(start).Nanoseconds())
	}
}
