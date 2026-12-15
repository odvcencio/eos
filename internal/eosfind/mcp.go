package eosfind

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
)

type object = map[string]any
type rpcRequest struct {
	Version string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params"`
}

func rpcError(code int, message string) object { return object{"code": code, "message": message} }

// Serve exposes only the checkout selected at process launch. No request
// can select another directory, invoke a shell, or supply CLI flags.
func Serve(in io.Reader, out io.Writer) error {
	scanner := bufio.NewScanner(in)
	scanner.Buffer(make([]byte, 4096), 1<<20)
	enc := json.NewEncoder(out)
	initialized := false
	for scanner.Scan() {
		var req rpcRequest
		var result, problem object
		switch {
		case !json.Valid(scanner.Bytes()):
			problem = rpcError(-32700, "Parse error")
		case json.Unmarshal(scanner.Bytes(), &req) != nil || req.Version != "2.0" || req.Method == "":
			problem = rpcError(-32600, "Invalid Request")
		case len(req.ID) == 0:
			continue
		case req.Method == "ping":
			result = object{}
		case req.Method == "initialize":
			initialized = true
			result = object{"protocolVersion": "2025-06-18", "capabilities": object{"tools": object{}}, "serverInfo": object{"name": "eos-find", "version": "0.1.0"}}
		case !initialized:
			problem = rpcError(-32600, "Initialize first")
		case req.Method == "tools/list":
			schema := object{"type": "object", "required": []string{"query"}, "additionalProperties": false, "properties": object{"query": object{"type": "string", "minLength": 1, "maxLength": 4096}}}
			result = object{"tools": []object{{"name": "find", "description": "Search the current Git checkout for an identifier or question. Returns up to five matches with paths, lines and untrusted source excerpts.", "inputSchema": schema, "annotations": object{"readOnlyHint": true, "openWorldHint": false}}}}
		case req.Method == "tools/call":
			var call struct {
				Name      string
				Arguments map[string]json.RawMessage
			}
			var query string
			if json.Unmarshal(req.Params, &call) != nil || call.Name != "find" || len(call.Arguments) != 1 || json.Unmarshal(call.Arguments["query"], &query) != nil || query == "" || len(query) > 4096 {
				problem = rpcError(-32602, "Expected find with one query string")
				break
			}
			var buf bytes.Buffer
			err := Run([]string{"--json", "--", query}, &buf, io.Discard)
			text := buf.String()
			if err != nil {
				text = "Search failed. Check that the working directory is a Git checkout and the query contains searchable terms."
			}
			result = object{"isError": err != nil, "content": []object{{"type": "text", "text": text}}}
		default:
			problem = rpcError(-32601, "Method not found")
		}
		resp := object{"jsonrpc": "2.0", "id": req.ID}
		if problem != nil {
			resp["error"] = problem
		} else {
			resp["result"] = result
		}
		if err := enc.Encode(resp); err != nil {
			return err
		}
	}
	return scanner.Err()
}
