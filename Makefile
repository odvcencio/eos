build-slim:
	CGO_ENABLED=0 go build -tags 'grammar_subset grammar_subset_go grammar_subset_python grammar_subset_javascript grammar_subset_typescript grammar_subset_rust grammar_subset_json grammar_subset_cpp noscience' -ldflags="-s -w" -o eos-slim ./cmd/eos

build-serve:
	CGO_ENABLED=0 go build -ldflags="-s -w" -o eos-serve ./cmd/eos-serve

test-short:
	CGO_ENABLED=0 go test -short ./artifact/... ./cmd/... ./compiler ./internal/... ./ir/... ./models ./runtime ./runtime/backend ./runtime/backends/... ./syntax/...

test:
	CGO_ENABLED=0 go test ./artifact/... ./cmd/... ./compiler ./internal/... ./ir/... ./models ./runtime/backend ./runtime/backends/... ./syntax/...

build-wasm-nedo:
	GOOS=js GOARCH=wasm CGO_ENABLED=0 go build -ldflags="-s -w" -o eos-nedo.wasm ./cmd/eos-nedo
