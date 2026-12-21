.PHONY: build build-pure build-slim build-serve install test-short test build-wasm-nedo bench-serve

build:
	CGO_ENABLED=1 go build -ldflags="-s -w" -o eos ./cmd/eos
	CGO_ENABLED=1 go build -ldflags="-s -w" -o eos-glimmer ./cmd/eos-glimmer

build-pure:
	CGO_ENABLED=0 go build -ldflags="-s -w" -o eos ./cmd/eos
	CGO_ENABLED=0 go build -ldflags="-s -w" -o eos-glimmer ./cmd/eos-glimmer

build-slim:
	CGO_ENABLED=0 go build -tags 'grammar_subset grammar_subset_go grammar_subset_python grammar_subset_javascript grammar_subset_typescript grammar_subset_rust grammar_subset_json grammar_subset_cpp noscience' -ldflags="-s -w" -o eos-slim ./cmd/eos

build-serve:
	CGO_ENABLED=0 go build -ldflags="-s -w" -o eos-serve ./cmd/eos-serve

install: build
	mkdir -p $(HOME)/.local/bin
	install -m 0755 eos $(HOME)/.local/bin/eos
	install -m 0755 eos-glimmer $(HOME)/.local/bin/eos-glimmer

test-short:
	CGO_ENABLED=0 go test -short ./artifact/... ./cmd/... ./compiler ./internal/... ./ir/... ./models ./runtime ./runtime/backend ./runtime/backends/... ./syntax/...

test:
	CGO_ENABLED=0 go test ./artifact/... ./cmd/... ./compiler ./internal/... ./ir/... ./models ./runtime/backend ./runtime/backends/... ./syntax/...

build-wasm-nedo:
	GOOS=js GOARCH=wasm CGO_ENABLED=0 go build -ldflags="-s -w" -o eos-nedo.wasm ./cmd/eos-nedo

bench-serve:
	python3 scripts/bench_serving.py --url $(or $(EOS_URL),http://127.0.0.1:8080/v1) --concurrency $(or $(CONCURRENCY),4) --max-tokens $(or $(MAX_TOKENS),96)
