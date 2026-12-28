package compiler

import (
	"strings"
	"testing"
)

func TestBuildRejectsKVWriteAfterReturn(t *testing.T) {
	src := []byte(`pipeline decode_step(x: f16[T, D], cache: kv_cache) -> f16[T, D] {
    return x
    kv_write(cache, x)
}`)
	_, err := Build(src, Options{ModuleName: "return_position"})
	if err == nil {
		t.Fatal("expected diagnostic for statement after return")
	}
	if want := "error:3:5: statement after return is unreachable"; !strings.Contains(err.Error(), want) {
		t.Fatalf("diagnostic = %v, want %q", err, want)
	}
}

func TestBuildAllowsKVWriteBeforeFinalReturn(t *testing.T) {
	src := []byte(`pipeline decode_step(x: f16[T, D], cache: kv_cache) -> f16[T, D] {
    kv_write(cache, x)
    return x
}`)
	if _, err := Build(src, Options{ModuleName: "return_position"}); err != nil {
		t.Fatalf("build: %v", err)
	}
}

func TestBuildAllowsReturnOnlyBody(t *testing.T) {
	src := []byte(`pipeline identity(x: f16[T, D]) -> f16[T, D] {
    return x
}`)
	if _, err := Build(src, Options{ModuleName: "return_only"}); err != nil {
		t.Fatalf("build: %v", err)
	}
}
