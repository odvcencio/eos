package backend

import "testing"

func TestLoopedKVCapacity(t *testing.T) {
	for _, tc := range []struct{ limit, window, want int }{
		{0, 4096, 4096}, {-1, 512, 512}, {28, 4096, 28},
		{128, 512, 128}, {4096, 512, 512}, {8192, 4096, 4096},
	} {
		cfg := LoopedModelDeviceConfig{MaxContextLen: tc.limit}
		if rows := cfg.KVCapacity(tc.window); rows != tc.want {
			t.Fatalf("limit=%d window=%d got %d rows, want %d", tc.limit, tc.window, rows, tc.want)
		}
	}
}
