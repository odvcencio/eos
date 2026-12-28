//go:build linux && (amd64 || arm64)

package nvrtcguard

import (
	"os"
	"os/exec"
	"os/signal"
	"testing"
	"time"

	"golang.org/x/sys/unix"
)

func TestOnlyRepairSignalReset(t *testing.T) {
	sig := unix.SIGTERM
	original := action{handler: 123, flags: 0x1c000004, mask: ^uint64(0)}
	reset := action{handler: 123, flags: 0x14000000, mask: 1 << (sig - 1)}
	if !overwritten(sig, original, reset) {
		t.Fatal("missed signal() reset")
	}
	for _, other := range []action{
		original,
		{handler: 234, flags: reset.flags, mask: reset.mask},
		{handler: 123, flags: reset.flags | 4, mask: reset.mask},
		{handler: 123, flags: reset.flags, mask: 0},
	} {
		if overwritten(sig, original, other) {
			t.Fatalf("would replace unrelated disposition %+v", other)
		}
	}
	for _, h := range []uintptr{0, 1} {
		original.handler = h
		reset.handler = h
		if overwritten(sig, original, reset) {
			t.Fatalf("would replace handler %d", h)
		}
	}
}

func TestCompilePreservesSignalDelivery(t *testing.T) {
	// Keep the simulated signal() calls out of the parent test process.
	if os.Getenv("EOS_NVRTC_SIGNAL_CHILD") != "1" {
		cmd := exec.Command(os.Args[0], "-test.run=^TestCompilePreservesSignalDelivery$")
		cmd.Env = append(os.Environ(), "EOS_NVRTC_SIGNAL_CHILD=1")
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("child: %v\n%s", err, out)
		}
		return
	}
	ch := make(chan os.Signal, 1)
	signal.Notify(ch, unix.SIGINT, unix.SIGTERM, unix.SIGXFSZ)
	defer signal.Stop(ch)
	for _, sig := range []unix.Signal{unix.SIGINT, unix.SIGTERM, unix.SIGXFSZ} {
		var before, after action
		if err := sigaction(sig, nil, &before); err != nil {
			t.Fatal(err)
		}
		compile := Wrap(func(uintptr, int32, uintptr) int32 {
			reset := before
			reset.flags = 0x10000000 | (before.flags & 0x04000000)
			reset.mask = 1 << (sig - 1)
			if err := sigaction(sig, &reset, nil); err != nil {
				t.Fatal(err)
			}
			return 6 // compiler error also needs cleanup
		})
		if rc := compile(0, 0, 0); rc != 6 {
			t.Fatalf("changed compiler return code: %d", rc)
		}
		if err := sigaction(sig, nil, &after); err != nil {
			t.Fatal(err)
		}
		if after != before {
			t.Fatalf("%v: before=%+v after=%+v", sig, before, after)
		}
		if err := unix.Kill(os.Getpid(), sig); err != nil {
			t.Fatal(err)
		}
		select {
		case got := <-ch:
			if got != sig {
				t.Fatalf("got %v want %v", got, sig)
			}
		case <-time.After(3 * time.Second):
			t.Fatalf("no notification for %v", sig)
		}
	}
}
