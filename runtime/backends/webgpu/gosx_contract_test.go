package webgpu

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"os/exec"
	"reflect"
	"regexp"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

func TestGoSXWebGPUDeviceInjectionAndFailClosed(t *testing.T) {
	var injector backend.DeviceInjector = New()
	b := injector.(*Backend)
	injector.SetExternalDevice(struct{}{})
	if b.externalDevice == nil {
		t.Fatal("device was not injected")
	}
	injector.SetExternalDevice(nil)
	if b.externalDevice != nil {
		t.Fatal("device handle was not cleared")
	}
	b.SetRequireDeviceExecution(true)
	if !b.requireDevice {
		t.Fatal("strict device execution setting not retained")
	}
}

func TestResidentWebGPUShaderContracts(t *testing.T) {
	families := []any{DeformableWGSLKernels(), AllDeformableTriadWGSLKernels(), DenoiserWGSLKernels(), NRCWGSLKernels(), NeDOWGSLKernels(), NeDOV2WGSLKernels(), NeDOV3WGSLKernels(), NeDOV4WGSLKernels(), NeDOFastFusedWGSLKernels(), OmniWGSLKernels(), LoopedMoEWGSLShaders(), RecurrentMoEWGSLKernels()}
	names := []string{"deformable", "deformable-triad", "denoiser", "nrc", "nedo", "nedo-v2", "nedo-v3", "nedo-v4", "nedo-fast-fused", "omni", "looped-moe", "recurrent-moe"}
	naga, _ := exec.LookPath("naga")
	seen := map[string]bool{}
	for i, family := range families {
		t.Run(names[i], func(t *testing.T) {
			values := reflect.ValueOf(family)
			if values.Len() == 0 {
				t.Fatal("shader family is empty")
			}
			local := map[string]bool{}
			for j := 0; j < values.Len(); j++ {
				k := values.Index(j)
				entry := k.FieldByName("Entry").String()
				source := k.FieldByName("Source").String()
				if entry == "" || local[entry] {
					t.Fatalf("empty or duplicate entry point %q", entry)
				}
				local[entry] = true
				sum := sha256.Sum256([]byte(source))
				wantHash := hex.EncodeToString(sum[:])
				if len(wantHash) != 64 {
					t.Fatal("invalid SHA256 length")
				}
				method := k.MethodByName("SourceHash")
				if method.IsValid() {
					if got := method.Call(nil)[0].String(); got != wantHash {
						t.Errorf("SourceHash() = %q, want %q", got, wantHash)
					}
				} else if k.CanInterface() {
					switch value := k.Interface().(type) {
					case NeDOKernel:
						if got := value.SourceHash(); got != wantHash {
							t.Errorf("SourceHash() = %q, want %q", got, wantHash)
						}
					case OmniWGSLKernel:
						if got := value.SourceHash(); got != wantHash {
							t.Errorf("SourceHash() = %q, want %q", got, wantHash)
						}
					}
				}
				if seen[entry] && source == "" {
					t.Errorf("empty source for repeated entry %q", entry)
				}
				seen[entry] = true
				if !regexp.MustCompile(`(?m)fn\s+` + regexp.QuoteMeta(entry) + `\s*\(`).MatchString(source) {
					t.Errorf("entry %q missing from WGSL", entry)
				}
				if naga != "" {
					f, err := os.CreateTemp(t.TempDir(), "*.wgsl")
					if err != nil {
						t.Fatal(err)
					}
					if _, err = f.WriteString(source); err != nil {
						t.Fatal(err)
					}
					f.Close()
					if out, err := exec.Command(naga, f.Name()).CombinedOutput(); err != nil {
						t.Errorf("naga validation %s: %v: %s", entry, err, out)
					}
				}
			}
		})
	}
}
