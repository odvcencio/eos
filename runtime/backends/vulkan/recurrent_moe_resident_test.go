package vulkan

import (
	"encoding/binary"
	"testing"
)

func TestRecurrentMoEVulkanSPIRVModules(t *testing.T) {
	mods := RecurrentMoESPIRVShaders()
	if len(mods) != 3 {
		t.Fatalf("expected 3 RecurrentMoE Vulkan SPIR-V modules, got %d", len(mods))
	}
	const spirvMagic = 0x07230203
	for _, m := range mods {
		if len(m.Bytes) < 20 || len(m.Bytes)%4 != 0 {
			t.Fatalf("SPIR-V module %s invalid length %d", m.Name, len(m.Bytes))
		}
		magic := binary.LittleEndian.Uint32(m.Bytes[:4])
		if magic != spirvMagic {
			t.Fatalf("SPIR-V module %s bad magic 0x%x (want 0x%x)", m.Name, magic, spirvMagic)
		}
		version := binary.LittleEndian.Uint32(m.Bytes[4:8])
		if version < 0x00010300 {
			t.Fatalf("SPIR-V module %s unexpected version 0x%x", m.Name, version)
		}
		t.Logf("SPIR-V %s: %d bytes (version 0x%08x)", m.Name, len(m.Bytes), version)
	}
}
