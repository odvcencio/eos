// Run from the Buckley checkout against its own config and registry.
package main

import (
	"context"
	"fmt"
	"strings"
	"time"

	"m31labs.dev/buckley/pkg/config"
	"m31labs.dev/buckley/pkg/mcp"
	"m31labs.dev/buckley/pkg/tool"
)

func main() {
	cfg, err := config.Load()
	if err != nil {
		panic(err)
	}
	if !cfg.MCP.Enabled {
		panic("MCP disabled")
	}
	for _, s := range cfg.MCP.Servers {
		if s.Name != "eos" || !s.Enabled {
			continue
		}
		ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
		defer cancel()
		only := config.MCPConfig{Enabled: true, Servers: []config.MCPServerConfig{s}}
		manager, err := mcp.ManagerFromConfig(ctx, only)
		if err != nil {
			panic(err)
		}
		defer manager.Close()
		registry := tool.NewRegistry()
		names := tool.RegisterMCPTools(registry, manager, only)
		find, ok := registry.Get("mcp_eos_find")
		if !ok {
			panic(fmt.Sprint("tool missing ", names))
		}
		result, err := find.Execute(map[string]any{"query": "isReadOnlyCommand"})
		if err != nil {
			panic(err)
		}
		if !result.Success || !strings.Contains(fmt.Sprint(result.Data["output"]), "pkg/approval/modes.go") {
			panic("missing expected Buckley result")
		}
		fmt.Println("Buckley registered and called mcp_eos_find, found pkg/approval/modes.go")
		return
	}
	panic("missing eos server")
}
