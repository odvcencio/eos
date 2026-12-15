package main

import (
	"fmt"
	"m31labs.dev/eos/internal/eosfind"
	"os"
)

func main() {
	var err error
	if len(os.Args) == 2 && os.Args[1] == "--mcp" {
		err = eosfind.Serve(os.Stdin, os.Stdout)
	} else {
		err = eosfind.Run(os.Args[1:], os.Stdout, os.Stderr)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "eos-find:", err)
		os.Exit(1)
	}
}
