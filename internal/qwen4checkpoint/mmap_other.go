//go:build !linux

package qwen4checkpoint

import "os"

func fadviseDontNeed(_ *os.File) {}
func fadviseRandom(_ *os.File)   {}

func readFileNoCache(path string) ([]byte, error) { return os.ReadFile(path) }
