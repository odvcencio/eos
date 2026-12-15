//go:build !linux

package moecheckpoint

import "os"

func fadviseDontNeed(_ *os.File) {}
func fadviseRandom(_ *os.File)   {}

func readFileNoCache(path string) ([]byte, error) { return os.ReadFile(path) }
