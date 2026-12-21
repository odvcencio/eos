//go:build !unix

package eosruntime

import (
	"os/exec"
	"time"
)

func configureExecutionCmdGroup(cmd *exec.Cmd) {
	cmd.WaitDelay = 500 * time.Millisecond
}
