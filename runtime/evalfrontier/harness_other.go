//go:build !unix

package evalfrontier

import (
	"os/exec"
	"time"
)

func configureEvalCmdGroup(cmd *exec.Cmd) {
	cmd.WaitDelay = 500 * time.Millisecond
}
