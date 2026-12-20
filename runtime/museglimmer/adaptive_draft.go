package museglimmer

import (
	"os"
	"sync"
)

type adaptiveDraftController struct {
	mu sync.Mutex
	maxCap int
	ema float64
	rounds int
	disabled bool
}

func newAdaptiveDraftController(maxCap int) *adaptiveDraftController {
	if maxCap < 1 { maxCap = 1 }
	return &adaptiveDraftController{maxCap:maxCap, ema:1, disabled: os.Getenv("EOS_ADAPTIVE_DRAFT") == "0"}
}

func (c *adaptiveDraftController) NextMaxDraft() int {
	c.mu.Lock(); defer c.mu.Unlock()
	if c.disabled { return c.maxCap }
	n := c.maxCap
	switch { case c.ema < .15: n=2; case c.ema < .30: n=4; case c.ema < .55: n=8 }
	if n > c.maxCap { n=c.maxCap }; if n < 1 { n=1 }; return n
}

func (c *adaptiveDraftController) Observe(proposed, accepted int) {
	if proposed <= 0 { return }
	if accepted < 0 { accepted=0 }; if accepted > proposed { accepted=proposed }
	c.mu.Lock(); defer c.mu.Unlock()
	ratio:=float64(accepted)/float64(proposed)
	if ratio >= .75 { if c.ema < .65 { c.ema=.65 } } else { c.ema=.65*ratio+.35*c.ema }
	c.rounds++
}

func (c *adaptiveDraftController) Stats() (ema float64, curDraft int, rounds int) {
	c.mu.Lock(); defer c.mu.Unlock()
	n:=c.maxCap; if !c.disabled { n=c.nextLocked() }
	return c.ema,n,c.rounds
}
func (c *adaptiveDraftController) nextLocked() int {
	n:=c.maxCap; switch { case c.ema < .15:n=2; case c.ema < .30:n=4; case c.ema < .55:n=8 }; if n>c.maxCap {n=c.maxCap}; if n<1 {n=1}; return n
}
