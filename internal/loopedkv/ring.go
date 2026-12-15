// Package loopedkv describes the physical layout shared by Mini's KV rings.
package loopedkv

import "iter"

// Overwrites yields the live rows [start, end) that the next steps appends
// could replace. A ring that hasn't filled yet writes unused rows first.
// Once full, the next write starts at the oldest row and may wrap once.
func Overwrites(visit, capacity, steps int) iter.Seq2[int, int] {
	return func(yield func(int, int) bool) {
		if visit <= 0 || capacity <= 0 || steps <= 0 {
			return
		}
		rows := min(steps, capacity) - max(0, capacity-visit)
		if rows <= 0 {
			return
		}
		start := max(0, visit-capacity) % capacity
		first := min(rows, capacity-start)
		if !yield(start, start+first) {
			return
		}
		if first < rows {
			yield(0, rows-first)
		}
	}
}
