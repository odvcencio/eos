package moecache

// schedule describes dependencies only. The planner owns TransferBytes.
// Pending assignments use existing reservations. The executor must wait
// for those generations before launching their miss group.
func schedule(c Config, p *Plan) {
	p.Ops = nil
	add := func(op Op, deps ...int) int {
		for _, dep := range deps {
			if dep >= 0 {
				op.Wait = append(op.Wait, dep)
			}
		}
		p.Ops = append(p.Ops, op)
		return len(p.Ops) - 1
	}

	var reduce Op
	reduce.Kind, reduce.Lane = Reduce, Compute
	compute, transfer := -1, -1
	if n := len(p.Hits); n > 0 {
		gate := add(Op{Kind: HitGateUp, Lane: Compute, Bank: GateUp, Count: n})
		compute = add(Op{Kind: HitDown, Lane: Compute, Bank: Down, Count: n}, gate)
		reduce.Wait = append(reduce.Wait, compute)
	}
	if c.Hook {
		hook := add(Op{Kind: Hook, Lane: Auxiliary}, compute)
		reduce.Wait = append(reduce.Wait, hook)
	}

	// Alternate two tiles unless the arena only has room for one expert.
	// A tile is reusable after its previous down projection consumes it.
	buffers := min(2, max(1, c.TransientSlots))
	width := max(1, c.TransientSlots/2)
	freeAfter := [2]int{-1, -1}
	for start, group := 0, 0; start < len(p.Misses); group++ {
		end := start + min(width, len(p.Misses)-start)
		tile := group % buffers
		// Each bank may need several contiguous copies around pending rows.
		// Chain them on the copy lane, returning the last event for the join.
		copyBank := func(kind OpKind, bank Bank, bytes uint64, reuse int) int {
			last := -1
			for i := start; i < end; {
				if p.Misses[i].Pending {
					i++
					continue
				}
				first := i
				for i < end && !p.Misses[i].Pending {
					i++
				}
				last = add(Op{Kind: kind, Lane: Copy, Group: group, Bank: bank,
					Start: first, Count: i - first, Bytes: uint64(i-first) * bytes}, transfer, reuse)
				transfer, reuse = last, -1
			}
			return last
		}
		gate, down := -1, -1
		if !c.Unified {
			gate = copyBank(CopyGateUp, GateUp, c.GateUpBytes, freeAfter[tile])
			down = copyBank(CopyDown, Down, c.DownBytes, -1)
		}
		// Gate/up compute can run while the down bank is still in flight.
		gu := add(Op{Kind: MissGateUp, Lane: Compute, Group: group, Bank: GateUp,
			Start: start, Count: end - start}, compute, gate)
		compute = add(Op{Kind: MissDown, Lane: Compute, Group: group, Bank: Down,
			Start: start, Count: end - start}, gu, down)
		freeAfter[tile] = compute
		reduce.Wait = append(reduce.Wait, compute)
		start = end
	}
	add(reduce)
}
