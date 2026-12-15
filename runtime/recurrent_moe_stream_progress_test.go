package eosruntime

import (
	"math/rand"
	"strings"
	"testing"
)

func TestRecurrentMoEIncrementalStopAndStream(t *testing.T) {
	run := func(t *testing.T, chunks, stops []string) {
		var (
			raw, emitted string
			cur          recurrentMoEStreamCursor
		)
		for step, chunk := range chunks {
			previous := len(raw)
			raw += chunk
			trimmed, stopped := trimRecurrentMoEStopString(raw, previous, stops)
			trimmedRef, stoppedRef := trimStopString(raw, stops)
			if trimmed != trimmedRef || stopped != stoppedRef {
				t.Fatalf("step %d raw=%q stops=%q trimmed=%q/%q stopped=%v/%v", step, raw, stops, trimmed, trimmedRef, stopped, stoppedRef)
			}
			final := step == len(chunks)-1 || stopped
			visibleRef := recurrentMoEStreamPrefix(trimmedRef, stops, final)
			deltaRef := ""
			if len(visibleRef) > len(emitted) && strings.HasPrefix(visibleRef, emitted) {
				deltaRef = visibleRef[len(emitted):]
				emitted = visibleRef
			}
			if delta := cur.next(trimmed, stops, final); delta != deltaRef {
				t.Fatalf("step %d raw=%q stops=%q delta=%q/%q visible=%q emitted=%q final=%v", step, raw, stops, delta, deltaRef, visibleRef, emitted, final)
			}
			if stopped {
				break
			}
		}
	}
	cases := []struct {
		chunks, stops []string
	}{
		{[]string{"", "", "abc", ""}, []string{"", "x"}},
		{[]string{"a", "a", "b", "rest"}, []string{"ab"}},
		{[]string{"aa", "aa", "bhidden"}, []string{"aab", "ab", "aaab"}},
		{[]string{"aaa", "ab"}, []string{"aaab", "aab", "ab"}},
		{[]string{"hello<stop>ignored", "more"}, []string{"<stop>", "ello"}},
		{[]string{"ab", "a", "ab"}, []string{"aab", "aba", "bab"}},
		{[]string{"xyz"}, []string{""}},
		{[]string{"abc"}, []string{"", "bc", ""}},
		{[]string{"\xff\xfeab", "c\x80\x81xyz\xc3", "\x28def"}, []string{"xyz", "bc"}},
		{[]string{"no", "match", "here"}, []string{"zzz", "matching", ""}},
		{[]string{"partial", "stop-at-end"}, []string{"stop-at-end"}},
		{[]string{"endswithpartialsto"}, []string{"stopstring"}},
	}
	for _, s := range []string{"héllo→wörld½😀end", "\xff\xfeabc\x80xyz\xc3\x28def\xe2\x82", "a\xf0\x9f\x98\x80b\xed\xa0\x80c"} {
		chunks := make([]string, 0, len(s))
		for i := 0; i < len(s); i++ {
			chunks = append(chunks, s[i:i+1])
		}
		cases = append(cases, struct{ chunks, stops []string }{chunks, []string{"😀en", "xyz", "→w"}})
		for cut := 0; cut <= len(s); cut++ {
			cases = append(cases, struct{ chunks, stops []string }{[]string{s[:cut], s[cut:]}, []string{"xyz", "½😀"}})
		}
	}
	for _, c := range cases {
		run(t, c.chunks, c.stops)
	}
	rng := rand.New(rand.NewSource(1))
	for i := 0; i < 250; i++ {
		full := make([]byte, 1+rng.Intn(128))
		_, _ = rng.Read(full)

		var chunks []string
		var boundaries []int
		for off := 0; off < len(full); {
			end := off + 1 + rng.Intn(8)
			if end > len(full) {
				end = len(full)
			}
			chunks = append(chunks, string(full[off:end]))
			off = end
			if off < len(full) {
				boundaries = append(boundaries, off)
			}
		}

		stops := []string{"<never-match>"}
		if rng.Intn(2) == 0 {
			stops = append(stops, string(full[:1]))
		}
		if len(boundaries) > 0 {
			b := boundaries[rng.Intn(len(boundaries))]
			stops = append(stops, string(full[b-1:b+1]))
		}
		run(t, chunks, stops)
	}
}

func BenchmarkRecurrentMoEStreamProgress(b *testing.B) {
	stops := []string{"zz-stop-alpha", "qq-never-match", "<eos-marker>", "aaaaaaaaaaaaaaaa"}
	b.Run("Reference", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			var raw strings.Builder
			var emitted string
			total := 0
			for i := 0; i < 4096; i++ {
				raw.WriteString("abc ")
				trimmed, _ := trimStopString(raw.String(), stops)
				visible := recurrentMoEStreamPrefix(trimmed, stops, false)
				if len(visible) > len(emitted) && strings.HasPrefix(visible, emitted) {
					total += len(visible) - len(emitted)
					emitted = visible
				}
			}
			if total != raw.Len() {
				b.Fatalf("emitted %d bytes, want %d", total, raw.Len())
			}
		}
	})
	b.Run("Incremental", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			var raw strings.Builder
			var cur recurrentMoEStreamCursor
			total := 0
			for i := 0; i < 4096; i++ {
				previous := raw.Len()
				raw.WriteString("abc ")
				trimmed, _ := trimRecurrentMoEStopString(raw.String(), previous, stops)
				total += len(cur.next(trimmed, stops, false))
			}
			if total != raw.Len() {
				b.Fatalf("emitted %d bytes, want %d", total, raw.Len())
			}
		}
	})
}
