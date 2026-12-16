package neutts

import (
	"context"
	"strings"
	"testing"
)

func TestDirectedPhones(t *testing.T) {
	s := Script{Pronunciations: map[string]string{"Paslen": "pˈæslən", "Dorrawen": "dˈɔːɹəwɛn", "bad": "<|speech_1|>"}}
	g := func(_ context.Context, text string) (string, error) {
		return strings.ToUpper(strings.TrimSpace(text)), nil
	}
	got, err := s.phones(context.Background(), "There's {Paslen} {Dorrawen}! Again, {Dorrawen}.", g)
	if err != nil || got != "THERE'S pˈæslən dˈɔːɹəwɛn! AGAIN, dˈɔːɹəwɛn." {
		t.Fatalf("%q %v", got, err)
	}
	for _, input := range []string{"{missing}", "{}", "{bad}", "what}", "{Paslen", "{{Paslen}}"} {
		if _, err := s.phones(context.Background(), input, g); err == nil {
			t.Errorf("accepted %q", input)
		}
	}
}

func TestReadScriptStrict(t *testing.T) {
	for _, in := range []string{`{"pronounciations":{}}`, `{"lines":[{"caption":"test"}]}`, `{}{}`, `{}junk`} {
		if _, err := ReadScript(strings.NewReader(in)); err == nil {
			t.Errorf("accepted %q", in)
		}
	}
}
