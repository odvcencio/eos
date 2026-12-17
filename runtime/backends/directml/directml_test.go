package directml

import (
	"testing"

	eosartifact "m31labs.dev/eos/artifact/eos"
)

func TestNewAndNewStrict(t *testing.T) {
	if New().Kind() != eosartifact.BackendDirectML {
		t.Fatal("New returned wrong backend")
	}
	if NewStrict().Kind() != eosartifact.BackendDirectML {
		t.Fatal("NewStrict returned wrong backend")
	}
}
