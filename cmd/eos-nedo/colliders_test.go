package main

import (
	"os"
	"path/filepath"
	"testing"

	"m31labs.dev/eos/runtime/nedo"
)

func loadColliderContent(t *testing.T, content string) ([]nedo.ColliderRecord, error) {
	t.Helper()

	path := filepath.Join(t.TempDir(), "colliders.json")
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatalf("write colliders fixture: %v", err)
	}
	return loadColliders(path)
}

func TestLoadCollidersValid(t *testing.T) {
	tests := []struct {
		name    string
		content string
		want    int
	}{
		{
			name: "all four kinds",
			content: `[
				{"kind":"plane","normal":[0,1,0],"offset":1.5,"stiffness":100,"friction":0.5,"contact_radius":0.25},
				{"kind":"sphere","center":[1,2,3],"radius":2,"stiffness":100,"friction":0.5,"contact_radius":0.25},
				{"kind":"capsule","p0":[0,0,0],"p1":[0,1,0],"radius":0.5,"stiffness":100,"friction":0.5,"contact_radius":0.25},
				{"kind":"box","center":[0,0,0],"half_extents":[1,2,3],"radius":0.25,"stiffness":100,"friction":0.5,"contact_radius":0.25}
			]`,
			want: 4,
		},
		{
			name:    "plane with omitted optional coefficients",
			content: `[{"kind":"plane","normal":[0,1,0],"offset":0,"stiffness":0}]`,
			want:    1,
		},
		{
			name:    "sphere with omitted optional coefficients",
			content: `[{"kind":"sphere","center":[1,2,3],"radius":0.5,"stiffness":10}]`,
			want:    1,
		},
		{
			name:    "capsule with omitted optional coefficients",
			content: `[{"kind":"capsule","p0":[0,0,0],"p1":[0,1,0],"radius":0.5,"stiffness":10}]`,
			want:    1,
		},
		{
			name:    "box with omitted radius and optional coefficients",
			content: `[{"kind":"box","center":[0,0,0],"half_extents":[1,2,3],"stiffness":10}]`,
			want:    1,
		},
		{
			name:    "valid array with trailing newline",
			content: "[{\"kind\":\"sphere\",\"center\":[0,0,0],\"radius\":1,\"stiffness\":1}]\n",
			want:    1,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			records, err := loadColliderContent(t, tc.content)
			if err != nil {
				t.Fatalf("loadColliders returned error: %v", err)
			}
			if len(records) != tc.want {
				t.Fatalf("loadColliders returned %d records, want %d", len(records), tc.want)
			}
		})
	}
}

func TestLoadCollidersInvalid(t *testing.T) {
	plane := `{"kind":"plane","normal":[0,1,0],"offset":0,"stiffness":1,"friction":0,"contact_radius":0}`
	sphere := `{"kind":"sphere","center":[0,0,0],"radius":1,"stiffness":1,"friction":0,"contact_radius":0}`

	tests := []struct {
		name    string
		content string
	}{
		{"empty", `[]`},
		{"plane friction null", `[{"kind":"plane","normal":[0,1,0],"offset":0,"stiffness":1,"friction":null}]`},
		{"plane contact_radius null", `[{"kind":"plane","normal":[0,1,0],"offset":0,"stiffness":1,"contact_radius":null}]`},
		{"plane radius null", `[{"kind":"plane","normal":[0,1,0],"offset":0,"stiffness":1,"radius":null}]`},
		{"box optional radius null", `[{"kind":"box","center":[0,0,0],"half_extents":[1,1,1],"radius":null,"stiffness":1}]`},
		{"plane normal null element", `[{"kind":"plane","normal":[0,null,0],"offset":0,"stiffness":1}]`},
		{"sphere center null element", `[{"kind":"sphere","center":[null,0,0],"radius":1,"stiffness":1}]`},
		{"box half_extents null element", `[{"kind":"box","center":[0,0,0],"half_extents":[1,null,1],"stiffness":1}]`},
		{"plane normal empty", `[{"kind":"plane","normal":[],"offset":0,"stiffness":1}]`},
		{"plane normal width 2", `[{"kind":"plane","normal":[0,1],"offset":0,"stiffness":1}]`},
		{"sphere center width 4", `[{"kind":"sphere","center":[1,2,3,4],"radius":1,"stiffness":1}]`},
		{"capsule p0 width 2", `[{"kind":"capsule","p0":[0,0],"p1":[0,1,0],"radius":1,"stiffness":1}]`},
		{"box half_extents width 2", `[{"kind":"box","center":[0,0,0],"half_extents":[1,1],"stiffness":1}]`},
		{"unknown kind", `[{"kind":"cone","center":[0,0,0],"radius":1,"stiffness":1}]`},
		{"missing kind", `[{"center":[0,0,0],"radius":1,"stiffness":1}]`},
		{"plane missing normal", `[{"kind":"plane","offset":0,"stiffness":1}]`},
		{"plane missing offset", `[{"kind":"plane","normal":[0,1,0],"stiffness":1}]`},
		{"plane missing stiffness", `[{"kind":"plane","normal":[0,1,0],"offset":0}]`},
		{"sphere missing center", `[{"kind":"sphere","radius":1,"stiffness":1}]`},
		{"capsule missing p1", `[{"kind":"capsule","p0":[0,0,0],"radius":1,"stiffness":1}]`},
		{"box missing half_extents", `[{"kind":"box","center":[0,0,0],"stiffness":1}]`},
		{"plane spurious center", `[{"kind":"plane","normal":[0,1,0],"offset":0,"stiffness":1,"center":[0,0,0]}]`},
		{"sphere spurious normal", `[{"kind":"sphere","center":[0,0,0],"radius":1,"stiffness":1,"normal":[0,1,0]}]`},
		{"capsule spurious offset", `[{"kind":"capsule","p0":[0,0,0],"p1":[0,1,0],"radius":1,"stiffness":1,"offset":0}]`},
		{"box spurious normal", `[{"kind":"box","center":[0,0,0],"half_extents":[1,1,1],"stiffness":1,"normal":[0,1,0]}]`},
		{"unknown field", `[{"kind":"sphere","center":[0,0,0],"radius":1,"stiffness":1,"bogus":1}]`},
		{"center string element", `[{"kind":"sphere","center":[0,"0",0],"radius":1,"stiffness":1}]`},
		{"negative stiffness", `[{"kind":"sphere","center":[0,0,0],"radius":1,"stiffness":-1}]`},
		{"negative friction", `[{"kind":"sphere","center":[0,0,0],"radius":1,"stiffness":1,"friction":-0.5}]`},
		{"negative contact_radius", `[{"kind":"capsule","p0":[0,0,0],"p1":[0,1,0],"radius":1,"stiffness":1,"contact_radius":-1}]`},
		{"sphere zero radius", `[{"kind":"sphere","center":[0,0,0],"radius":0,"stiffness":1}]`},
		{"capsule negative radius", `[{"kind":"capsule","p0":[0,0,0],"p1":[0,1,0],"radius":-1,"stiffness":1}]`},
		{"box negative radius", `[{"kind":"box","center":[0,0,0],"half_extents":[1,1,1],"radius":-0.5,"stiffness":1}]`},
		{"box negative half_extent", `[{"kind":"box","center":[0,0,0],"half_extents":[1,-1,1],"stiffness":1}]`},
		{"plane zero normal", `[{"kind":"plane","normal":[0,0,0],"offset":0,"stiffness":1}]`},
		{"plane tiny normal", `[{"kind":"plane","normal":[1e-20,0,0],"offset":0,"stiffness":1}]`},
		{"center out of float32 range", `[{"kind":"sphere","center":[1e39,0,0],"radius":1,"stiffness":1}]`},
		{"top level null", `null`},
		{"top level empty file", ``},
		{"top level object", `{}`},
		{"array null element", `[null]`},
		{"trailing object", `[` + plane + `]{}`},
		{"trailing garbage", `[` + sphere + `]garbage`},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			records, err := loadColliderContent(t, tc.content)
			if err == nil {
				t.Fatalf("loadColliders succeeded with %d records, want error", len(records))
			}
		})
	}
}

func TestLoadCollidersMissingFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "does-not-exist.json")
	if _, err := loadColliders(path); err == nil {
		t.Fatal("loadColliders succeeded for a missing file, want error")
	}
}

func TestLoadCollidersEmptyPath(t *testing.T) {
	records, err := loadColliders("")
	if err != nil {
		t.Fatalf("loadColliders with empty path returned error: %v", err)
	}
	if len(records) != 0 {
		t.Fatalf("loadColliders with empty path returned %d records, want 0", len(records))
	}
}
