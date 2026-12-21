package qwen3tts

import (
	"encoding/json"
	"html/template"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

type auditionFileItem struct {
	Name       string  `json:"name"`
	Label      string  `json:"label"`
	Character  string  `json:"character,omitempty"`
	Language   string  `json:"language,omitempty"`
	Duration   float64 `json:"duration_s,omitempty"`
	LUFS       float64 `json:"lufs,omitempty"`
	RTF        float64 `json:"rtf,omitempty"`
	MedianF0Hz float64 `json:"median_f0_hz,omitempty"`
	SizeKB     int64   `json:"size_kb"`
}

var auditionPageTmpl = template.Must(template.New("audition").Parse(`<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Eos Qwen3-TTS Audition Server</title>
<style>
  body { background:#0f1115; color:#e6e9ef; font-family:system-ui,-apple-system,sans-serif; margin:0; padding:24px; }
  .wrap { max-width:960px; margin:0 auto; }
  h1 { margin:0 0 6px; font-size:22px; }
  p.sub { color:#9aa4b2; margin:0 0 20px; font-size:13px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(340px,1fr)); gap:14px; }
  .card { background:#181b22; border:1px solid #2b303c; border-radius:10px; padding:14px; display:flex; flex-direction:column; gap:8px; }
  .title { font-weight:600; font-size:14px; word-break:break-all; }
  .meta { color:#9aa4b2; font-size:12px; font-family:ui-monospace,monospace; display:flex; flex-wrap:wrap; gap:6px; }
  .pill { background:#0f1115; border:1px solid #2b303c; border-radius:4px; padding:2px 6px; }
  audio { width:100%; height:36px; }
  a { color:#7aa2f7; font-size:12px; text-decoration:none; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Eos Qwen3-TTS Audition Server</h1>
  <p class="sub">{{len .Items}} WAV samples served from <code>{{.Dir}}</code> with byte-range seeking.</p>
  <div class="grid">
  {{range .Items}}
    <div class="card">
      <div class="title">{{.Label}}</div>
      <div class="meta">
        {{if .Character}}<span class="pill">{{.Character}}</span>{{end}}
        {{if .Language}}<span class="pill">{{.Language}}</span>{{end}}
        {{if .Duration}}<span class="pill">{{printf "%.2fs" .Duration}}</span>{{end}}
        {{if .LUFS}}<span class="pill">{{printf "%.1f LUFS" .LUFS}}</span>{{end}}
        {{if .RTF}}<span class="pill">{{printf "RTF %.3f" .RTF}}</span>{{end}}
        {{if .MedianF0Hz}}<span class="pill">{{printf "F0 %.0f Hz" .MedianF0Hz}}</span>{{end}}
        <span class="pill">{{.SizeKB}} KB</span>
      </div>
      <audio controls preload="metadata" src="/audio/{{.Name}}"></audio>
      <a href="/audio/{{.Name}}" download="{{.Name}}">Download {{.Name}}</a>
    </div>
  {{end}}
  </div>
</div>
</body>
</html>`))

// AuditionHTTPHandler serves a lightweight browser audio player at GET / and
// range-seekable WAV files at GET /audio/<filename> from dir (strictly no path traversal).
func AuditionHTTPHandler(dir string) http.Handler {
	absDir, err := filepath.Abs(dir)
	if err != nil {
		absDir = dir
	}
	mux := http.NewServeMux()

	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"ok": true, "audition_dir": filepath.Base(absDir)})
	})

	mux.HandleFunc("GET /audio/{name}", func(w http.ResponseWriter, r *http.Request) {
		name := r.PathValue("name")
		if name == "" || strings.Contains(name, "/") || strings.Contains(name, "\\") || strings.Contains(name, "..") {
			http.Error(w, "invalid file name", http.StatusBadRequest)
			return
		}
		if !strings.EqualFold(filepath.Ext(name), ".wav") && !strings.EqualFold(filepath.Ext(name), ".mp3") {
			http.Error(w, "unsupported audio extension", http.StatusBadRequest)
			return
		}
		target := filepath.Join(absDir, filepath.Base(name))
		cleanTarget, err := filepath.Abs(target)
		if err != nil || filepath.Dir(cleanTarget) != absDir {
			http.Error(w, "forbidden", http.StatusForbidden)
			return
		}
		if strings.EqualFold(filepath.Ext(cleanTarget), ".wav") {
			w.Header().Set("Content-Type", "audio/wav")
		} else {
			w.Header().Set("Content-Type", "audio/mpeg")
		}
		http.ServeFile(w, r, cleanTarget)
	})

	mux.HandleFunc("GET /", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/" {
			http.NotFound(w, r)
			return
		}
		manifestMap := make(map[string]ManifestEntry)
		if raw, err := os.ReadFile(filepath.Join(absDir, "manifest.json")); err == nil {
			var m Manifest
			if json.Unmarshal(raw, &m) == nil {
				for _, e := range m.Entries {
					manifestMap[e.WAVPath] = e
				}
			}
		}
		entries, err := os.ReadDir(absDir)
		if err != nil {
			http.Error(w, "failed to read audition directory", http.StatusInternalServerError)
			return
		}
		var items []auditionFileItem
		for _, de := range entries {
			if de.IsDir() {
				continue
			}
			ext := strings.ToLower(filepath.Ext(de.Name()))
			if ext != ".wav" && ext != ".mp3" {
				continue
			}
			info, err := de.Info()
			if err != nil {
				continue
			}
			item := auditionFileItem{
				Name:   de.Name(),
				Label:  de.Name(),
				SizeKB: (info.Size() + 1023) / 1024,
			}
			if me, ok := manifestMap[de.Name()]; ok {
				item.Character = me.Character
				item.Language = me.Language
				item.Duration = me.DurationSeconds
				item.RTF = me.RTF
				if me.Audio != nil {
					item.LUFS = me.Audio.ApproxLUFS
					item.MedianF0Hz = me.Audio.MedianF0Hz
				}
			}
			items = append(items, item)
		}
		sort.Slice(items, func(i, j int) bool { return items[i].Name < items[j].Name })
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		_ = auditionPageTmpl.Execute(w, struct {
			Dir   string
			Items []auditionFileItem
		}{Dir: filepath.Base(absDir), Items: items})
	})

	return mux
}
