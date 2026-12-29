package moecheckpoint

import (
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"

	eos "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
)

type RecurrentPrepareOptions struct {
	NGramOnDisk   bool
	NGramFormat   string // "bf16" (default) or "q4" (asymmetric group-64, 3.56x smaller)
	DenseOnly     bool
	StreamRanges  bool
	Progress      func(string)
	ExpertFormats []backend.ExpertPacking
}

type recurrentExpertBank struct {
	path       string
	rows, cols int
	packing    backend.ExpertPacking
}

func (s *RecurrentSource) bank(layer int, down bool) recurrentExpertBank {
	return s.packedBank(layer, down, backend.ExpertQ4)
}

func (s *RecurrentSource) packedBank(layer int, down bool, packing backend.ExpertPacking) recurrentExpertBank {
	suffix := "q4g64"
	if packing == backend.ExpertTQ3 {
		suffix = "tq3g128-v1"
	}
	if down {
		return recurrentExpertBank{filepath.Join(s.Dir, fmt.Sprintf("layer-%02d-down.%s", layer, suffix)), s.Config.HiddenSize, s.Config.ExpertWidth, packing}
	}
	return recurrentExpertBank{filepath.Join(s.Dir, fmt.Sprintf("layer-%02d-gate-up.%s", layer, suffix)), 2 * s.Config.ExpertWidth, s.Config.HiddenSize, packing}
}

type prepareTensor struct {
	recurrentTensorSpan
	banks       []recurrentExpertBank
	packNGramQ4 bool
}

// RecurrentPreparePlan accounts for the additional files and peak staging needed by a
// preparation. Header and tokenizer metadata are fetched while planning.
type RecurrentPreparePlan struct {
	DownloadBytes    int64 `json:"download_bytes"`
	RetainedBytes    int64 `json:"retained_bytes"`
	PeakStagingBytes int64 `json:"peak_staging_bytes"`
	RemainingRanges  int   `json:"remaining_ranges"`
}

func (s *RecurrentSource) PlanPrepare(opts RecurrentPrepareOptions) (RecurrentPreparePlan, error) {
	pending, err := s.pendingPrepare(opts)
	if err != nil {
		return RecurrentPreparePlan{}, err
	}
	var plan RecurrentPreparePlan
	for len(pending) != 0 {
		count, end := prepareRangeEnd(pending)
		span := end - pending[0].offset
		plan.DownloadBytes += span
		plan.RemainingRanges++
		if (count > 1 || len(pending[0].banks) != 0 || pending[0].packNGramQ4) && !canStreamRange(opts, pending[:count]) {
			plan.PeakStagingBytes = max(plan.PeakStagingBytes, span)
		}
		for _, tensor := range pending[:count] {
			if len(tensor.banks) == 0 {
				if tensor.packNGramQ4 {
					plan.RetainedBytes += q4ShardBytes(tensor.recurrentTensorSpan)
				} else {
					plan.RetainedBytes += tensor.size
				}
			}
			for _, bank := range tensor.banks {
				plan.RetainedBytes += int64(s.Config.NumExperts) * int64(bank.packing.MatrixBytes(bank.rows, bank.cols))
			}
		}
		pending = pending[count:]
	}
	return plan, nil
}

func (s *RecurrentSource) pendingPrepare(opts RecurrentPrepareOptions) ([]prepareTensor, error) {
	ngramFormat, err := ParseNGramFormat(opts.NGramFormat)
	if err != nil {
		return nil, err
	}
	if _, err := s.Tokenizer(); err != nil {
		return nil, err
	}
	prefix := s.TensorPrefix()
	byName := make(map[string][]recurrentExpertBank, len(s.index.WeightMap))
	for name := range s.index.WeightMap {
		if name != "lm_head.weight" && prefix != "" && !strings.HasPrefix(name, prefix) {
			continue
		}
		if strings.Contains(name, ".mlp.experts.") || (!opts.NGramOnDisk && isNGramTensor(name)) {
			continue
		}
		byName[name] = nil
	}
	if !opts.DenseOnly {
		formats := opts.ExpertFormats
		if len(formats) == 0 {
			formats = []backend.ExpertPacking{backend.ExpertQ4}
		}
		for _, format := range formats {
			if _, err := backend.ParseExpertPacking(string(format)); err != nil {
				return nil, err
			}
		}
		for layer := range s.Config.NumLayers {
			expertPrefix := fmt.Sprintf("%slayers.%d.mlp.experts.", prefix, layer)
			for _, format := range formats {
				for _, name := range []string{"gate_up_proj", "down_proj"} {
					byName[expertPrefix+name] = append(byName[expertPrefix+name], s.packedBank(layer, name == "down_proj", format))
				}
			}
		}
	}
	return s.preparationTensors(byName, ngramFormat)
}

func (s *RecurrentSource) preparationTensors(byName map[string][]recurrentExpertBank, ngramFormat string) ([]prepareTensor, error) {
	var names []string
	for name := range byName {
		names = append(names, name)
	}
	slices.Sort(names)
	var pending []prepareTensor
	for _, name := range names {
		t, err := s.span(name)
		if err != nil {
			return nil, err
		}
		banks := byName[name]
		var needed []recurrentExpertBank
		var packQ4 bool
		if len(banks) > 0 {
			for _, bank := range banks {
				shape := []int64{int64(s.Config.NumExperts), int64(bank.rows), int64(bank.cols)}
				if !slices.Equal(t.shape, shape) || bank.cols%bank.packing.GroupSize() != 0 {
					return nil, fmt.Errorf("expert bank %s has incompatible shape %v, want %v for %s", name, t.shape, shape, bank.packing)
				}
				if !recurrentSameSize(bank.path, int64(s.Config.NumExperts)*int64(bank.packing.MatrixBytes(bank.rows, bank.cols))) {
					needed = append(needed, bank)
				}
			}
			if len(needed) == 0 {
				continue
			}
		} else if isNGramTensor(t.name) && ngramFormat == NGramFormatQ4 {
			if !canQ4NGramSpan(t) {
				return nil, fmt.Errorf("n-gram shard %s (%s %v) is incompatible with q4 format", t.name, t.dtype, t.shape)
			}
			if recurrentSameSize(s.tensorQ4Path(t.name), q4ShardBytes(t)) || recurrentSameSize(s.tensorPath(t.name), t.size) {
				continue
			}
			packQ4 = true
		} else if recurrentSameSize(s.tensorPath(t.name), t.size) {
			continue
		}
		pending = append(pending, prepareTensor{recurrentTensorSpan: t, banks: needed, packNGramQ4: packQ4})
	}
	slices.SortFunc(pending, func(a, b prepareTensor) int {
		if shard := strings.Compare(a.shard, b.shard); shard != 0 {
			return shard
		}
		if a.offset < b.offset {
			return -1
		}
		if a.offset > b.offset {
			return 1
		}
		return 0
	})
	return pending, nil
}

func (s *RecurrentSource) Prepare(opts RecurrentPrepareOptions) error {
	pending, err := s.pendingPrepare(opts)
	if err != nil {
		return err
	}
	return s.prepareTensors(opts, pending)
}

func (s *RecurrentSource) prepareTensors(opts RecurrentPrepareOptions, pending []prepareTensor) error {
	for len(pending) > 0 {
		first := pending[0]
		count, end := prepareRangeEnd(pending)
		if opts.Progress != nil {
			opts.Progress(fmt.Sprintf("preparing %s from %s (%d tensors, %.2f GB)", first.name, first.shard, count, float64(end-first.offset)/1e9))
		}
		var err error
		if canStreamRange(opts, pending[:count]) {
			err = s.retry(s.contextOr(), func() error { return s.streamPrepareRange(pending[:count], end) })
		} else {
			err = s.prepareRange(pending[:count], end)
		}
		if err != nil {
			return err
		}
		pending = pending[count:]
	}
	return nil
}

func canStreamRange(opts RecurrentPrepareOptions, tensors []prepareTensor) bool {
	if !opts.StreamRanges {
		return false
	}
	for _, tensor := range tensors {
		if len(tensor.banks) > 1 {
			return false
		}
	}
	return true
}

func prepareRangeEnd(pending []prepareTensor) (int, int64) {
	const maxGapBytes = 256 << 10
	const maxStagedRangeBytes = 1 << 30
	first := pending[0]
	end := first.offset + first.size
	count := 1
	for count < len(pending) {
		next := pending[count]
		if next.shard != first.shard || next.offset-end > maxGapBytes || next.offset+next.size-first.offset > maxStagedRangeBytes {
			break
		}
		end = max(end, next.offset+next.size)
		count++
	}
	return count, end
}

func (s *RecurrentSource) prepareRange(tensors []prepareTensor, end int64) error {
	first := tensors[0]
	if len(tensors) == 1 && len(first.banks) == 0 && !first.packNGramQ4 {
		return s.fetch(first.shard, s.tensorPath(first.name), first.offset, first.size, first.size)
	}
	staged := filepath.Join(s.Dir, fmt.Sprintf("source-%s.%d-%d.part", first.shard, first.offset, end))
	if err := s.fetch(first.shard, staged, first.offset, end-first.offset, end-first.offset); err != nil {
		return err
	}
	file, err := os.Open(staged)
	if err != nil {
		return err
	}
	defer file.Close()
	for _, t := range tensors {
		if err := s.contextOr().Err(); err != nil {
			return err
		}
		if len(t.banks) > 0 {
			for _, bank := range t.banks {
				region := io.NewSectionReader(file, t.offset-first.offset, t.size)
				if err := s.packBank(t, bank, region); err != nil {
					return fmt.Errorf("pack %s as %s: %w", t.name, bank.packing, err)
				}
			}
			continue
		}
		if t.packNGramQ4 {
			region := io.NewSectionReader(file, t.offset-first.offset, t.size)
			if err := packBF16ReaderToQ4(s.contextOr(), s.tensorQ4Path(t.name), region, t.shape[0], t.shape[1]); err != nil {
				return fmt.Errorf("pack %s as q4: %w", t.name, err)
			}
			continue
		}
		if err := recurrentWriteAtomic(s.tensorPath(t.name), func(out *os.File) error {
			_, err := io.CopyN(out, io.NewSectionReader(file, t.offset-first.offset, t.size), t.size)
			return err
		}); err != nil {
			return err
		}
	}
	return os.Remove(staged)
}

func (s *RecurrentSource) streamPrepareRange(tensors []prepareTensor, end int64) error {
	first := tensors[0]
	size := end - first.offset
	resp, err := s.openDownload(s.contextOr(), first.shard, first.offset, size)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	stream := &io.LimitedReader{R: resp.Body, N: size}
	defer func() { s.received.Add(size - stream.N) }()
	for _, t := range tensors {
		if err := s.contextOr().Err(); err != nil {
			return err
		}
		gap := t.offset - (end - stream.N)
		if gap < 0 {
			return fmt.Errorf("overlapping tensors in %s", first.shard)
		}
		if _, err := io.CopyN(io.Discard, stream, gap); err != nil {
			return err
		}
		if len(t.banks) == 0 {
			if t.packNGramQ4 {
				if recurrentSameSize(s.tensorQ4Path(t.name), q4ShardBytes(t.recurrentTensorSpan)) {
					_, err = io.CopyN(io.Discard, stream, t.size)
				} else {
					err = packBF16ReaderToQ4(s.contextOr(), s.tensorQ4Path(t.name), io.LimitReader(stream, t.size), t.shape[0], t.shape[1])
				}
			} else if recurrentSameSize(s.tensorPath(t.name), t.size) {
				_, err = io.CopyN(io.Discard, stream, t.size)
			} else {
				err = recurrentWriteAtomic(s.tensorPath(t.name), func(out *os.File) error {
					_, copyErr := io.CopyN(out, stream, t.size)
					return copyErr
				})
			}
		} else {
			bank := t.banks[0]
			if recurrentSameSize(bank.path, int64(s.Config.NumExperts)*int64(bank.packing.MatrixBytes(bank.rows, bank.cols))) {
				_, err = io.CopyN(io.Discard, stream, t.size)
			} else {
				err = s.packBank(t, bank, io.LimitReader(stream, t.size))
			}
		}
		if err != nil {
			return fmt.Errorf("stream %s: %w", t.name, err)
		}
	}
	return nil
}

func (s *RecurrentSource) packBank(t prepareTensor, b recurrentExpertBank, in io.Reader) error {
	if s.Config.NumExperts <= 0 || t.size%int64(s.Config.NumExperts) != 0 {
		return fmt.Errorf("invalid fused expert byte length %d", t.size)
	}
	return recurrentWriteAtomic(b.path, func(out *os.File) error {
		stride := t.size / int64(s.Config.NumExperts)
		workers := min(6, runtime.GOMAXPROCS(0), s.Config.NumExperts)
		for first := 0; first < s.Config.NumExperts; first += workers {
			if err := s.contextOr().Err(); err != nil {
				return err
			}
			count := min(workers, s.Config.NumExperts-first)
			pages, errs := make([][]byte, count), make([]error, count)
			raws := make([][]byte, count)
			for i := range raws {
				raws[i] = make([]byte, stride)
				if _, err := io.ReadFull(in, raws[i]); err != nil {
					return err
				}
			}
			var wg sync.WaitGroup
			for i := range count {
				wg.Go(func() {
					data := eos.SafeTensorData{Name: t.name, DType: t.dtype, Shape: t.shape[1:], Bytes: raws[i]}
					pages[i], errs[i] = eos.PackRecurrentMoEExpertWeights(data, b.rows, b.cols, b.packing)
				})
			}
			wg.Wait()
			for i, page := range pages {
				if errs[i] != nil {
					return errs[i]
				}
				if _, err := out.Write(page); err != nil {
					return err
				}
			}
		}
		return nil
	})
}

// LoadPackedExperts puts the entire packed expert bank in host process memory.
// The returned reader only provides a view of the requested expert pages.
func (s *RecurrentSource) LoadPackedExperts() (eos.RecurrentMoEPackedExpertReader, int64, error) {
	return s.loadExpertPages(backend.ExpertQ4)
}

// ExpertPages opens a prepared bank for host execution or GPU paging.
func (s *RecurrentSource) ExpertPages(packing backend.ExpertPacking, inMemory bool) (eos.RecurrentMoEPackedExpertReader, int64, error) {
	if _, err := backend.ParseExpertPacking(string(packing)); err != nil {
		return nil, 0, err
	}
	if inMemory {
		return s.loadExpertPages(packing)
	}
	return s.openExpertPages(packing)
}

func (s *RecurrentSource) loadExpertPages(packing backend.ExpertPacking) (eos.RecurrentMoEPackedExpertReader, int64, error) {
	type pages struct{ gateUp, down []byte }
	gateBytes, downBytes, total, err := s.expertLayout(packing)
	if err != nil {
		return nil, 0, err
	}
	host := make([]pages, s.Config.NumLayers)
	for layer := range host {
		var err error
		host[layer].gateUp, err = os.ReadFile(s.packedBank(layer, false, packing).path)
		if err != nil {
			return nil, 0, err
		}
		host[layer].down, err = os.ReadFile(s.packedBank(layer, true, packing).path)
		if err != nil {
			return nil, 0, err
		}
		if len(host[layer].gateUp) != s.Config.NumExperts*gateBytes || len(host[layer].down) != s.Config.NumExperts*downBytes {
			return nil, 0, fmt.Errorf("packed expert bank changed while reading layer %d", layer)
		}
	}
	read := func(layer, id int) (backend.Q4ExpertPage, error) {
		if layer < 0 || layer >= len(host) || id < 0 || id >= s.Config.NumExperts {
			return backend.Q4ExpertPage{}, fmt.Errorf("invalid RecurrentMoE expert %d in layer %d", id, layer)
		}
		return backend.Q4ExpertPage{
			GateUp: host[layer].gateUp[id*gateBytes : (id+1)*gateBytes],
			Down:   host[layer].down[id*downBytes : (id+1)*downBytes],
		}, nil
	}
	return read, total, nil
}

// OpenPackedExpertsOnDisk reads selected pages from the complete prepared bank.
// The OS can cache those pages without reserving the full bank in process RAM.
func (s *RecurrentSource) OpenPackedExpertsOnDisk() (eos.RecurrentMoEPackedExpertReader, int64, error) {
	return s.openExpertPages(backend.ExpertQ4)
}

func (s *RecurrentSource) openExpertPages(packing backend.ExpertPacking) (eos.RecurrentMoEPackedExpertReader, int64, error) {
	gateBytes, downBytes, total, err := s.expertLayout(packing)
	if err != nil {
		return nil, 0, err
	}
	read := func(layer, id int) (backend.Q4ExpertPage, error) {
		if layer < 0 || layer >= s.Config.NumLayers || id < 0 || id >= s.Config.NumExperts {
			return backend.Q4ExpertPage{}, fmt.Errorf("invalid RecurrentMoE expert %d in layer %d", id, layer)
		}
		page := backend.Q4ExpertPage{GateUp: make([]byte, gateBytes), Down: make([]byte, downBytes)}
		if err := s.readExpertInto(packing, layer, id, page.GateUp, page.Down); err != nil {
			return backend.Q4ExpertPage{}, err
		}
		return page, nil
	}
	return read, total, nil
}

// ReadQ4ExpertInto reads one prepared Q4 expert directly into caller-owned
// staging buffers. Concurrent reads must use disjoint buffers. Discard both
// buffers on error because either matrix may have been partially read.
func (s *RecurrentSource) ReadQ4ExpertInto(layer, id int, gateUp, down []byte) error {
	if layer < 0 || layer >= s.Config.NumLayers || id < 0 || id >= s.Config.NumExperts {
		return fmt.Errorf("invalid RecurrentMoE expert %d in layer %d", id, layer)
	}
	gateBytes, downBytes, err := s.expertPageSizes(backend.ExpertQ4)
	if err != nil {
		return err
	}
	if len(gateUp) != gateBytes || len(down) != downBytes {
		return fmt.Errorf("Q4 expert buffers have %d and %d bytes, want %d and %d", len(gateUp), len(down), gateBytes, downBytes)
	}
	return s.readExpertInto(backend.ExpertQ4, layer, id, gateUp, down)
}

func (s *RecurrentSource) readExpertInto(packing backend.ExpertPacking, layer, id int, gateUp, down []byte) error {
	if err := recurrentReadExpertPage(s.packedBank(layer, false, packing).path, id, gateUp); err != nil {
		return err
	}
	return recurrentReadExpertPage(s.packedBank(layer, true, packing).path, id, down)
}

// Size one expert without scanning or opening every bank on each miss.
func (s *RecurrentSource) expertPageSizes(packing backend.ExpertPacking) (gateBytes, downBytes int, err error) {
	cfg := &s.Config
	if cfg.NumLayers <= 0 || cfg.NumExperts <= 0 || cfg.HiddenSize <= 0 || cfg.ExpertWidth <= 0 ||
		cfg.HiddenSize%packing.GroupSize() != 0 || cfg.ExpertWidth%packing.GroupSize() != 0 ||
		cfg.ExpertWidth > math.MaxInt/2/cfg.HiddenSize {
		return 0, 0, fmt.Errorf("invalid packed RecurrentMoE expert dimensions")
	}
	gateBytes = packing.MatrixBytes(2*cfg.ExpertWidth, cfg.HiddenSize)
	downBytes = packing.MatrixBytes(cfg.HiddenSize, cfg.ExpertWidth)
	if int64(cfg.NumExperts) > math.MaxInt64/int64(cfg.NumLayers)/int64(gateBytes+downBytes) {
		return 0, 0, fmt.Errorf("packed RecurrentMoE expert byte count overflows int64")
	}
	return gateBytes, downBytes, nil
}

func (s *RecurrentSource) expertLayout(packing backend.ExpertPacking) (gateBytes, downBytes int, total int64, err error) {
	gateBytes, downBytes, err = s.expertPageSizes(packing)
	if err != nil {
		return 0, 0, 0, err
	}
	cfg := &s.Config
	for layer := range cfg.NumLayers {
		if !recurrentSameSize(s.packedBank(layer, false, packing).path, int64(cfg.NumExperts)*int64(gateBytes)) ||
			!recurrentSameSize(s.packedBank(layer, true, packing).path, int64(cfg.NumExperts)*int64(downBytes)) {
			return 0, 0, 0, fmt.Errorf("incomplete %s expert bank at layer %d, run prepare first", packing, layer)
		}
	}
	total = int64(cfg.NumLayers) * int64(cfg.NumExperts) * int64(gateBytes+downBytes)
	return gateBytes, downBytes, total, nil
}

// ExpertBanks validates the entire bank and returns a reader for uploads.
func (s *RecurrentSource) ExpertBanks(packing backend.ExpertPacking) (backend.ExpertBankReader, int64, error) {
	if _, err := backend.ParseExpertPacking(string(packing)); err != nil {
		return nil, 0, err
	}
	_, _, total, err := s.expertLayout(packing)
	if err != nil {
		return nil, 0, err
	}
	return func(layer int, down bool) ([]byte, error) {
		if layer < 0 || layer >= s.Config.NumLayers {
			return nil, fmt.Errorf("invalid expert bank layer %d", layer)
		}
		return readFileNoCache(s.packedBank(layer, down, packing).path)
	}, total, nil
}

// Cap concurrent opens on the per-page fallback so an 8-reader mapped window
// does not double simultaneous descriptor usage compared with the 4-reader path.
const maxConcurrentFallbackOpens = 4

var expertPageOpenSem = make(chan struct{}, maxConcurrentFallbackOpens)

func recurrentReadExpertPage(path string, id int, page []byte) error {
	return readExpertPageWithOpen(path, id, page, os.Open)
}

func readExpertPageWithOpen(path string, id int, page []byte, open func(string) (*os.File, error)) error {
	expertPageOpenSem <- struct{}{}
	defer func() { <-expertPageOpenSem }()
	file, err := open(path)
	if err != nil {
		return err
	}
	defer file.Close()
	return readExpertFileAt(file, id, page)
}

func readExpertFileAt(file *os.File, id int, page []byte) error {
	if _, err := file.ReadAt(page, int64(id)*int64(len(page))); err != nil {
		return fmt.Errorf("read packed expert from %s: %w", filepath.Base(file.Name()), err)
	}
	return nil
}

// PackSelected fetches and packs one expert for the checkpoint diagnostic.
// The prepared bank modes avoid fetching or repacking any experts during generation.
func (s *RecurrentSource) PackSelected(layer, id int) (backend.Q4ExpertPage, error) {
	prefix := fmt.Sprintf("%slayers.%d.mlp.experts.", s.TensorPrefix(), layer)
	index := int64(id)
	gateUp, err := s.Read(prefix+"gate_up_proj", &index)
	if err != nil {
		return backend.Q4ExpertPage{}, err
	}
	down, err := s.Read(prefix+"down_proj", &index)
	if err != nil {
		return backend.Q4ExpertPage{}, err
	}
	gu, err := eos.PackRecurrentMoEExpertMatrix(gateUp, s.Config.ExpertWidth*2, s.Config.HiddenSize)
	if err != nil {
		return backend.Q4ExpertPage{}, err
	}
	d, err := eos.PackRecurrentMoEExpertMatrix(down, s.Config.HiddenSize, s.Config.ExpertWidth)
	return backend.Q4ExpertPage{GateUp: gu, Down: d}, err
}
