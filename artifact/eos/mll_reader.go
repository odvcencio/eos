package eos

import (
	"fmt"
	"io"
	"math"
	"sort"

	mll "m31labs.dev/mll"
)

type MLLSectionIndex struct {
	r        io.ReaderAt
	profile  mll.Profile
	sections map[[4]byte]sectionSpan
}
type sectionSpan struct {
	off    int64
	size   uint64
	digest mll.Digest
}

func OpenMLLSectionIndex(r io.ReaderAt, size int64) (*MLLSectionIndex, error) {
	if r == nil || size < mll.HeaderSize {
		return nil, fmt.Errorf("invalid MLL reader or size")
	}
	h := make([]byte, mll.HeaderSize)
	if _, err := r.ReadAt(h, 0); err != nil {
		return nil, fmt.Errorf("read MLL header: %w", err)
	}
	header, err := mll.ReadHeader(h)
	if err != nil {
		return nil, err
	}
	if header.Version != mll.V1_0 {
		return nil, fmt.Errorf("unsupported MLL version")
	}
	if header.TotalFileSize > uint64(size) || header.TotalFileSize < uint64(mll.HeaderSize) {
		return nil, fmt.Errorf("MLL file size is out of bounds")
	}
	dirSize := uint64(mll.DirectoryEntrySize) * uint64(header.SectionCount)
	if dirSize > uint64(size)-uint64(mll.HeaderSize) || uint64(mll.HeaderSize)+dirSize > header.TotalFileSize {
		return nil, fmt.Errorf("MLL directory is out of bounds")
	}
	dir := make([]byte, int(dirSize))
	if len(dir) > 0 {
		if _, err := r.ReadAt(dir, mll.HeaderSize); err != nil {
			return nil, fmt.Errorf("read MLL directory: %w", err)
		}
	}
	entries, err := mll.ReadDirectory(dir, header.SectionCount)
	if err != nil {
		return nil, err
	}
	idx := &MLLSectionIndex{r: r, profile: header.Profile, sections: make(map[[4]byte]sectionSpan, len(entries))}
	spans := make([]sectionSpan, 0, len(entries))
	for _, e := range entries {
		if e.Offset < uint64(mll.HeaderSize)+dirSize || e.Offset > header.TotalFileSize || e.Size > header.TotalFileSize-e.Offset || e.Offset > math.MaxInt64 {
			return nil, fmt.Errorf("MLL section %q is out of bounds", e.Tag)
		}
		if _, exists := idx.sections[e.Tag]; exists {
			return nil, fmt.Errorf("duplicate MLL section %q", e.Tag)
		}
		s := sectionSpan{off: int64(e.Offset), size: e.Size, digest: e.Digest}
		idx.sections[e.Tag] = s
		spans = append(spans, s)
	}
	sort.Slice(spans, func(a, b int) bool { return spans[a].off < spans[b].off })
	for n := 1; n < len(spans); n++ {
		if uint64(spans[n-1].off)+spans[n-1].size > uint64(spans[n].off) {
			return nil, fmt.Errorf("overlapping MLL sections")
		}
	}
	return idx, nil
}
func (i *MLLSectionIndex) HasSection(tag [4]byte) bool { _, ok := i.sections[tag]; return ok }
func (i *MLLSectionIndex) SectionTags() [][4]byte {
	out := make([][4]byte, 0, len(i.sections))
	for tag := range i.sections {
		out = append(out, tag)
	}
	sort.Slice(out, func(a, b int) bool { return string(out[a][:]) < string(out[b][:]) })
	return out
}
func (i *MLLSectionIndex) ReadSection(tag [4]byte) ([]byte, error) {
	s, ok := i.sections[tag]
	if !ok {
		return nil, fmt.Errorf("section %q not found", tag)
	}
	if s.size > uint64(maxInt()) {
		return nil, fmt.Errorf("section too large")
	}
	b := make([]byte, int(s.size))
	if len(b) == 0 {
		return b, nil
	}
	n, err := i.r.ReadAt(b, s.off)
	if err != nil {
		return nil, err
	}
	if n != len(b) {
		return nil, io.ErrUnexpectedEOF
	}
	return b, nil
}

// ReadVerifiedSection reads one section and checks it against the BLAKE3
// digest in the MLL directory, the same check DecodeMLL makes, without
// reading the other sections.
func (i *MLLSectionIndex) ReadVerifiedSection(tag [4]byte) ([]byte, error) {
	body, err := i.ReadSection(tag)
	if err != nil {
		return nil, err
	}
	digestInput := body
	if tag == mll.TagHEAD && (i.profile == mll.ProfileSealed || i.profile == mll.ProfileWeightsOnly) {
		head, err := mll.ReadHeadSection(body)
		if err != nil {
			return nil, fmt.Errorf("parse MLL HEAD for digest verification: %w", err)
		}
		digestInput = head.DigestBody(i.profile)
	}
	if mll.HashBytes(digestInput) != i.sections[tag].digest {
		return nil, fmt.Errorf("MLL section %q digest mismatch", tag)
	}
	return body, nil
}
func maxInt() int { return int(^uint(0) >> 1) }
