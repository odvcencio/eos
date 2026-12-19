package main

import "strings"

const (
	glimmerStart   = 200022
	glimmerMessage = 200023
)

// Direct chat starts inside an assistant-to-user message. A message boundary
// ends the answer, even if the model would go on to address another recipient.
var directStops = []int{glimmerEOS, glimmerEOT, glimmerEOM, glimmerStart, glimmerMessage}

// With reasoning enabled, the prompt ends just after "assistant". Only
// publish body tokens after a complete header addressed to the user. Keep
// this decision identical for buffered responses and streaming callbacks.
type chatReply struct {
	raw, routed, visible bool
	inHeader             bool
	prefix               string
	header               []int32
	decode               func([]int32) string
}

func newChatReply(chat bool, effort string, decode func([]int32) string) chatReply {
	_, routed := reasoningStrength(effort)
	routed = chat && routed
	return chatReply{raw: !chat, routed: routed, visible: !routed, inHeader: routed, prefix: "assistant", decode: decode}
}

func (r chatReply) stops() []int {
	if r.routed || r.raw {
		return glimmerStopIDs
	}
	return directStops
}

func (r *chatReply) accept(id int) bool {
	if id == glimmerEOS || id == glimmerEOT {
		r.visible, r.inHeader = false, false
		return false
	}
	if r.raw {
		return r.visible
	}
	switch id {
	case glimmerStart:
		r.visible, r.inHeader = false, r.routed
		r.prefix, r.header = "", nil
	case glimmerEOM:
		r.visible, r.inHeader = false, false
	case glimmerMessage:
		r.visible = r.inHeader && strings.TrimSpace(r.prefix+r.decode(r.header)) == "assistant to=user"
		r.inHeader = false
	default:
		if r.inHeader {
			if len(r.header) >= 32 {
				r.inHeader = false
			} else {
				r.header = append(r.header, int32(id))
			}
		}
		return r.visible
	}
	return false
}

func (r chatReply) content(ids []int) []int32 {
	var out []int32
	for _, id := range ids {
		if r.accept(id) {
			out = append(out, int32(id))
		}
	}
	return out
}

// Mirror the checkpoint template's escaping of caller-supplied content.
var chatEscape = strings.NewReplacer("<|", "< |", "<image>", "< image>", "<video>", "< video>")
var roleEscape = strings.NewReplacer("\r", " ", "\n", " ")
