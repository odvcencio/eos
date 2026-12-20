//go:build linux && (amd64 || arm64)

package museglimmer

import (
 "fmt"
 "sync"
)

type graphCaptureDriver interface {
 begin(stream uintptr) error
 end(stream uintptr) (uintptr,error)
 instantiate(graph uintptr) (uintptr,error)
 launch(exec,stream uintptr) error
 destroyGraph(graph uintptr) error
 destroyExec(exec uintptr) error
}
type cudaGraphCaptureDriver struct { d nvfp4Driver }
func (d cudaGraphCaptureDriver) begin(s uintptr) error { return cudaErr("cuStreamBeginCapture",d.d.beginCapture(s,cuStreamCaptureThread)) }
func (d cudaGraphCaptureDriver) end(s uintptr)(uintptr,error){ var g uintptr; e:=cudaErr("cuStreamEndCapture",d.d.endCapture(s,&g)); return g,e }
func (d cudaGraphCaptureDriver) instantiate(g uintptr)(uintptr,error){ var x uintptr; e:=cudaErr("cuGraphInstantiateWithFlags",d.d.graphInst(&x,g,0)); return x,e }
func (d cudaGraphCaptureDriver) launch(x,s uintptr)error{return cudaErr("cuGraphLaunch",d.d.graphLaunch(x,s))}
func (d cudaGraphCaptureDriver) destroyGraph(g uintptr)error{return cudaErr("cuGraphDestroy",d.d.graphDestroy(g))}
func (d cudaGraphCaptureDriver) destroyExec(x uintptr)error{return cudaErr("cuGraphExecDestroy",d.d.graphExecDest(x))}

type prefixGraphKey struct { batch int; greedy bool }
type prefixGraphEntry struct { exec uintptr; disabled bool }
type residentPrefixGraph struct { mu sync.Mutex; d graphCaptureDriver; entries map[prefixGraphKey]prefixGraphEntry; closed bool }
func newResidentPrefixGraph() *residentPrefixGraph { return &residentPrefixGraph{entries:make(map[prefixGraphKey]prefixGraphEntry)} }
func newResidentPrefixGraphWithDriver(d graphCaptureDriver) *residentPrefixGraph { return &residentPrefixGraph{d:d,entries:make(map[prefixGraphKey]prefixGraphEntry)} }
func newNVFP4PrefixGraph(d nvfp4Driver) *residentPrefixGraph {
	if !d.hasGraphs {
		return nil
	}
	return newResidentPrefixGraphWithDriver(cudaGraphCaptureDriver{d: d})
}
func (g *residentPrefixGraph) LaunchOrCapture(key prefixGraphKey, stream uintptr, captureFn func() error)(bool,error) {
 g.mu.Lock(); defer g.mu.Unlock(); if g.closed{return false,fmt.Errorf("prefix graph closed")}
 e,ok:=g.entries[key]; if ok { if e.disabled{return false,nil}; if err:=g.d.launch(e.exec,stream); err!=nil {return false,err}; return true,nil }
 g.entries[key]=prefixGraphEntry{disabled:true}
 if g.d==nil{return false,nil}
 if err:=g.d.begin(stream); err!=nil{return false,err}
 if err:=captureFn(); err!=nil { _,_=g.d.end(stream); return false,err }
 graph,err:=g.d.end(stream); if err!=nil{return false,err}
 exec,err:=g.d.instantiate(graph); _=g.d.destroyGraph(graph); if err!=nil{return false,err}
 if err:=g.d.launch(exec,stream); err!=nil { _=g.d.destroyExec(exec); return false,err }
 g.entries[key]=prefixGraphEntry{exec:exec}; return false,nil
}
func (g *residentPrefixGraph) Invalidate(){g.mu.Lock();defer g.mu.Unlock();g.clearLocked();g.entries=make(map[prefixGraphKey]prefixGraphEntry)}
func (g *residentPrefixGraph) Close(){g.mu.Lock();defer g.mu.Unlock();g.clearLocked();g.entries=make(map[prefixGraphKey]prefixGraphEntry);g.closed=true}
func (g *residentPrefixGraph) Count()int{g.mu.Lock();defer g.mu.Unlock();n:=0;for _,e:=range g.entries{if e.exec!=0{n++}};return n}
func (g *residentPrefixGraph) clearLocked(){if g.d!=nil {for _,e:=range g.entries{if e.exec!=0{_=g.d.destroyExec(e.exec)}}}}
