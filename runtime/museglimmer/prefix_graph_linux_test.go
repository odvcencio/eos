//go:build linux && (amd64 || arm64)

package museglimmer

import (
 "errors"
 "testing"
)
type fakeGraphDriver struct { calls map[string]int; fail string; next uintptr }
func (d *fakeGraphDriver) call(s string)error{d.calls[s]++;if d.fail==s{return errors.New(s)};return nil}
func(d *fakeGraphDriver)begin(uintptr)error{return d.call("begin")}
func(d *fakeGraphDriver)end(uintptr)(uintptr,error){if e:=d.call("end");e!=nil{return 0,e};d.next++;return d.next,nil}
func(d *fakeGraphDriver)instantiate(uintptr)(uintptr,error){if e:=d.call("instantiate");e!=nil{return 0,e};d.next++;return d.next,nil}
func(d *fakeGraphDriver)launch(uintptr,uintptr)error{return d.call("launch")}
func(d *fakeGraphDriver)destroyGraph(uintptr)error{return d.call("destroyGraph")}
func(d *fakeGraphDriver)destroyExec(uintptr)error{return d.call("destroyExec")}
func TestPrefixGraph(t *testing.T){
 d:=&fakeGraphDriver{calls:map[string]int{}};g:=newResidentPrefixGraphWithDriver(d);k:=prefixGraphKey{1,true}; captures:=0
 used,err:=g.LaunchOrCapture(k,1,func()error{captures++;return nil});if err!=nil||used||captures!=1{t.Fatal(used,err,captures)}
 used,err=g.LaunchOrCapture(k,1,func()error{captures++;return nil});if err!=nil||!used||captures!=1{t.Fatal(used,err,captures)}
 _,_=g.LaunchOrCapture(prefixGraphKey{2,true},1,func()error{return nil});_,_=g.LaunchOrCapture(prefixGraphKey{1,false},1,func()error{return nil});if g.Count()!=3{t.Fatal(g.Count())}
 g.Invalidate();if g.Count()!=0||d.calls["destroyExec"]!=3{t.Fatal(g.Count(),d.calls)}
 _,_=g.LaunchOrCapture(k,1,func()error{return nil});g.Close();if g.Count()!=0{t.Fatal(g.Count())}
}
func TestPrefixGraphFailureDisablesKey(t *testing.T){
 d:=&fakeGraphDriver{calls:map[string]int{},fail:"instantiate"};g:=newResidentPrefixGraphWithDriver(d);k:=prefixGraphKey{1,true};n:=0
 if _,e:=g.LaunchOrCapture(k,1,func()error{n++;return nil});e==nil{t.Fatal("expected failure")}
 if _,e:=g.LaunchOrCapture(k,1,func()error{n++;return nil});e!=nil{t.Fatal(e)}
 if n!=1||d.calls["begin"]!=1{t.Fatal(n,d.calls)}
}
