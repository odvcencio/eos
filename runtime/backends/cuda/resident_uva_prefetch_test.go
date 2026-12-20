package cuda

import (
	"errors"
	"fmt"
	"reflect"
	"testing"
)

func TestAutoHotExpertMiB(t *testing.T) {
	if got := autoHotExpertMiB(384<<20, 1<<30); got != 0 { t.Fatalf("headroom boundary: %d", got) }
	if got := autoHotExpertMiB(2<<30, 0); got != 0 { t.Fatalf("zero UVA: %d", got) }
	if got := autoHotExpertMiB((384<<20)+(64<<20), 1<<30); got != 64 { t.Fatalf("available cap: %d", got) }
	if got := autoHotExpertMiB(2<<30, (17<<20)+(mibBytes-1)); got != 17 { t.Fatalf("UVA cap: %d", got) }
}

func TestZipfianHotTracker(t *testing.T) {
	tracker := newZipfianHotTracker(1, 8, .8)
	for i := 0; i < 100; i++ { tracker.Record(0, []int{0, 0, 0, 1, 1, 2}) }
	if got := tracker.TopK(0, 1); !reflect.DeepEqual(got, []int{0}) { t.Fatalf("top: %v", got) }
	if rate := tracker.HitRate(0, 2); rate < .8 { t.Fatalf("hot-set hit rate %.3f", rate) }
	for i := 0; i < 30; i++ { tracker.DecayAll(); tracker.Record(0, []int{7, 7, 7, 6, 6}) }
	if got := tracker.TopK(0, 1); got[0] != 7 { t.Fatalf("did not adapt to new hot set: %v", got) }
	tracker = newZipfianHotTracker(1, 4, 1)
	tracker.Record(0, []int{3, 1, 2, 0})
	if got := tracker.TopK(0, 4); !reflect.DeepEqual(got, []int{0,1,2,3}) { t.Fatalf("tie order: %v", got) }
}

type fakeUVADriver struct { events []string; copying, computing [2]bool; fail string }
func (f *fakeUVADriver) add(s string) error { f.events=append(f.events,s); if f.fail == s { return errors.New("injected failure") }; return nil }
func (f *fakeUVADriver) EnqueueHtoD(slot, layer int) error {
	s:=fmt.Sprintf("copy:%d:%d",slot,layer); if f.copying[slot] || f.computing[slot] { return fmt.Errorf("slot %d reused before completion",slot) }
	if err:=f.add(s); err!=nil{return err}; f.copying[slot]=true; return nil
}
func (f *fakeUVADriver) WaitCopy(slot int) error { if !f.copying[slot] { return fmt.Errorf("no copy in slot %d",slot) }; if err:=f.add(fmt.Sprintf("waitcopy:%d",slot));err!=nil{return err}; f.copying[slot]=false; return nil }
func (f *fakeUVADriver) MarkComputeDone(slot int) error { if err:=f.add(fmt.Sprintf("compute:%d",slot));err!=nil{return err}; f.computing[slot]=true; return nil }
func (f *fakeUVADriver) WaitCompute(slot int) error { if f.computing[slot] { if err:=f.add(fmt.Sprintf("waitcompute:%d",slot));err!=nil{return err}; f.computing[slot]=false }; return nil }

func TestUVAPrefetchQueueDoubleBufferOrdering(t *testing.T) {
	d:=&fakeUVADriver{}; q:=newUVAPrefetchQueue(d); layers:=[]int{0,1,2,3,4,5,6,7}
	var consumed []string
	if err:=q.PrefetchPass(layers,func(slot,layer int)error{ consumed=append(consumed,fmt.Sprintf("%d:%d",slot,layer)); return nil });err!=nil{t.Fatal(err)}
	want := []string{"copy:0:0", "waitcopy:0", "copy:1:1", "compute:0", "waitcopy:1", "waitcompute:0", "copy:0:2", "compute:1", "waitcopy:0", "waitcompute:1", "copy:1:3", "compute:0", "waitcopy:1", "waitcompute:0", "copy:0:4", "compute:1", "waitcopy:0", "waitcompute:1", "copy:1:5", "compute:0", "waitcopy:1", "waitcompute:0", "copy:0:6", "compute:1", "waitcopy:0", "waitcompute:1", "copy:1:7", "compute:0", "waitcopy:1", "compute:1"}
	if !reflect.DeepEqual(d.events,want) { t.Fatalf("events:\n%v\nwant:\n%v",d.events,want) }
	wantConsumed:=[]string{"0:0","1:1","0:2","1:3","0:4","1:5","0:6","1:7"}; if !reflect.DeepEqual(consumed,wantConsumed){t.Fatalf("consumed %v",consumed)}
}

func TestUVAPrefetchQueueErrors(t *testing.T) {
	for _, fail := range []string{"copy:0:0","waitcopy:0","copy:1:1","compute:0"} {
		d:=&fakeUVADriver{fail:fail}; err:=newUVAPrefetchQueue(d).PrefetchPass([]int{0,1},func(int,int)error{return nil}); if err==nil {t.Errorf("failure %q was lost",fail)}
	}
	want:=errors.New("consume failed"); d:=&fakeUVADriver{}; if err:=newUVAPrefetchQueue(d).PrefetchPass([]int{0},func(int,int)error{return want}); !errors.Is(err,want){t.Fatalf("consume error: %v",err)}
}
