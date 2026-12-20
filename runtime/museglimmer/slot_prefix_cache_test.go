package museglimmer

import (
 "math"
 "testing"
 "sync"
)
func TestSlotPrefixCache(t *testing.T){ c:=newSlotPrefixTable(3,0,20); c.Record(0,[]int{1,2,3}); c.Record(1,[]int{1,2,4}); if n:=c.LongestPrefix(0,[]int{1,2,3,4});n!=3{t.Fatal(n)}; if s,n:=c.AcquireBestSlot([]int{0,1},[]int{1,2,3,8});s!=0||n!=3{t.Fatalf("%d %d",s,n)}; if _,n:=c.AcquireBestSlot([]int{0},[]int{1,2,3});n!=2{t.Fatal(n)}
 c.Record(2,[]int{9,8}); if n:=c.LongestPrefix(2,[]int{9,7});n!=1{t.Fatal(n)}
 slide:=newSlotPrefixTable(1,4,20);slide.Record(0,[]int{1,2,3,4});if _,n:=slide.AcquireBestSlot([]int{0},[]int{1,2,3,4,5});n!=0{t.Fatal(n)}
 l:=newSlotPrefixTable(2,0,10);l.Record(0,[]int{1});l.Record(1,[]int{2});l.AcquireBestSlot([]int{0},[]int{8});if s,_:=l.AcquireBestSlot([]int{0,1},[]int{9});s!=1{t.Fatal(s)}
 var wg sync.WaitGroup; for i:=0;i<8;i++{wg.Add(1);go func(){defer wg.Done();for j:=0;j<100;j++{c.Record(0,[]int{1,2});c.LongestPrefix(0,[]int{1});c.AcquireBestSlot([]int{0,1},[]int{1,2,3})}}()};wg.Wait();_ = math.MaxFloat64
}
