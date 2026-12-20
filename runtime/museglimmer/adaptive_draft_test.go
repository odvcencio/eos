package museglimmer

import (
 "os"
 "testing"
)
func TestAdaptiveDraft(t *testing.T) {
 t.Setenv("EOS_ADAPTIVE_DRAFT", "1")
 c:=newAdaptiveDraftController(15)
 if c.NextMaxDraft()!=15 { t.Fatal("not optimistic") }
 for i:=0;i<5;i++ { c.Observe(15,0) }
 if c.NextMaxDraft()!=2 { t.Fatalf("prose cap %d",c.NextMaxDraft()) }
 c.Observe(2,2)
 if c.NextMaxDraft()!=15 { t.Fatalf("recovery cap %d",c.NextMaxDraft()) }
 _,_,r:=c.Stats(); if r!=6 {t.Fatalf("rounds %d",r)}
 c.Observe(0,0); _,_,r=c.Stats(); if r!=6 {t.Fatal("zero proposal counted")}
}
func TestAdaptiveDraftKillSwitch(t *testing.T) {
 t.Setenv("EOS_ADAPTIVE_DRAFT","0")
 c:=newAdaptiveDraftController(15); c.Observe(15,0)
 if c.NextMaxDraft()!=15 {t.Fatal("kill switch throttled")}
 if os.Getenv("EOS_ADAPTIVE_DRAFT")!="0" {t.Fatal("env")}
}
func TestAdaptiveDraftEdges(t *testing.T) {
 t.Setenv("EOS_ADAPTIVE_DRAFT","1")
 c:=newAdaptiveDraftController(0); if c.NextMaxDraft()!=1 {t.Fatal("minimum cap")}
 c=newAdaptiveDraftController(15); c.Observe(10,-2); for i:=0;i<5;i++ { c.Observe(10,0) }; if c.NextMaxDraft()!=2 {t.Fatal("negative accepted")}
 c.Observe(10,20); if c.NextMaxDraft()!=15 {t.Fatal("accepted clamp")}
}
