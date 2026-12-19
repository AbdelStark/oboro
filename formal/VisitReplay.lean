import VisitStream
import GridReplay

/-! Reconstruct the receiver's ordered visit trace from its input bytes. -/
namespace VisitReplay
open PackingWire SignedBlocks VisitStream
open PanelStream (Row Panel)
open FrozenDecoder (Source)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192

variable {s t : Cursor} {p : Panel} {src : Source}

def visit (v : Visit) : GroupVisits.Visit := ⟨v.1,v.2.1,v.2.2⟩
def record (r : Record) : ReceiverPosition.Record := ⟨r.1,r.2.map visit⟩

theorem gather_eq (ids : List Nat) (i : Nat) (a : Members) :
    gather i a ids = MemberScan.fill i (a.map List.reverse) ids := by
  induction ids generalizing i a with
  | nil => rfl
  | cons r rs ih =>
    rw [gather,ih,VisitStream.insert,MemberScan.fill]
    rfl

theorem before {prev : Previous} {n m : Nat} (ok : ordered prev n m = true) :
    GroupVisits.ordered prev n m := by
  rintro old key rfl
  simp only [ordered,decide_eq_true_eq] at ok
  omega

theorem decoded {xs : Members} {w j n : Nat} {prev : Previous} {seen : List Nat}
    {h : Std.HashSet Nat} {vs : List Visit} (count : j+n = xs.size)
    (same : GroupVisits.records h seen)
    (ok : (groups xs w j n prev h).run s = some (vs,t)) :
    GroupVisits.Visits xs w j prev seen s (vs.map visit) t := by
  induction n generalizing prev seen j h s vs with
  | zero =>
    rw [groups,StateT.run_pure] at ok
    cases ok
    rw [Nat.add_zero] at count
    subst j
    exact .stop
  | succ n ih =>
    rw [groups,StateT.run_bind] at ok
    obtain ⟨⟨m,u⟩,bits_ok,tail⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨bits,eu⟩ := BitWindow.bits_read bits_ok
    subst u
    obtain ⟨⟨live,nz,cap⟩,tail⟩ := guarded tail
    obtain ⟨check,tail⟩ := guarded tail
    obtain ⟨order,fresh⟩ := Bool.and_eq_true_iff.mp check
    rw [StateT.run_bind] at tail
    obtain ⟨⟨a,c⟩,data,tail⟩ := Option.bind_eq_some_iff.mp tail
    rw [StateT.run_bind] at tail
    obtain ⟨⟨rest,z⟩,later,tail⟩ := Option.bind_eq_some_iff.mp tail
    rw [StateT.run_pure] at tail
    cases tail
    have pos : j < xs.size := by omega
    rw [List.map_cons]
    refine .more ?_ live bits nz cap (before order) ?_ (SignedBlocks.trace data)
      (ih (by omega) (GroupVisits.remember _ same) later)
    · simp [visit,Array.getElem?_eq_getElem pos]
    · intro hit
      have present := Std.HashSet.mem_iff_contains.mp ((same m).mpr hit)
      simp [present] at fresh

theorem rows {xs : List Row} {rs : List Record}
    (ok : (positions src.rows src.k src.digits xs).run s = some (rs,t)) :
    GridReplay.Rows src xs s (rs.map record) t := by
  induction xs generalizing s rs with
  | nil =>
    rw [positions,StateT.run_pure] at ok
    cases ok
    exact .stop
  | cons x xs ih =>
    rw [positions] at ok
    obtain ⟨checked,tail⟩ := guarded ok
    rw [StateT.run_bind] at tail
    obtain ⟨⟨a,u⟩,data,tail⟩ := Option.bind_eq_some_iff.mp tail
    obtain ⟨bounded,tail⟩ := guarded tail
    rw [StateT.run_bind] at tail
    obtain ⟨⟨vs,c⟩,visits,tail⟩ := Option.bind_eq_some_iff.mp tail
    rw [StateT.run_bind] at tail
    obtain ⟨⟨rest,z⟩,later,tail⟩ := Option.bind_eq_some_iff.mp tail
    rw [StateT.run_pure] at tail
    cases tail
    rw [List.map_cons]
    refine .more checked (SignedBlocks.trace data) ?_ ?_ (ih later)
    · exact fun k hit => of_decide_eq_true (List.all_eq_true.mp bounded k hit)
    · have read := decoded (Nat.zero_add _) (seen := []) (by simp [GroupVisits.records]) visits
      rw [gather_eq] at read
      simpa only [MemberScan.buckets,ReceiverPosition.codes,record,Array.map_empty] using read

theorem initial {b : ByteArray} (ok : header b = true) : ReceiverFrame.Header b := by
  obtain ⟨size,bytes,declared⟩ := fields ok
  refine ⟨size.1,size.2,?_,bytes 4 (by decide),?_,declared⟩
  · intro j pos
    rw [bytes j (by omega)]
    interval_cases j <;> rfl
  · intro j first last
    rw [bytes j last]
    interval_cases j <;> rfl

theorem verified {rs : List Record}
    (ok : VisitStream.frame src.rows src.k src.digits p = some rs) :
    GridReplay.Frame src p (rs.map record) := by
  simp only [VisitStream.frame,guard] at ok
  split at ok
  · rename_i len
    split at ok
    · rename_i head
      simp only [pure_bind] at ok
      obtain ⟨⟨vs,u⟩,data,last⟩ := Option.bind_eq_some_iff.mp ok
      dsimp only at last
      split at last
      · rename_i stop
        cases show some vs = some rs from last
        exact ⟨len,initial head,u,rows data,stop⟩
      · cases last
    · cases ok
  · cases ok

def run (s : Source) (ps : List Panel) :=
  ps.mapM fun p => (VisitStream.frame s.rows s.k s.digits p).map (List.map record)

theorem frames {ps : List Panel} {rs : List (List ReceiverPosition.Record)}
    (ok : run src ps = some rs) :
    List.Forall₂ (GridReplay.Frame src) ps rs := by
  induction ps generalizing rs with
  | nil => cases show some [] = some rs from ok; exact .nil
  | cons p ps ih =>
    rw [run,List.mapM_cons] at ok
    obtain ⟨a,step,tail⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨vs,data,rfl⟩ := Option.map_eq_some_iff.mp step
    obtain ⟨rest,later,eq⟩ := Option.bind_eq_some_iff.mp tail
    cases show some (vs.map record::rest) = some rs from eq
    exact .cons (verified data) (ih later)


end
end VisitReplay
