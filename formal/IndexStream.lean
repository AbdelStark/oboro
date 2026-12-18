import FieldStream

/-! Byte reader for the four indexed PCS root and column query runs.
It checks each whole event and keeps all draws, including repeats. -/
namespace IndexStream
open FieldStream (put part Tape Block)
section
set_option maxHeartbeats 550000
set_option maxRecDepth 8192

def width (m : Fin 4) := if m = 0 then 19 else if m = 1 then 16 else if m = 2 then 12 else 8
def whole (m : Fin 4) := if m = 0 then 187 else 124
def tail (m : Fin 4) := if m = 0 then 4 else 8

def label (m : Fin 4) :=
  if m = 3 then "terminal-predecessor".toUTF8 else "predecessor-symbols".toUTF8

def event (b : Block) (n : Nat) (tag name data : ByteArray) :=
  b.val ++ put 8 n ++ part tag ++ part name ++ part data

def barrier (m : Fin 4) (b : Block) (n : Nat) (root : Block) :=
  event b (n+1) (put 1 80 ++ put 1 m.val)
    (if m = 3 then "terminal-fold".toUTF8 else "interlevel-successor".toUTF8) root.val

def seed (m : Fin 4) (b : Block) (n : Nat) :=
  event b n "pcs-queries".toUTF8 (label m)
    (put 8 (2^width m) ++ put 8 (8 * whole m + tail m))

def indices (m : Fin 4) (b : Block) (n : Nat) :=
  event b n "indices".toUTF8 (label m) (put 1 m.val)

def picks (m : Fin 4) (d : Nat) (b : Block) :=
  List.ofFn fun i : Fin d => BitWindow.little b.val (8*i.val) 8 &&& (2^width m - 1)

abbrev Result := List Nat × Block × Tape

/-- n full blocks followed by the last, possibly partial block. -/
def expand (m : Fin 4) : Nat → Nat → Block → Tape → Option Result
  | _, _, _, [] => none
  | 0, seq, b, (x,z)::l =>
    if x = indices m b (seq+1) then some (picks m (tail m) z,z,l) else none
  | n+1, seq, b, (x,z)::l =>
    if x = indices m b (seq+1) then
      (expand m n (seq+1) z l).map (fun r => (picks m 8 z ++ r.1,r.2))
    else none

def read (m : Fin 4) (b root : Block) (seq : Nat) : Tape → Option Result
  | (y,v)::(x,w)::l =>
    if seq+2+(whole m+1) < 2^64 ∧ y = barrier m b seq root ∧ x = seed m v (seq+2)
    then expand m (whole m) (seq+2) w l else none
  | _ => none

variable {m : Fin 4} {seq n : Nat} {b root : Block} {l : Tape} {r : Result}

theorem first (h : read m b root seq l = some r) :
    seq+2+(whole m+1) < 2^64 ∧
    ∃ (v w : Block) (t : Tape), l = (barrier m b seq root,v)::(seed m v (seq+2),w)::t ∧
      expand m (whole m) (seq+2) w t = some r := by
  match l with
  | [] | [_] => simp [read] at h
  | (y,v)::(x,w)::t =>
    rw [read] at h
    split at h
    · rename_i ok
      exact ⟨ok.1,v,w,t,by rw [ok.2.1,ok.2.2],h⟩
    · contradiction

theorem size (h : expand m n seq b l = some r) :
    r.1.length = 8*n + tail m ∧ l.length = n+1+r.2.2.length ∧
    l.drop (n+1) = r.2.2 := by
  induction n generalizing seq b l r with
  | zero =>
    match l with
    | [] => simp [expand] at h
    | (x,z)::t =>
      rw [expand] at h
      split at h
      · cases h
        simp [picks,Nat.add_comm]
      · contradiction
  | succ n ih =>
    match l with
    | [] => simp [expand] at h
    | (x,z)::t =>
      rw [expand] at h
      split at h
      · obtain ⟨u,rest,rfl⟩ := Option.map_eq_some_iff.mp h
        obtain ⟨len,used,drop⟩ := ih rest
        simp only [picks,List.length_append,List.length_ofFn,List.length_cons,
          List.drop_succ_cons,drop,and_true]
        omega
      · contradiction

theorem consumed (h : read m b root seq l = some r) :
    r.1.length = 8 * whole m + tail m ∧ l.length = whole m+3+r.2.2.length ∧
    l.drop (whole m+3) = r.2.2 := by
  obtain ⟨_,v,w,t,rfl,go⟩ := first h
  obtain ⟨len,used,drop⟩ := size go
  refine ⟨len,?_,?_⟩
  · simp only [List.length_cons]
    omega
  · rwa [List.drop_succ_cons,List.drop_succ_cons]

end
end IndexStream
