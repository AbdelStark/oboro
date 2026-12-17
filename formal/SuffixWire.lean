import OpeningWire
import CompactPaths

/-! OBIO after the two-word product rounds. Three reduction steps
and a terminal parcel exhaust the compact suffix. -/
namespace SuffixWire
open OracleAddress (Address)
open FieldPrefix (Digest)
open JointInputs (History)
open M31Tower (F E16)
open CompactCells (Segment)
open ColumnCells (Column)
noncomputable section
set_option maxHeartbeats 600000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512
variable {A B : Type} {s m r : ℕ}


structure Code (A : Type) where
  size : ℕ
  encode : A → List Bool
  read : List Bool → Option A
  length : ∀ a, (encode a).length = size
  exact : ∀ bs a, read bs = some a ↔ bs = encode a

def pair (a : Code A) (b : Code B) : Code (A × B) where
  size := a.size + b.size
  encode x := a.encode x.1 ++ b.encode x.2
  read bs := do
    let x ← a.read (bs.take a.size)
    let y ← b.read (bs.drop a.size)
    return (x,y)
  length x := by rw [List.length_append,a.length,b.length]
  exact bs x := by
    constructor
    · simp only [Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq,
        a.exact,b.exact]
      rintro ⟨u,left,v,right,rfl⟩
      rw [← left,← right,List.take_append_drop]
    · rintro rfl
      have l := a.length x.1
      rw [← l,List.take_left,List.drop_left,(a.exact _ _).mpr rfl,(b.exact _ _).mpr rfl]
      rfl

def segment (s m r : ℕ) : Code (Segment s m r) where
  size := (s+m)*512 + 8*((m*r*31+7)/8)
  encode := CompactCells.encode
  read := CompactCells.decode s m r
  length _ := CompactCells.footprint (CompactCells.partition.mpr rfl)
  exact _ _ := CompactCells.partition

def vector (r : ℕ) : Code (Column r) where
  size := 512*r
  encode a := ColumnCells.cells (List.ofFn a)
  read := ColumnCells.parse r
  length a := by rw [ColumnCells.size,List.length_ofFn]; omega
  exact bs a := (ColumnCells.packed a bs).trans eq_comm

def root : Code Digest where
  size := 512
  encode a := List.ofFn a
  read bs := (CompactCells.block 1 bs).map (fun d => d 0)
  length _ := List.length_ofFn
  exact bs a := by
    have single (d : Fin 1 → Digest) : CompactCells.digests d = List.ofFn (d 0) := by
      rw [CompactCells.digests,List.ofFn_succ,List.ofFn_zero,List.flatMap_cons,
        List.flatMap_nil,List.append_nil]
    rw [Option.map_eq_some_iff]
    constructor
    · rintro ⟨d,h,rfl⟩
      exact (CompactCells.block_ok.mp h).trans (single d)
    · rintro rfl
      exact ⟨fun _ => a,CompactCells.block_ok.mpr (single (fun _ => a)).symm,rfl⟩

/-- The sibling, distinct leaf and transmitted row counts at a single depth. -/
structure Plan where
  siblings : ℕ
  leaves : ℕ
  rows : ℕ

abbrev Data (p : Plan) := Segment p.siblings p.leaves p.rows
def parcel (p : Plan) := segment p.siblings p.leaves p.rows

abbrev Step (p : Plan) := Digest × Data p × Column 12
def step (p : Plan) : Code (Step p) := pair root (pair (parcel p) (vector 12))

abbrev Body (a b c d : Plan) := Step a × Step b × Step c × Column 64 × Data d
def body (a b c d : Plan) : Code (Body a b c d) :=
  pair (step a) (pair (step b) (pair (step c) (pair (vector 64) (parcel d))))

theorem length (a b c d : Plan) :
    (body a b c d).size = (parcel a).size + (parcel b).size +
      (parcel c).size + (parcel d).size + (3*13+64)*512 := by
  simp only [body,pair,step,root,vector]
  omega

variable {a b c d : Plan} {u : Body a b c d}
theorem canonical {bs : List Bool} (ok : (body a b c d).read bs = some u) :
    bs = (step a).encode u.1 ++ ((step b).encode u.2.1 ++
      ((step c).encode u.2.2.1 ++
      ((vector 64).encode u.2.2.2.1 ++ (parcel d).encode u.2.2.2.2))) :=
  ((body a b c d).exact bs u).mp ok

theorem suffix {bs : List Bool} {v : OpeningWire.Payload} {tail : List Bool}
    (header : OpeningWire.decode r bs = some (v,tail)) (ok : (body a b c d).read tail = some u) :
    bs = OpeningWire.encode v ((body a b c d).encode u) := by
  have eq := OpeningWire.partition header
  have ht := ((body a b c d).exact _ _).mp ok
  rw [← ht]
  exact eq.2.1

def triples (w : Column 12) : Fin 4 → PcsRows.Words :=
  fun i j => w (finProdFinEquiv (i,j))

theorem messages (w : Column 12) :
    (vector 12).encode w = (List.ofFn (triples w)).flatMap
      (fun p => ColumnCells.cells (List.ofFn p)) := by
  change ColumnCells.cells (List.ofFn w) = _
  rw [CompactCells.chunks (a := 4) (b := 3) w]
  change ColumnCells.cells ((List.ofFn (triples w)).flatMap List.ofFn) = _
  rw [ColumnCells.cells,List.flatMap_assoc]
  rfl

open PcsRows (Words)
open JointInputs (u32)
open ProductGrammar (Round)

def run : E16 → List Words → List E16 → Option E16
  | start, [], [] => some start
  | start, w::ws, z::zs =>
    if w 0 + w 1 = start then run (PcsRows.value w z) ws zs else none
  | _,_,_ => none

/-- Raw row events with their challenge draws, before any algebraic checks. -/
inductive Events :
    ℕ → List Words → List E16 → Digest → ℕ → History → Digest → ℕ → Prop where
  | done {i c k} : Events i [] [] c k [] c k
  | step {i c k x b z used h j rest ws zs last n} {w : Words} :
      k+1 < 2^64 → (x : Address).val = (PcsRows.event c k i w).wire →
      FieldDraw.consume OracleAddress.wire .reduce (u32 i) b (k+1) [] used = some (z,h,j,[]) →
      Events (i+1) ws zs h j rest last n →
      Events i (w::ws) (z::zs) c k ((x,b)::(used ++ rest)) last n

variable {ws : List Words} {zs : List E16} {log : History} {prev last : Digest}
  {i k j n : ℕ} {total result : E16}

theorem steps (ev : Events i ws zs prev k log last n) (ok : run total ws zs = some result) :
    PcsRows.Sent i log prev k total zs last n result := by
  induction ev generalizing total with
  | done =>
    rw [run] at ok
    cases ok
    exact .nil
  | @step i c k x b z used h j rest ws zs last n w room msg draw _ ih =>
    rw [run] at ok
    split at ok
    · rename_i eq
      subst total
      obtain ⟨l,hl,hf,hs,hm⟩ := (FieldDraw.specification _).mp draw
      rw [List.append_nil] at hl
      subst l
      have rnd : Round .reduce (u32 i) b (k+1) used z h j := ⟨hf,hs,hm⟩
      exact .bind ((PcsRows.exact w x).mpr ⟨room,msg⟩) rnd (ih ok)
    · contradiction

open TranscriptHistory (u64)

inductive Scalars (v : Fin m → E16) :
    List (Fin m) → Digest → ℕ → History → Digest → ℕ → Prop where
  | done {c : Digest} {k : ℕ} : Scalars v [] c k [] c k
  | step {i : Fin m} {todo : List (Fin m)} {c h last : Digest} {k j n : ℕ} {used rest : History} :
      FieldDraw.consume OracleAddress.wire .batch (u64 i.val) c k [] used = some (v i,h,j,[]) →
      Scalars v todo h j rest last n →
      Scalars v (i::todo) c k (used ++ rest) last n

theorem batch {v : Fin m → E16} {l : List (Fin m)}
    (ev : Scalars v l prev k log last n) : PcsMix.Sent v l log prev k last n := by
  induction ev with
  | done => exact .nil
  | step draw _ ih =>
    obtain ⟨l,hl,hf,hs,hm⟩ := (FieldDraw.specification _).mp draw
    rw [List.append_nil] at hl
    subst l
    exact .cons ⟨hf,hs,hm⟩ ih

end
end SuffixWire
