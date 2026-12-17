import Bf16Grid
import IndexedParser

/-! A checked row on a decoded public tile is sufficient to construct
the disputed model used by the single transcript parser. -/
namespace DecodedProjection
open Finset PlaneBounds
open Bf16Grid (Word Represents rounded)
open GroupEnvelope (Checked center lift radius)
open GroupedPoint (Cells Schedule Start)
open RowBindings (Index)
open JointPrefix JointInputs
open TableShape (Model geometry)
open M31Tower (E16)
open OracleAddress HashDependencies
noncomputable section
set_option maxHeartbeats 600000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

structure Tile where
  low : ℕ
  high : ℕ
  pos : ℕ
  positions : ℕ
  width : ℕ
  ranks : ℕ
  slot : Option (Fin positions) ↪ Index (zeros pos).length
  sched : Index (zeros pos).length → Fin ranks → Schedule
  w : Index (zeros high).length → Index (zeros low).length → Index width → Pair
  x : Index (zeros pos).length → Index width → Pair
  rank : Index (zeros pos).length → Index (zeros low ++ zeros high).length → Fin ranks
  claim : Cells (zeros low ++ zeros high).length (Fin positions) → ℤ

def model (d : Tile) :
    Model d.positions d.width (Fin d.ranks) (geometry (zeros d.low) (zeros d.high) (zeros d.pos)) where
  slot := d.slot
  sched := d.sched
  w := fun a hi lo => lift (planes (d.w hi lo)) a
  inputs := fun i => lift (planes (d.x i))
  rank := d.rank
  reported := fun j => (d.claim j : E16)

abbrev Row (d : Tile) := Index (zeros d.low ++ zeros d.high).length
abbrev Position (d : Tile) := Option (Fin d.positions)

def weight (d : Tile) (r : Row d) :=
  let hl := (ProductReplay.blocks (zeros d.low) (zeros d.high)).symm r
  d.w hl.1 hl.2

def schedule (d : Tile) (r : Row d) (i : Position d) :=
  d.sched (d.slot i) (d.rank (d.slot i) r)

def claims (d : Tile) (r : Row d) (i : Position d) (g : Start) :=
  d.claim (r,i,g)

def Bad (d : Tile) :=
  ∃ (r : Row d) (i : Position d) (wv xv : Index d.width → Word)
    (wg xg : ℕ) (used : Finset (Index d.width)) (p q : Fin 8 → Norm) (u : ℕ),
    Represents wv wg (weight d r) ∧ Represents xv xg (d.x (d.slot i)) ∧
    (∀ a, Covers (p a) (planes (weight d r) a)) ∧
    (∀ b, Covers (q b) (planes (d.x (d.slot i)) b)) ∧
    (∀ j ∉ used, ∀ b, planes (d.x (d.slot i)) b j = 0) ∧
    #used ≤ 16384 ∧ Checked (schedule d r i) (bound #used p q) (claims d r i) ∧
    BinaryRounding.round (wg+xg) (center (claims d r i) -
      radius (schedule d r i) (bound #used p q)) = some u ∧
    BinaryRounding.round (wg+xg) (center (claims d r i) +
      radius (schedule d r i) (bound #used p q)) = some u ∧
    rounded (Bf16Grid.dot wv xv) ≠ some u

def wrong (d : Tile) := ∃ j, PointGrammar.errors
    (PointGrammar.indexed (zeros d.low) (zeros d.high) (zeros d.pos)
      (model d).slot (model d).sched (model d).w (model d).inputs
      (model d).rank (model d).reported 0) j ≠ 0

theorem error {d : Tile} (bad : Bad d) : wrong d := by
  obtain ⟨r,i,_,_,_,_,_,_,_,_,left,right,pw,qx,pad,k,check,lo,hi,ne⟩ := bad
  let _ : CharP E16 2147483647 := M31Tower.characteristic
  obtain ⟨g,delta⟩ := Bf16Grid.row (K := E16) left right pw qx pad k check lo hi ne
  refine ⟨(r,i,g),?_⟩
  simp only [PointGrammar.errors,PointGrammar.indexed]
  exact sub_ne_zero.mpr delta

/-- A false transmitted integer, including a change leaving the
rounded word unchanged. The premise is independent of the output. -/
def FalseInteger (d : Tile) :=
  ∃ (r : Row d) (i : Position d) (g : Start) (used : Finset (Index d.width))
    (p q : Fin 8 → Norm),
    (∀ a, Covers (p a) (planes (weight d r) a)) ∧
    (∀ b, Covers (q b) (planes (d.x (d.slot i)) b)) ∧
    (∀ j ∉ used, ∀ b, planes (d.x (d.slot i)) b j = 0) ∧
    Checked (schedule d r i) (bound #used p q) (claims d r i) ∧
    claims d r i g ≠ GroupEnvelope.group (schedule d r i)
      (diagonal (planes (weight d r)) (planes (d.x (d.slot i)))) g

private theorem unequal {K I : Type} [Field K] [CharP K 2147483647] [Fintype I]
    {s : Schedule} {w x : I → Pair} {c : Start → ℤ} {g : Start}
    {p q : Fin 8 → Norm} {used : Finset I}
    (pw : ∀ a, Covers (p a) (planes w a)) (qx : ∀ b, Covers (q b) (planes x b))
    (pad : ∀ i ∉ used, ∀ b, planes x b i = 0)
    (check : Checked s (bound #used p q) c)
    (ne : c g ≠ GroupEnvelope.group s (diagonal (planes w) (planes x)) g) :
    (c g : K) ≠ IndexedClaims.groupSum (GroupedPoint.raw (lift (planes w)) (lift (planes x)))
      (GroupedPoint.reversed s g) := by
  have limit := GroupEnvelope.group_le (s := s) (exactDot pw qx pad) g
  have span := (Nat.add_le_add_right limit _).trans (check.span g)
  rw [Nat.add_comm] at span
  rw [GroupEnvelope.group_cast]
  exact sub_ne_zero.mp (IndexedClaims.faithful span ne)

theorem integer {d : Tile} (bad : FalseInteger d) : wrong d := by
  obtain ⟨r,i,g,_,_,_,pw,qx,pad,check,ne⟩ := bad
  let _ : CharP E16 2147483647 := M31Tower.characteristic
  have delta := unequal (K := E16) pw qx pad check ne
  refine ⟨(r,i,g),?_⟩
  simp only [PointGrammar.errors,PointGrammar.indexed]
  exact sub_ne_zero.mpr delta

abbrev DecodeTile := Fin 336 → History → List Bytes → Option Tile

def dispute (d : Tile) (h : wrong d) : Dispute :=
  ⟨d.low,d.high,d.pos,d.positions,d.width,d.ranks,model d,h⟩

open Classical in
def disputed (f : DecodeTile) : Decode :=
  fun tile past bs => (f tile past bs).bind fun d =>
    if h : wrong d then some (dispute d h) else none

variable {f : DecodeTile} {tile : Fin 336} {past db : History} {bs : List Bytes}
    {d : Tile} {t : Address → Digest} {src : IndexedParser.SourceId}

theorem chosen (ready : f tile past bs = some d) (bad : wrong d) :
    disputed f tile past bs = some (dispute d bad) := by
  simp only [disputed,ready,Option.bind_some,dite_eq_left bad]

def Trace (t : Address → Digest) (src : IndexedParser.SourceId) (f : DecodeTile) (db : History) :=
  ∃ tile past rs prev bs d claim, past ⊆ db ∧ check past = some (rs,prev) ∧
    List.Forall₂ (Attached db) rs bs ∧ f tile past bs = some d ∧
    (∃ h : wrong d, Handoff.Sent (dispute d h) prev claim) ∧
    claim.log ⊆ db ∧ PcsReplay.Sent t db (src tile) claim.initial claim.digest claim.seq

theorem trace (hit : Trace t src f db) : IndexedParser.Trace t src (disputed f) db := by
  obtain ⟨tile,past,rs,prev,bs,d,claim,sub,ok,seen,dec,⟨bad,sent⟩,mem,pcs⟩ := hit
  exact ⟨_,_,_,_,_,_,_,sub,ok,seen,chosen dec bad,sent,mem,pcs⟩

open Cslib.Crypto.QROM Cslib.Quantum
open ExpansionMasks (GoodTable scheme)
open scoped BigOperators
variable {W : Type} [Fintype W]

open Classical in
/-- The remaining interpretation premise now asks for an accepted
trace with a nonzero discrepancy in its indexed claims. -/
theorem conditional (B : Expose.Trial Address W) (saved : Expose.Log Address W)
    (j : Fin Calls) (win : Address × Digest × W → Prop)
    (src : IndexedParser.SourceId) (f : DecodeTile)
    (init : ‖B.init‖ ≤ 1) (auth : Authentic B Calls saved)
    (startRecorded : ∀ h a, (B.runAt addStep h Calls).ofLp a ≠ 0 → (saved j a).1 = initial)
    (interpret : ∀ t, GoodTable codec t → ∀ h a,
      (B.runAt addStep (Expose.patch (ExpansionMasks.exposed codec) t h) Calls).ofLp a ≠ 0 →
      win a → ¬ Expose.collision saved a → ¬ (scheme codec t).Collides (retained saved j a) →
      Trace t src f (retained saved j a)) :
    (𝔼 h : Address → Digest, Expose.chance B win h) < 1 / 2^179 := by
  exact IndexedParser.conditional B saved j win src (disputed f) init auth startRecorded
    fun t good h a hit won clean safe => trace (interpret t good h a hit won clean safe)

end
end DecodedProjection
