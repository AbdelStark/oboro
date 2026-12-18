import DrawStream
import SuffixReplay
import FoldLevel

/-! Identify each checked column by the canonical query slot, then derive
the base and successor input reads used by the typed PCS replay. -/
namespace ParcelInputs
open FieldStream (Block)
open ChallengeFrames (digest)
open JointInputs (History)
open HashDependencies (Digest Functional Layout)
open M31Tower (F E16)
open OracleAddress (Address)
open OpeningReplay (Width points)
open RowBindings (Index coded)
open LinkedSuffix (Reads)
open SuffixStream (Trace)
open SuffixReplay (plan Bound)
open SuffixWire (Data)
open PublicCircle (embed)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {db : History} {src h : ℕ} {a : BaseColumns.Shape h} {e : Trace}
    {k : Fin 4} {r : Digest}

theorem order {js : Fin (FoldStream.plan e.draws).length → ℕ}
    (ok : CompactPaths.Plan (IndexStream.width k) (FoldStream.plan e.draws) js) :
    js = (FoldStream.plan e.draws).get := by
  obtain ⟨sorted,perm,asc,eq⟩ := ok.order
  apply List.ofFn_injective
  rw [List.ofFn_get,eq]
  have ord : (FoldStream.plan e.draws).Pairwise (· < ·) := by
    rw [FoldReads.ordered]
    exact (Finset.sortedLT_sort _).pairwise
  apply (Q44Paths.strict asc).eq_of_mem_iff ord
  exact fun j => (Q44Paths.member j _).trans perm.mem_iff

theorem fixed {v : Data (plan a k e)} (ok : Bound db src a k r e v) :
    CompactPaths.Accepted db (src+k.val) (Width k) r (FoldStream.plan e.draws)
      (FoldStream.plan e.draws).get a.cell ((SuffixWire.parcel (plan a k e)).encode v) v := by
  obtain ⟨_,js,acc⟩ := ok
  have eq := order (k := k) (e := e) acc.order
  rw [eq] at acc
  have width := (IndexEvents.shape_eq k).1
  exact width ▸ acc

def result (db : History) (src : ℕ) {j : Fin 4} (r : Digest)
    (source : LinkedSuffix.Source j) {p : SuffixWire.Plan}
    (v : Data p) (xs : List (Index (Width j))) :=
  { vs : Fin xs.length → E16 // Reads db src r source (p := p) v xs vs }

def successor {j : Fin 3} {v : Data (plan CellReplay.folded j.succ e)}
    (z : Address) (zs : Fin 4 → E16) (xs : List (Index (Width j.succ)))
    (same : xs.map Fin.val = FoldStream.plan e.draws)
    (root : ReachableColumns.get z.val 145 = r)
    (ok : Bound db src CellReplay.folded j.succ r e v) :
    result db src (j := j.succ) r (RowBindings.folded (points zs) (PcsTransition.reader src j z))
      (p := plan CellReplay.folded j.succ e) v xs := by
  subst r
  have acc := fixed ok
  rw [CellReplay.full] at acc
  let spec := plan CellReplay.folded j.succ e
  have yes : CompactPaths.Accepted db (src+j.val+1) (Width j.succ)
      (ReachableColumns.get z.val 145) (xs.map Fin.val)
      (FoldStream.plan e.draws).get id ((SuffixWire.parcel spec).encode v) v := by
    rw [same]
    exact acc
  exact ⟨_, Reads.later (db := db) (src := src) (s := spec.siblings) (m := spec.leaves)
    j z zs xs (FoldStream.plan e.draws).get ((SuffixWire.parcel spec).encode v) v yes⟩

/-- Registry and matrix agreement are independent of the opening. -/
structure Registered (db : History) (src : ℕ) {d : DecodedProjection.Tile}
    (b : CausalEvaluation.Coordinates d) (shape : BaseColumns.Shape b.hi.length)
    (old : Digest) where
  layout : Layout Address Digest
  fn : Functional db
  safe : ¬ layout.Collides db
  w : Fin 8 → Index b.hi.length → Index b.lo.length → Index d.width → F
  matrix : b.data.w = fun i u l x => embed (w i u l x)
  all : ℕ → shape.Physical → F
  full : BaseColumns.Bundle db src (Width 0) old all (List.range (2^(Width 0)))
  registered : ∀ j : Index (Width 0), ∀ p : shape.Physical,
    all j.val p = coded (RingHom.id F) (Width 0) (d.width+b.lo.length)
      (BaseColumns.row b.lo.length b.hi.length d.width w (shape.address p)) j
  padding : ∀ i : Fin 8, shape.height ≤ i.val → ∀ u l x, w i u l x = 0

def base {d : DecodedProjection.Tile} {b : CausalEvaluation.Coordinates d}
    {shape : BaseColumns.Shape b.hi.length} {v : Data (plan shape 0 e)}
    (reg : Registered db src b shape r) (log : History) (z : E16) (out : Digest) (next : ℕ)
    (xs : List (Index (Width 0))) (same : xs.map Fin.val = FoldStream.plan e.draws)
    (ok : Bound db src shape 0 r e v) :
    result db src (j := 0) r (b.report log z out next).initial.src
      (p := plan shape 0 e) v xs := by
  let spec := plan shape 0 e
  have yes : CompactPaths.Accepted db src (Width 0) r (xs.map Fin.val)
      (FoldStream.plan e.draws).get shape.cell ((SuffixWire.parcel spec).encode v) v := by
    rw [same]
    exact fixed ok
  exact ⟨_, Reads.base (s := spec.siblings) (m := spec.leaves)
    reg.fn reg.safe b log z out next shape r reg.w reg.matrix reg.all reg.full
    reg.registered reg.padding xs (FoldStream.plan e.draws).get
    ((SuffixWire.parcel spec).encode v) v yes⟩

variable {j : Fin 3} {p : SuffixWire.Plan} {first size : ℕ}
    {state : OpeningReplay.State Address E16 j.castSucc (size+1+4)}
    {parcel : SuffixWire.Step p}

theorem root (w : FoldLevel.Work db src first j r state parcel) :
    ReachableColumns.get w.z.val 145 = parcel.1 := by
  rw [w.barrier]
  exact (PcsFrames.pointers _).2

def follow (w : FoldLevel.Work db src first j r state parcel)
    {v : Data (plan CellReplay.folded j.succ e)}
    (xs : List (Index (Width j.succ))) (same : xs.map Fin.val = FoldStream.plan e.draws)
    (ok : Bound db src CellReplay.folded j.succ parcel.1 e v) :
    result db src (j := j.succ) parcel.1 (FoldLevel.next w).src
      (p := plan CellReplay.folded j.succ e) v xs :=
  successor w.z w.zs xs same (root w) ok

end
end ParcelInputs
