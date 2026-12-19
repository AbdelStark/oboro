import ColumnBinding
import BarrierLevel

/-! Give the base and successor arithmetic on the packet rows.
Use these results in the typed reader, in the order of the draws. -/
namespace ColumnSymbols
open M31Tower (F E16)
open FieldStream (Block)
open JointInputs (History)
open HashDependencies (Digest)
open ChallengeFrames (digest)
open FoldStream (plan)
open IndexStream (width)
open RowBindings (Index)
open OpeningReplay (Width points)
open OracleAddress (Address)
open LinkedSuffix (Reads)
open PublicCircle (embed)
open WireOctets (view)
open ColumnBinding (Batch Checked entries index row ordered)
noncomputable section
set_option maxHeartbeats 450000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

variable {h src n : ℕ} {a : BaseColumns.Shape h} {k : Fin 4} {xs : List ℕ}
    {old : Block} {buf out : ByteArray} {db : History} {p : Batch xs} {words : Array ℕ}
    {ys : List (Index n)}

theorem size (eq : ys.map Fin.val = plan xs) : ys.length = (plan xs).length := by
  simpa only [List.length_map] using congrArg List.length eq

theorem located (ok : Checked db a src k xs old buf out p words)
    (eq : ys.map Fin.val = plan xs) (i : Fin ys.length) :
    index p (i.cast (size eq)) = (ys.get i).val := by
  rw [ordered ok]
  have h := congrArg (fun l : List ℕ => l[i.val]?) eq
  have room : i.val < (plan xs).length := (size eq) ▸ i.isLt
  simp only [List.getElem?_map,List.getElem?_eq_getElem i.isLt,
    List.getElem?_eq_getElem room,Option.map_some,Option.some.injEq] at h
  exact h.symm

def first {K : Type} [Field K] (ι : F →+* K) (hi : List K) (z : K)
    (s : BaseColumns.Shape hi.length) (v : s.Physical → F) : K :=
  ∑ digit : Fin 8, ∑ u : Index hi.length,
    z^digit.val * CircleGenerator.eqRow hi u.val * ι (s.extend v digit u)

def foldedData (p : Batch xs) : CompactCells.Segment p.todo.length (plan xs).length (16*16) :=
  entries CellReplay.folded p

theorem identity (i : Fin (plan xs).length) :
    row CellReplay.folded p i =
      CompactPaths.lookup (r := 16*16) (index p) (foldedData p).cells (index p i) := by
  rw [row,CellReplay.full]
  rfl

def later (zs : Fin 4 → E16) (v : Fin (16*16) → F) : E16 :=
  ∑ j : Index (points zs).length,
    CircleGenerator.eqRow (points zs) j.val * CompactCells.asColumn (r := 16) v j

def viewPart (a : BaseColumns.Shape h) (k : Fin 4) (xs : List ℕ) (buf : ByteArray) :=
  view (buf.extract 0 (ParcelStream.span (CellReplay.layout a) (width k) xs))

theorem base {d : DecodedProjection.Tile} {b : CausalEvaluation.Coordinates d}
    {s : BaseColumns.Shape b.hi.length} (ok : Checked db s src 0 xs old buf out p words)
    (reg : ParcelInputs.Registered db src b s (digest old))
    (hist : History) (z : E16) (next : Digest) (j : ℕ)
    (cols : List (Index (Width 0))) (eq : cols.map Fin.val = plan xs) :
    Reads db src (digest old) (b.report hist z next j).initial.src
      (p := ⟨p.todo.length,(plan xs).length,s.digits*s.occupied⟩) (entries s p) cols
      (fun i => first embed b.hi b.z s (row s p (i.cast (size eq)))) := by
  have auth : CompactPaths.Accepted db src (Width 0) (digest old)
      (cols.map Fin.val) (index p) s.cell (viewPart s 0 xs buf) (entries s p) := by
    rw [eq,← (IndexEvents.shape_eq 0).1]
    exact ok.accepted
  have seen := Reads.base (db := db) (src := src)
    reg.fn reg.safe b hist z next j s (digest old) reg.w reg.matrix reg.all reg.full
    reg.registered reg.padding cols (index p) (viewPart s 0 xs buf) (entries s p) auth
  simp only [row,located ok eq,first]
  unfold BaseColumns.folded at seen
  exact seen

theorem successor {l : Fin 3} (ok : Checked db CellReplay.folded src l.succ xs old buf out p words)
    (addr : Address) (root : ReachableColumns.get addr.val 145 = digest old) (zs : Fin 4 → E16)
    (cols : List (Index (Width l.succ))) (eq : cols.map Fin.val = plan xs) :
    Reads db src (digest old)
      (RowBindings.folded (points zs) (PcsTransition.reader src l addr))
      (p := ⟨p.todo.length,(plan xs).length,16*16⟩) (foldedData p) cols
      (fun i => later zs (row CellReplay.folded p (i.cast (size eq)))) := by
  have auth : CompactPaths.Accepted db (src+l.val+1) (Width l.succ)
      (ReachableColumns.get addr.val 145) (cols.map Fin.val) (index p) id
      (viewPart CellReplay.folded l.succ xs buf) (foldedData p) := by
    have h := ok.accepted
    rw [CellReplay.full] at h
    rw [eq,root,← (IndexEvents.shape_eq l.succ).1,Nat.add_assoc]
    exact h
  have seen := Reads.later (db := db) (src := src) l addr zs cols (index p)
    (viewPart CellReplay.folded l.succ xs buf) (foldedData p) auth
  rw [root] at seen
  simp only [identity,located ok eq,later]
  with_reducible exact seen

end
end ColumnSymbols
