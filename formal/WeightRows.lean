import CatalogRows

/-! Full-tensor BF16 registration and individual logical projection
rows. Use the complete grid even on a short final tile. -/
namespace WeightRows
open TileMap (Tile Role k rows total offset locate)
open ModelImage (Image Enrolled Shape route anchors)
open Bf16Grid (Word shift Represents)
open PlaneBounds (Pair planes digit)
open FrozenDecoder (Source Reading table fromBytes blank)
open HashDependencies (Digest)
open JointInputs (History)
open EmbeddingPaths (Pin)
open RowBindings (Index)
open CatalogRows (Live cells Layout)
noncomputable section

set_option maxHeartbeats 850000
set_option exponentiation.threshold 512
set_option maxRecDepth 8192

variable {x : Image} {t : Tile} {s : Source} {tape db : History}
    {m pin inv : Digest} {src : Fin 336 → Source}

abbrev Files := Role → List Word

def grid (x : Image) (s : Role) := ((ModelImage.exponent x s).val+133)%2^32

structure Manifest (tape : History) (x : Image) (files : Files) : Prop where
  size : ∀ s, (files s).length = total s * k s
  pinned : ∀ s, Pin tape (ModelImage.raw x s) (JointFields.rowBits (files s))
  scan : ∀ s, GridScan.scan (files s) = some (grid x s, ModelImage.digits x s)

variable {files : Files}

def address (t : Tile) (j l : ℕ) := (offset t+j)*k t.role + l

def row (files : Files) (t : Tile) (s : Source) (j : Live s) (l : Index s.width) : Word :=
  if l.val < k t.role then (files t.role)[address t j.val.val l.val]?.getD 0 else 0

def pair (g : ℕ) (v : Word) : Pair :=
  (Bf16Grid.decode v g (g-shift v)).getD blank

/-- Registration directly identifies the pair used at an address.
The table index is the high and low row decomposition in `weight`. -/
structure Registered (files : Files) (x : Image) (src : Fin 336 → Source) : Prop where
  shape : ∀ i, Shape x (locate i) (src i)
  physical : ∀ i j l, cells (src i) j l =
    pair (grid x (locate i).role) (row files (locate i) (src i) j l)

theorem present (h : Manifest tape x files) (geom : Shape x t s)
    (j : Live s) (l : Index s.width) (inRange : l.val < k t.role) :
    address t j.val.val l.val < (files t.role).length ∧
    row files t s j l ∈ files t.role := by
  have bound := (TileMap.extent t).2.2.1
  have live := j.property
  have lt : offset t+j.val.val+1 ≤ total t.role := by have := geom.height; omega
  have pos : address t j.val.val l.val < (files t.role).length := by
    rw [h.size]
    unfold address
    have le := Nat.mul_le_mul_right (k t.role) lt
    rw [Nat.add_mul,one_mul] at le
    omega
  refine ⟨pos,?_⟩
  rw [row,ite_eq_left inRange,List.getElem?_eq_getElem pos,Option.getD_some]
  exact List.getElem_mem pos

theorem decoded (mfile : Manifest tape x files) (geom : Shape x t s)
    (cap : ModelImage.digits x t.role ≤ 8) (j : Live s) (l : Index s.width) :
    let v := row files t s j l
    let g := grid x t.role
    Bf16Grid.decode v g (g-shift v) = some (pair g v) ∧
    ∀ a : Fin 8, s.digits ≤ a.val → digit (pair g v) a = 0 := by
  by_cases live : l.val < k t.role
  · have mem := (present mfile geom j l live).2
    obtain ⟨_,q,_,h,_,z⟩ := GridScan.planes (mfile.scan _) cap mem
    dsimp only [pair]
    rw [h,Option.getD_some,geom.planes]
    exact ⟨rfl,z⟩
  · dsimp only
    rw [row,ite_eq_right live]
    simp [pair,Bf16Grid.decode,Bf16Grid.exponent,Bf16Grid.magnitude,digit]

theorem represents (reg : Enrolled tape inv m x) (h : Manifest tape x files)
    (placed : Registered files x src) (i : Fin 336) (j : Live (src i)) :
    Represents (row files (locate i) (src i) j) (grid x (locate i).role) (cells (src i) j) := by
  intro l
  exact ⟨_,(decoded h (placed.shape i) (reg.shape _).2 j l).1.trans
    (congrArg some (placed.physical i j l).symm)⟩

theorem layout (reg : Enrolled tape inv m x) (h : Manifest tape x files)
    (placed : Registered files x src) : Layout x src := by
  refine ⟨placed.shape,?_,?_⟩
  · intro i j l pad a
    have le := (placed.shape i).inner
    have beyond : ¬ l.val < k (locate i).role := by omega
    unfold planes
    rw [placed.physical]
    change digit (pair _ (row files (locate i) (src i) j l)) a = 0
    simp only [row,ite_eq_right beyond]
    simp [pair,Bf16Grid.decode,Bf16Grid.exponent,Bf16Grid.magnitude,digit]
  · intro i j a late l
    unfold planes
    rw [placed.physical]
    exact (decoded h (placed.shape i) (reg.shape _).2 j l).2 a late

private theorem unpack {xs ys : List Word} (eq : JointFields.rowBits xs = JointFields.rowBits ys) :
    xs = ys := by
  have n := congrArg List.length eq
  rw [JointFields.rowSize,JointFields.rowSize] at n
  induction xs generalizing ys with
  | nil => exact (List.eq_nil_of_length_eq_zero (by simp only [List.length_nil] at n; omega)).symm
  | cons x xs ih =>
    cases ys with
    | nil => simp at n
    | cons y ys =>
      simp only [JointFields.rowBits,List.map_cons,List.flatten_cons] at eq
      obtain ⟨bits,rest⟩ := List.append_inj eq (by simp only [List.length_ofFn])
      have a := JointFields.number (n := 16) x.isLt
      have b := JointFields.number (n := 16) y.isLt
      rw [bits] at a
      have word : x = y := Fin.ext (a.symm.trans b)
      rw [word,ih rest (by simp only [List.length_cons] at n; omega)]

theorem same {ys : Files} {y : Image} {other : Digest}
    (clean : ¬ AuthenticatedGraph.Alias tape)
    (registered : Enrolled tape inv m x) (registered' : Enrolled tape inv other y)
    (a : Manifest tape x files) (b : Manifest tape y ys) : files = ys := by
  have raw := (ModelImage.weights clean registered registered').2.2
  funext s
  have key := a.pinned s
  rw [raw] at key
  exact unpack (EmbeddingPaths.pinned clean key (b.pinned s))

open CatalogWire (Key norms encode select)
open CatalogRows (compute)

theorem receipt {tile : Fin 336} {rs : List Reading} {raw bytes : List Bool}
    {data : List (Key × PlaneBounds.Norm)} {b : Fin 5} {g : Fin 32} {i : Fin (PositionOrder.width g)}
    (reg : Enrolled tape inv m x) (h : Manifest tape x files) (placed : Registered files x src)
    (enrolled : Pin tape pin (encode x m (norms (compute src)))) (observed : Pin tape pin bytes)
    (accepted : CatalogWire.decode x m bytes = some data)
    (r : ReceiptLog.Received src route tape tile rs raw)
    (item : PositionOrder.Located (src tile) (anchors x tile) tape r.rs r.bs r.panels b g i)
    (fn : HashDependencies.Functional tape) (clean : ¬ AuthenticatedGraph.Alias tape)
    (keep : OrdinaryCalls.Keeps tape db) (sub : db ⊆ tape)
    (xs : List Word) (input : item.reading.input.val = JointFields.rowBits xs)
    (j : Live (src tile)) (u : ℕ)
    (checked : FrozenDecoder.Test (src tile) item.reading j.val.val
      (grid x (locate tile).role) (select data tile) u) :
    CausalEvaluation.Receipt route (fromBytes src) tape db
      ⟨(src tile).width,row files (locate tile) (src tile) j,PositionOrder.padded (src tile) xs⟩ u :=
  CatalogRows.row reg (layout reg h placed) enrolled observed accepted r item fn clean keep sub
    xs input j.val j.property _ _ u (represents reg h placed tile j) checked

end
end WeightRows
