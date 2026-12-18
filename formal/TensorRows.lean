import FourLayers

/-! Projection calls in logical weight order. Padding and tile boundaries
are properties of the lowering, not arguments to the caller. -/
namespace TensorRows
open CausalEvaluation (Edge Graph)
open TileMap (Role Tile count locate index total width k offset rows)
open FrozenDecoder (Source)
open RowBindings (Index)
open Bf16Grid (Word rounded)
open WeightRows (Files)
open CatalogRows (Live)
open ModelImage (Shape Image)
open ArchiveReplay (chain)
noncomputable section

set_option maxHeartbeats 850000
set_option exponentiation.threshold 512
set_option maxRecDepth 8192

variable {x : Image} {src : Fin 336 → Source} {t : Tile} {s : Source} {r : Role}

def cell (files : Files) (r : Role) (i : ℕ) (xs : List Word) (w : ℕ) : Edge :=
  ⟨w,fun l => if l.val < k r then (files r)[i*k r+l.val]?.getD 0 else 0,
    fun l => xs[l.val]?.getD 0⟩

def edge (files : Files) (r : Role) (xs : List Word) (i : Fin (total r)) :=
  cell files r i.val xs (width r)

theorem localRow (files : Files) (geom : Shape x t s) (j : Live s)
    (xs : List Word) :
    cell files t.role (offset t+j.val.val) xs (width t.role) =
      ⟨s.width,WeightRows.row files t s j,PositionOrder.padded s xs⟩ := by
  rw [← geom.bits]
  rfl

theorem packed (geom : Shape x t s) (i : ℕ) (a : offset t ≤ i)
    (b : i < offset t + rows t) : ∃ j : Live s, offset t+j.val.val = i := by
  have fit : i-offset t < s.rows := by rw [geom.height]; omega
  have bits : i-offset t < 2^(JointPrefix.zeros s.low ++ JointPrefix.zeros s.high).length := by
    have d := TileMap.dyadic t
    rw [List.length_append,JointPrefix.zeros,JointPrefix.zeros,List.length_replicate,
      List.length_replicate,geom.bottom,geom.top,d.2.2.2.1]
    exact lt_of_lt_of_le (by omega : i-offset t < rows t) d.2.1
  refine ⟨⟨⟨i-offset t,bits⟩,fit⟩,?_⟩
  change offset t + (i-offset t) = i
  omega

theorem locateRow {files : Files} (reg : WeightRows.Registered files x src)
    (xs : List Word) (i : Fin (total r)) :
    ∃ (q : Fin 336) (j : Live (src q)),
      (locate q).role = r ∧ offset (locate q)+j.val.val = i.val ∧
      edge files r xs i =
        ⟨(src q).width,WeightRows.row files (locate q) (src q) j,
          PositionOrder.padded (src q) xs⟩ := by
  obtain ⟨p,⟨a,b⟩,_⟩ := TileMap.covers r i
  let q := index ⟨r,p⟩
  have h : locate q = ⟨r,p⟩ := TileMap.left _
  have g := reg.shape q
  rw [h] at g
  obtain ⟨j,eq⟩ := packed g i.val a b
  refine ⟨q,j,by rw [h],by rw [h,eq],?_⟩
  rw [h,← localRow files g j xs,eq]
  rfl

def direct (files : Files) (r : Role) (xs : List Word) (i : Fin (total r)) :=
  ∑ l ∈ Finset.range (k r),
    Bf16Grid.value ((files r)[i.val*k r+l]?.getD 0) * Bf16Grid.value (xs[l]?.getD 0)

theorem dot (files : Files) (r : Role) (xs : List Word) (i : Fin (total r)) :
    (edge files r xs i).exact = rounded (direct files r xs i) := by
  have h : k r ≤ 2^width r := by unfold k width; split <;> decide
  let f := fun l : ℕ =>
    Bf16Grid.value (if l < k r then (files r)[i.val*k r+l]?.getD 0 else 0) *
      Bf16Grid.value (xs[l]?.getD 0)
  change rounded (∑ l : Fin (2^width r), f l.val) = _
  rw [Fin.sum_univ_eq_sum_range]
  congr 1
  rw [← Finset.sum_subset (Finset.range_mono h) (f := f) (by
    intro l _ no
    rw [Finset.mem_range] at no
    simp only [f,ite_eq_right no,show Bf16Grid.value 0 = 0 by decide,zero_mul])]
  apply Finset.sum_congr rfl
  intro l hl
  simp only [f,ite_eq_left (Finset.mem_range.mp hl)]

def word (u : ℕ) : Word := ⟨u%65536,by omega⟩

theorem finite {e : Edge} {u : ℕ} (a : e.exact = some u) :
    (word u).val = u ∧ Bf16Grid.exponent (word u) ≠ 255 := by
  unfold Edge.exact rounded BinaryRounding.finite at a
  split at a
  · have eq := Option.some.inj a
    unfold BinaryRounding.sign at eq
    unfold Bf16Grid.exponent word
    simp only
    split at eq <;> omega
  · contradiction

def read : List Edge → Graph (List Word)
  | [] => .finish []
  | e::es => .ask e fun u => chain (read es) fun ys => .finish (word u::ys)

theorem readRows {es : List Edge} {ys : List Word}
    (ev : CausalEvaluation.exact (read es) = some ys) :
    List.Forall₂ (fun e y => e.exact = some y.val ∧ Bf16Grid.exponent y ≠ 255) es ys := by
  induction es generalizing ys with
  | nil =>
    rw [read,CausalEvaluation.exact] at ev
    rw [← Option.some.inj ev]
    exact .nil
  | cons e es ih =>
    rw [read,CausalEvaluation.exact] at ev
    cases a : e.exact with
    | none => rw [a] at ev; contradiction
    | some u =>
      rw [a,Option.bind_some,FourLayers.bind] at ev
      cases b : CausalEvaluation.exact (read es) with
      | none => rw [b] at ev; contradiction
      | some zs =>
        rw [b,Option.bind_some,CausalEvaluation.exact] at ev
        rw [← Option.some.inj ev]
        exact .cons ⟨by rw [(finite a).1,a],(finite a).2⟩ (ih b)

def project (files : Files) (r : Role) (xs : List Word) : Graph (List Word) :=
  read ((List.finRange (total r)).map (edge files r xs))

def Exact (files : Files) (r : Role) (xs ys : List Word) :=
  ys.length = total r ∧ ∀ (i : ℕ) (hi : i < total r) (hy : i < ys.length),
    rounded (direct files r xs ⟨i,hi⟩) = some ys[i].val ∧ Bf16Grid.exponent ys[i] ≠ 255

theorem output {files : Files} {xs ys : List Word}
    (ev : CausalEvaluation.exact (project files r xs) = some ys) : Exact files r xs ys := by
  obtain ⟨len,point⟩ := List.forall₂_iff_get.mp
    (List.forall₂_map_left_iff.mp (readRows ev))
  rw [List.length_finRange] at len
  refine ⟨len.symm,fun i hi hy => ?_⟩
  have item := point i (by rw [List.length_finRange]; exact hi) hy
  rw [List.get_eq_getElem,List.getElem_finRange,List.get_eq_getElem,dot] at item
  exact item

theorem bindRow {tape : JointInputs.History} {s : ArchiveTape.Session src tape}
    {b : Fin 5} {q : Fin 336} {g : Fin 32} {i : Fin (PositionOrder.width g)}
    (item : ArchiveTape.Item s q b g i) (j : Live (src q)) (xs : List Word) (u : ℕ)
    (input : item.reading.input.val = JointFields.rowBits xs)
    (checked : FrozenDecoder.Test (src q) item.reading j.val.val
      (WeightRows.grid s.x (locate q).role) (CatalogWire.select s.data q) u) :
    xs.length = k (locate q).role ∧
    ArchiveTape.Answer s b (cell s.files (locate q).role
      (offset (locate q)+j.val.val) xs (width (locate q).role)) u := by
  have sh := s.placed.shape q
  rw [← sh.inner,localRow s.files sh j xs]
  exact ⟨(PositionOrder.words item xs input).1,.intro item j xs u input checked⟩

end
end TensorRows
