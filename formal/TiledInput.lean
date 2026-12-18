import SignedRows
import FrozenDecoder

/-! Transfer the sparse signed activation fold to every terminal column. -/
namespace TiledInput
open M31Tower SignedRows
open RowBindings (Index)
open PlaneBounds (Pair planes digit)
open CircleGenerator (eqRow)
open FrozenDecoder (Reading Source pair)
noncomputable section
set_option maxHeartbeats 740000
set_option maxRecDepth 8192

variable (s : Source) (rows : List Reading) (pos : List E16) (z : E16)

def window (p : ℕ) (j : Index s.width) :=
  ((rows[p]?).map (fun r => pair s r j)).getD FrozenDecoder.blank

def wire (p : Index pos.length) (a : Fin 8) (j : Index s.width) : E16 :=
  digit (window s rows p.val j) a

def queued (j : Index s.width) :=
  List.ofFn fun i : Fin rows.length => (eqRow pos i.val, pair s (rows.get i) j)

def material (j : Index s.width) :=
  if j.val < s.k then reduce (entries z (queued s rows pos j)) else 0

theorem unused (p : Index pos.length) (a : Fin 8) (j : Index s.width)
    (out : rows.length ≤ p.val) : wire s rows pos p a j = 0 := by
  simp [wire,window,List.getElem?_eq_none out,FrozenDecoder.blank,digit]

theorem padded (p : Index pos.length) (a : Fin 8) (j : Index s.width)
    (out : s.k ≤ j.val) : wire s rows pos p a j = 0 := by
  unfold wire window
  cases h : rows[p.val]? with
  | none => simp [FrozenDecoder.blank,digit]
  | some r =>
    change ((planes (pair s r) a j : ℤ) : E16) = 0
    rw [FrozenDecoder.padding s r j a out,Int.cast_zero]

theorem live (j : Index s.width) (cap : rows.length ≤ 5*32*32) :
    reduce (entries z (queued s rows pos j)) =
      ∑ i : Fin rows.length, eqRow pos i.val *
        ∑ a : Fin 8, z^a.val * (digit (pair s (rows.get i) j) a : E16) := by
  rw [activated _ _ (by simpa only [queued,List.length_ofFn]),queued,List.map_ofFn,List.sum_ofFn]
  simp only [Function.comp_def,activation]

/-- Only the coordinates for real positions are actually visited. -/
theorem whole (j : Index s.width) (cap : rows.length ≤ 5*32*32)
    (room : rows.length ≤ 2^pos.length) :
    material s rows pos z j = ∑ p, eqRow pos p.val *
      ∑ a : Fin 8, z^a.val * wire s rows pos p a j := by
  by_cases used : j.val < s.k
  · rw [material,ite_eq_left used,live s rows pos z j cap]
    let e : Fin rows.length → Index pos.length := fun i => ⟨i.val,lt_of_lt_of_le i.isLt room⟩
    have inj : Function.Injective e := fun _ _ h => Fin.ext (congrArg (fun x : Index pos.length => x.val) h)
    apply Fintype.sum_of_injective e inj
    · intro p outside
      have out : rows.length ≤ p.val := le_of_not_gt fun h =>
        outside ⟨⟨p.val,h⟩,Fin.ext rfl⟩
      simp only [unused s rows pos p _ j out,mul_zero,Finset.sum_const_zero]
    · intro i
      simp only [wire,window,e,List.getElem?_eq_getElem i.isLt,Option.map_some,
        Option.getD_some,List.get_eq_getElem]
  · simp only [material,ite_eq_right used,padded s rows pos _ _ j (le_of_not_gt used),
      mul_zero,Finset.sum_const_zero]

def columns (lo : List E16) (i : Index (s.width + lo.length)) :=
  let ij := (ProductReplay.columns lo.length s.width).symm i
  eqRow lo ij.1.val * material s rows pos z ij.2

theorem terminal (lo : List E16) (cap : rows.length ≤ 5*32*32)
    (room : rows.length ≤ 2^pos.length) :
    columns s rows pos z lo = ProductReplay.vector lo pos z (wire s rows pos) := by
  funext i
  simp only [columns,ProductReplay.vector,whole s rows pos z _ cap room]

theorem same (h : pos.length = 13) (i : Index pos.length) (a : Fin 8) (j : Index s.width) :
    wire s rows pos i a j =
      (DecodedProjection.model (FrozenDecoder.table s rows)).inputs
        ⟨i.val,by change i.val < 2^13; rw [← h]; exact i.isLt⟩ a j := by
  change _ = (digit (((rows[i.val]?).map (pair s)).getD (fun _ => FrozenDecoder.blank) j) a : E16)
  unfold wire window
  cases rows[i.val]? <;> rfl

end
end TiledInput
