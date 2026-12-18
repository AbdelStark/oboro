import PatchBitmap
import MaskIterator

/-! Recover the bit scan of every PFOR bitmap from the ordered
indices emitted by bytewise trailing-zero operations. -/
namespace BitmapBytes
open BitWindow MaskIterator PatchBitmap
noncomputable section
set_option maxHeartbeats 550000
set_option maxRecDepth 8192

variable {b : ByteArray} {i j k v n p q e o m w fuel : ℕ} {ls : List ℕ}


def enumerate : ℕ → ℕ → Option (List ℕ)
  | 0,m => if m = 0 then some [] else none
  | fuel+1,m =>
    if m = 0 then some []
    else (enumerate fuel (m &&& (m-1))).map (m.trailingZeros :: ·)

theorem loop (ok : Lists m ls) (len : ls.length ≤ fuel) :
    enumerate fuel m = some ls := by
  induction ls generalizing fuel m with
  | nil =>
    have zero : m = 0 := by
      by_contra ne
      have := (ok.bits _).mp (Nat.testBit_trailingZeros ne)
      simp at this
    subst m
    cases fuel <;> simp [enumerate]
  | cons i rest ih =>
    obtain ⟨index,bits⟩ := MaskIterator.step ok
    have ne : m ≠ 0 := by
      intro eq
      have hit := (ok.bits i).mpr (by simp)
      simp [eq] at hit
    cases fuel with
    | zero => simp at len
    | succ next =>
      simp only [List.length_cons] at len
      rw [enumerate,ite_eq_right ne,index,ih bits (by omega)]
      rfl

theorem single (small : m < 2^w) (width : w ≤ 8) :
    enumerate 8 m = some ((List.range w).filter (fun j => m.testBit j)) := by
  apply loop
  · refine ⟨List.pairwise_lt_range.filter _,fun j => ?_⟩
    rw [List.mem_filter,List.mem_range]
    exact ⟨fun on => ⟨below small _ on,on⟩,And.right⟩
  · exact (List.length_filter_le _ _).trans (by simpa using width)

def data (b : ByteArray) (i : ℕ) := (b.data[i]?.getD 0).toNat

def collect (b : ByteArray) (p : ℕ) : ℕ → Option (List ℕ)
  | 0 => some []
  | i+1 => do
    let a ← collect b p i
    let js ← enumerate 8 (data b (p+i))
    return a ++ js.map (fun j => 8*i+j)

theorem part (width : w ≤ 8) :
    (selected b (8*p) (8*i+w)).toList =
      (selected b (8*p) (8*i)).toList ++
      ((List.range w).filter (fun j => (data b (p+i)).testBit j)).map (fun j => 8*i+j) := by
  simp only [selected,List.toList_toArray,List.range_add,List.filter_append,List.filter_map]
  have eq : (List.range w).filter ((fun j => bit b (8*p+j)) ∘ (fun j => 8*i+j)) =
      (List.range w).filter (fun j => (data b (p+i)).testBit j) := by
    refine List.filter_congr fun j hj => ?_
    have lt := List.mem_range.mp hj
    simp only [Function.comp_apply,bit,data]
    rw [show (8*p+(8*i+j))/8=p+i by omega,show (8*p+(8*i+j))%8=j by omega]
  rw [eq]

theorem gather (pad : n%8 = 0 ∨ data b (p+n/8) >>> (n%8) = 0)
    (room : i ≤ (n+7)/8) :
    collect b p i = some (selected b (8*p) (min n (8*i))).toList := by
  induction i with
  | zero => simp [collect,selected]
  | succ i ih =>
    let w := min (n-8*i) 8
    have cap : w ≤ 8 := by unfold w; omega
    have small : data b (p+i) < 2^w := by
      by_cases last : n < 8*(i+1)
      · have idx : i = n/8 := by omega
        have endAt : w = n%8 := by unfold w; omega
        have blank := pad.resolve_left (by omega)
        rw [idx,endAt]
        rw [Nat.shiftRight_eq_div_pow,Nat.div_eq_zero_iff_lt (Nat.two_pow_pos _)] at blank
        exact blank
      · rw [show w=8 by unfold w; omega]
        exact UInt8.toNat_lt _
    have prev := ih (by omega)
    rw [show min n (8*i) = 8*i by omega] at prev
    rw [show min n (8*(i+1)) = 8*i+w by unfold w; omega,part cap,collect,
      prev,single small cap]
    rfl

theorem decoded (pad : n%8 = 0 ∨ data b (p+n/8) >>> (n%8) = 0) :
    collect b p ((n+7)/8) = some (selected b (8*p) n).toList := by
  have full := gather pad (Nat.le_refl _)
  rw [Nat.min_eq_left (by omega)] at full
  exact full

end
end BitmapBytes
