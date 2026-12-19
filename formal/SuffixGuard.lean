import Std

/-! A bytewise OR reduction over a complete suffix. -/
namespace SuffixGuard
section

theorem combined (x y : UInt8) :
    x ||| y = 0 ↔ x = 0 ∧ y = 0 := by
  simp only [← UInt8.toNat_inj, UInt8.toNat_or, UInt8.toNat_zero, Nat.or_eq_zero_iff]

def scan (b : ByteArray) : Nat → Nat → UInt8 → UInt8
  | 0, _, acc => acc
  | count + 1, i, acc => scan b count (i + 1) (acc ||| b[i]!)

theorem scanned (b : ByteArray) (count i : Nat) (acc : UInt8)
    (bound : i + count ≤ b.size) :
    scan b count i acc = 0 ↔
      acc = 0 ∧ ∀ j, i ≤ j → j < i + count → b[j]! = 0 := by
  induction count generalizing i acc with
  | zero =>
    rw [scan]
    exact ⟨fun h => ⟨h,fun _ _ _ => by omega⟩,fun h => h.1⟩
  | succ n ih =>
    rw [scan, ih (i+1) _ (by omega), combined]
    constructor
    · rintro ⟨⟨a,first⟩,rest⟩
      refine ⟨a,fun j lo hi => ?_⟩
      by_cases hj : i = j
      · exact hj ▸ first
      · exact rest j (by omega) (by omega)
    · rintro ⟨a,zeros⟩
      exact ⟨⟨a,zeros i (by omega) (by omega)⟩,fun j l h => zeros j (by omega) (by omega)⟩

def check (b : ByteArray) (rows kept width : Nat) : Bool :=
  0 < width && 0 < kept && kept ≤ rows && rows * width == b.size &&
    scan b (b.size - kept * width) (kept * width) 0 == 0

theorem checked (b : ByteArray) (rows kept width : Nat) :
    check b rows kept width = true ↔
      0 < width ∧ 0 < kept ∧ kept ≤ rows ∧ rows * width = b.size ∧
        ∀ j, kept * width ≤ j → j < b.size → b[j]! = 0 := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, and_assoc]
  refine and_congr_right fun _ => and_congr_right fun _ =>
    and_congr_right fun fit => and_congr_right fun size => ?_
  have h : kept * width ≤ b.size := size ▸ Nat.mul_le_mul_right width fit
  rw [scanned _ _ _ _ (by omega), Nat.add_sub_of_le h]
  simp

theorem omitted {b : ByteArray} {rows kept width : Nat}
    (ok : check b rows kept width = true)
    (r : Fin rows) (c : Fin width) (late : kept ≤ r.val) :
    b[r.val*width+c.val]! = 0 := by
  obtain ⟨_,_,_,size,zeros⟩ := (checked b rows kept width).mp ok
  have above := Nat.mul_le_mul_right width late
  have below := Nat.mul_le_mul_right width r.isLt
  rw [Nat.succ_mul] at below
  exact zeros _ (by omega) (by omega)

end
end SuffixGuard
