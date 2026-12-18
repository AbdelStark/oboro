import RiceWindow

/-! PFOR and Rice restore the high part of a word at a selected
row. The low part must lie below the shift. -/
namespace PatchWords
open PackingWire
section
set_option maxHeartbeats 550000
set_option maxRecDepth 8192

variable {b : ByteArray} {i j k v x y m n p w base : Nat}
  {lows ix high out : Array Nat} {s t : Cursor}


def value (xs : Array Nat) (i : Nat) := xs[i]?.getD 0

def Bounded (xs : Array Nat) (k : Nat) :=
  ∀ i, i < xs.size → value xs i < 2^k

theorem plain (h : FixedPacking.Fields b p n k lows) : Bounded lows k := by
  intro i hi
  rw [value,Array.getElem?_eq_getElem hi]
  exact (h.get i (by rw [← h.size]; exact hi)).fits

theorem join (small : value lows j < 2^k) (a : Nat) :
    lows.modify j (· + (a <<< k)) = lows.modify j (· ||| (a <<< k)) := by
  refine Array.ext_getElem? fun r => ?_
  rw [Array.getElem?_modify,Array.getElem?_modify]
  split
  · subst r
    simp only [value] at small
    cases h : lows[j]? with
    | none => rfl
    | some t =>
      rw [h] at small
      change t < 2^k at small
      simp only [Option.map_some,Nat.add_comm t,Nat.or_comm t,
        Nat.shiftLeft_add_eq_or_of_lt small]
  · rfl

theorem finite (width : k ≤ 31) (source : v < 2^32) (add : base ≤ 8) :
    (v+base) <<< k < 2^64 := by
  rw [Nat.shiftLeft_eq]
  have h : v+base < 2^33 := by omega
  have cap : 2^k ≤ 2^31 := Nat.pow_le_pow_right (by decide) width
  exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ cap)
    (Nat.mul_lt_mul_of_pos_right h (by decide))

theorem bounded_or (prior : Bounded lows 32) (small : v < 2^32) (j : Nat) :
    Bounded (lows.modify j (· ||| v)) 32 := by
  intro i hi
  rw [Array.size_modify] at hi
  have h := prior i hi
  unfold value at *
  rw [Array.getElem?_modify,Array.getElem?_eq_getElem hi]
  rw [Array.getElem?_eq_getElem hi] at h
  split
  · exact Nat.or_lt_two_pow h small
  · exact h

def scatter (ix high : Array Nat) (k base : Nat) :
    Nat → Nat → Array Nat → Array Nat
  | 0,_,xs => xs
  | r+1,i,xs =>
    let top := (value high i + base) <<< k
    scatter ix high k base r (i+1) (xs.modify (value ix i) (· ||| top))

/-- The selected indices are all distinct. Rice uses the original
low values at escape rows even after the unary pass. -/
structure Valid (ix high : Array Nat) (k base len : Nat) : Prop where
  count : high.size = ix.size
  inside : ∀ i, i < ix.size → value ix i < len
  unique : ∀ i j, i < j → j < ix.size → value ix i ≠ value ix j
  fits : ∀ i, i < ix.size → (value high i + base) <<< k < 2^32

def row (ix high : Array Nat) (k base len i : Nat) (xs : Array Nat) :
    Read (ForInStep (Array Nat)) := do
  let j := ix[i]?.getD len
  guard (j < len)
  let top := (high[i]?.getD 0 + base) <<< k
  guard (top < 2^32)
  return .yield (xs.modify j (· + top))

theorem emit (h : Valid ix high k base n) (pos : i < ix.size)
    (low : value lows (value ix i) < 2^k) :
    row ix high k base n i lows =
      pure (.yield (lows.modify (value ix i) (· ||| ((value high i + base) <<< k)))) := by
  have inside := h.inside _ pos
  have top := h.fits _ pos
  unfold row
  have j : ix[i]?.getD n = value ix i := by
    simp [value,Array.getElem?_eq_getElem pos]
  simp only [j,inside,guard,↓reduceIte,pure_bind]
  change (do
    guard ((value high i + base) <<< k < 2^32)
    pure (.yield (lows.modify (value ix i) (· + ((value high i + base) <<< k)))) :
      Read (ForInStep (Array Nat))) = _
  rw [join low]
  simp [guard,top]

theorem walk (h : Valid ix high k base n)
    (steps : i+m = ix.size) (len : lows.size = n) (safe : Bounded lows 32)
    (bare : ∀ j, i ≤ j → j < ix.size → value lows (value ix j) < 2^k) :
    forIn (List.range' i m) lows (row ix high k base n) =
      pure (scatter ix high k base m i lows) ∧
    (scatter ix high k base m i lows).size = n ∧
    Bounded (scatter ix high k base m i lows) 32 := by
  induction m generalizing i lows with
  | zero => rw [scatter,List.range'_zero,List.forIn_nil]; exact ⟨rfl,len,safe⟩
  | succ m ih =>
    have pos : i < ix.size := by omega
    rw [scatter,List.range'_succ,List.forIn_cons,emit h pos (bare i (by omega) pos),pure_bind]
    refine ih (i := i+1) (by omega) (by rw [Array.size_modify,len])
      (bounded_or safe (h.fits _ pos) _) ?_
    intro j lt room
    have ne := h.unique i j lt room
    rw [value,Array.getElem?_modify,ite_eq_right ne]
    exact bare j (by omega) room

theorem correct (width : k+w ≤ 32) (ok : (fixed ix.size w).run s = some (high,t))
    (h : Valid ix high k base lows.size) (safe : Bounded lows 32)
    (bare : ∀ i, i < ix.size → value lows (value ix i) < 2^k) :
    (extend lows ix k w base).run s =
      some (scatter ix high k base ix.size 0 lows,t) ∧
    (scatter ix high k base ix.size 0 lows).size = lows.size ∧
    Bounded (scatter ix high k base ix.size 0 lows) 32 := by
  obtain ⟨loop,len,fit⟩ := walk (i := 0) (m := ix.size) h
    (Nat.zero_add _) rfl safe (fun i _ => bare i)
  refine ⟨?_,len,fit⟩
  have same : forIn [:ix.size] lows (row ix high k base lows.size) =
      pure (scatter ix high k base ix.size 0 lows) := by
    rw [Std.Legacy.Range.forIn_eq_forIn_range']
    simpa only [Std.Legacy.Range.size,Nat.add_sub_cancel,Nat.div_one,Nat.sub_zero] using loop
  simp only [extend,guard,width,ite_true,pure_bind,StateT.run_bind,ok,
    Option.bind_eq_bind,Option.bind]
  unfold row guard at same
  rw [same]
  rfl

theorem widen (h : Bounded lows k) (width : k ≤ 32) : Bounded lows 32 :=
  fun i hi => Nat.lt_of_lt_of_le (h i hi) (Nat.pow_le_pow_right (by decide) width)

/-- Both PFOR paths use base one and patch an unmodified low array.
The list or bitmap must supply distinct, in-bounds indices. -/
theorem pfor (width : k+w ≤ 32) (ok : (fixed ix.size w).run s = some (high,t))
    (h : Valid ix high k 1 lows.size) (low : Bounded lows k) :
    (extend lows ix k w 1).run s =
      some (scatter ix high k 1 ix.size 0 lows,t) ∧
    (scatter ix high k 1 ix.size 0 lows).size = lows.size ∧
    Bounded (scatter ix high k 1 ix.size 0 lows) 32 :=
  correct width ok h (widen low (by omega)) fun i hi => low _ (h.inside i hi)

end
end PatchWords
