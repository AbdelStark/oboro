import WordDot
import FieldDraw
import PlaneBounds

/-! Signed accumulation in the public row and activation folds. -/
namespace SignedRows
open M31Tower FieldDraw
noncomputable section
set_option maxHeartbeats 420000
set_option maxRecDepth 8192

abbrev Max := 9223372036854775807
abbrev Entry := E16 × ℤ

def fromSigned (z : ℤ) : F :=
  let v : F := MersenneWords.new64 z.natAbs
  if z < 0 then -v else v

theorem signed (z : ℤ) (size : z.natAbs ≤ Max+1) : fromSigned z = (z : F) := by
  have fit : z.natAbs < MersenneWords.D := lt_of_le_of_lt size (by decide)
  unfold fromSigned
  rw [(MersenneWords.from64 _ fit).2.2,ZMod.natCast_mod]
  cases z <;> simp

def limb (i : Fin 16) : E16 →+ F where
  toFun x := FieldDraw.split x i
  map_zero' := by fin_cases i <;> rfl
  map_add' x y := by fin_cases i <;> rfl

theorem narrow (i : Fin 16) (x : E16) : (limb i x).val < 2^31 := by
  exact lt_trans (ZMod.val_lt _) (by decide)

def term (i : Fin 16) (v : Entry) : ℤ := ((limb i v.1).val : ℤ) * v.2
def wide (i : Fin 16) (xs : List Entry) : ℤ := (xs.map (term i)).sum
def result (xs : List Entry) := (xs.map fun v => v.1 * (v.2 : E16)).sum
def reduce (xs : List Entry) := FieldDraw.join fun i => fromSigned (wide i xs)

theorem row (i : Fin 16) (v : Entry) :
    (term i v : F) = limb i (v.1 * (v.2 : E16)) := by
  rw [← zsmul_eq_mul',map_zsmul,zsmul_eq_mul',term,Int.cast_mul,Int.cast_natCast,
    ZMod.natCast_zmod_val]

theorem exact (xs : List Entry) (fit : ∀ i, (wide i xs).natAbs ≤ Max) :
    reduce xs = result xs := by
  rw [reduce,← FieldDraw.rejoin (result xs)]
  apply congrArg FieldDraw.join
  funext i
  rw [signed _ ((fit i).trans (Nat.le_succ Max))]
  change ((wide i xs : ℤ) : F) = limb i (result xs)
  rw [wide,result,map_list_sum,Int.cast_list_sum,List.map_map,List.map_map]
  simp only [Function.comp_def,row]

def unitCost (largest : ℕ) := (p-1)*largest

def chunk (largest count : ℕ) := min (Max / unitCost largest) count

theorem product (i : Fin 16) (v : Entry) (m : ℕ) (h : v.2.natAbs ≤ m) :
    (term i v).natAbs ≤ unitCost m := by
  rw [term,Int.natAbs_mul,Int.natAbs_natCast]
  exact Nat.mul_le_mul (Nat.le_sub_one_of_lt (ZMod.val_lt _)) h

theorem chunk_live (m n : ℕ) (nz : 0 < m) (i32 : m ≤ 2^31) (more : 0 < n) :
    unitCost m ≤ Max ∧ 0 < chunk m n := by
  have pos : 0 < unitCost m := Nat.mul_pos (by decide) nz
  have safe : unitCost m ≤ Max := (Nat.mul_le_mul_left (p-1) i32).trans (by decide)
  exact ⟨safe,lt_min (Nat.div_pos safe pos) more⟩

theorem magnitude (i : Fin 16) (xs : List Entry) (m : ℕ) (h : ∀ t ∈ xs, t.2.natAbs ≤ m) :
    (wide i xs).natAbs ≤ xs.length*unitCost m := by
  induction xs with
  | nil => simp [wide]
  | cons a xs ih =>
    rw [wide,List.map_cons,List.sum_cons,List.length_cons,Nat.succ_mul,Nat.add_comm (xs.length*unitCost m)]
    exact (Int.natAbs_add_le _ _).trans (Nat.add_le_add (product _ _ m (h a (by simp)))
      (ih fun t ht => h t (List.mem_cons_of_mem _ ht)))

theorem safe (xs : List Entry) (m n : ℕ) (h : ∀ t ∈ xs, t.2.natAbs ≤ m)
    (len : xs.length ≤ chunk m n) (i : Fin 16) : (wide i xs).natAbs ≤ Max := by
  apply (magnitude i xs m h).trans
  by_cases pos : 0 < unitCost m
  · exact (Nat.le_div_iff_mul_le pos).mp (len.trans (min_le_left _ _))
  · simp [Nat.eq_zero_of_not_pos pos]

theorem prefix_fit (xs more : List Entry) (m n : ℕ) (h : ∀ t ∈ xs++more, t.2.natAbs ≤ m)
    (len : (xs++more).length ≤ chunk m n) (i : Fin 16) : (wide i xs).natAbs ≤ Max :=
  safe xs m n (fun t a => h t (List.mem_append.mpr (Or.inl a)))
    ((by simp : xs.length ≤ (xs++more).length).trans len) i

theorem zero (xs : List Entry) (h : ∀ t ∈ xs, t.2.natAbs ≤ 0) : result xs = 0 := by
  apply List.sum_eq_zero
  intro e mem
  obtain ⟨t,ht,rfl⟩ := List.mem_map.mp mem
  have z := h t ht
  simp [show t.2 = 0 by omega]

/-- At each chunk boundary, convert and reset all 16 accumulators. -/
theorem folded (blocks : List (List Entry)) (m n : ℕ)
    (h : ∀ a ∈ blocks, ∀ t ∈ a, t.2.natAbs ≤ m)
    (size : ∀ a ∈ blocks, a.length ≤ chunk m n) :
    (blocks.map reduce).sum = result blocks.flatten := by
  induction blocks with
  | nil => simp [result]
  | cons a bs ih =>
    rw [List.map_cons,List.sum_cons,exact _ (safe _ m n (h a (by simp)) (size a (by simp))),
      ih (fun b hb => h b (List.mem_cons_of_mem _ hb))
        (fun b hb => size b (List.mem_cons_of_mem _ hb))]
    simp [result]

open PlaneBounds (Pair digit sign)

def lower (t : Pair) : ℤ := sign t * (t.bits%128 : ℕ)
def upper (t : Pair) : ℤ := sign t * (t.bits/128 : ℕ)
def two (z w : E16) (t : Pair) : List Entry :=
  [(w*z^t.start.val,lower t), (w*z^(t.start.val+1),upper t)]

theorem digits (t : Pair) : (lower t).natAbs ≤ 127 ∧ (upper t).natAbs ≤ 127 := by
  have h := t.small
  cases b : t.neg <;> simp [lower,upper,sign,b] <;> omega

theorem at_end (z w : E16) (t : Pair) (nil : t.bits/128 = 0) :
    result (two z w t) = result [(w*z^t.start.val,lower t)] := by
  simp [result,two,upper,nil]

theorem single (z : E16) (n : ℕ) (u : ℤ) (fits : n < 8 ∨ u = 0) :
    (∑ a : Fin 8, z^a.val * ((if a.val = n then u else 0 : ℤ) : E16)) = z^n * u := by
  rcases fits with h|rfl
  · rw [Finset.sum_eq_single (⟨n,h⟩ : Fin 8)]
    · simp
    · intro a _ ne
      rw [ite_eq_right (fun he => ne (Fin.ext he)),Int.cast_zero,mul_zero]
    · simp
  · simp

theorem sparse (z w : E16) (t : Pair) :
    result (two z w t) = w * ∑ a : Fin 8, z^a.val*(digit t a : E16) := by
  have fit : t.start.val+1 < 8 ∨ upper t = 0 := by
    rcases t.fits with h|h
    · exact .inl h
    · simp [upper,h]
  simp only [digit,Int.cast_add,mul_add,Finset.sum_add_distrib]
  have lo := single z t.start.val (lower t) (.inl t.start.isLt)
  have hi := single z _ (upper t) fit
  unfold lower at lo
  unfold upper at hi
  rw [lo,hi]
  simp only [result,two,lower,upper,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,
    add_zero,mul_assoc]

abbrev Item := E16 × Pair
def entries (z : E16) (rows : List Item) := rows.flatMap (fun x => two z x.1 x.2)
def activation (z : E16) (x : Item) :=
  x.1 * ∑ a : Fin 8, z^a.val*(digit x.2 a : E16)

theorem entries_ok (z : E16) (rows : List Item) :
    (entries z rows).length = rows.length*2 ∧ ∀ x ∈ entries z rows, x.2.natAbs ≤ 127 := by
  induction rows with
  | nil => simp [entries]
  | cons a xs ih =>
    rw [entries,List.flatMap_cons]
    simp only [entries] at ih
    constructor
    · rw [List.length_append,ih.1,List.length_cons,Nat.succ_mul]
      change 2 + _ = _
      exact Nat.add_comm _ _
    · simp only [two,List.cons_append,List.nil_append,List.forall_mem_cons]
      exact ⟨(digits a.2).1,(digits a.2).2,ih.2⟩

theorem activation_fit (z : E16) (rows : List Item) (size : rows.length ≤ 5*32*32)
    (xs more : List Entry) (incl : xs++more = entries z rows) (i : Fin 16) :
    (wide i xs).natAbs ≤ Max := by
  have ok := entries_ok z rows
  rw [← incl] at ok
  have : xs.length ≤ 5*32*32*2 := by rw [List.length_append] at ok; omega
  exact safe xs 127 (5*32*32*2)
    (fun x h => ok.2 x (List.mem_append.mpr (Or.inl h)))
    (this.trans (by decide)) i

theorem pieces (a b : List Entry) : result (a++b) = result a + result b := by
  simp [result]

theorem activated (z : E16) (rows : List Item) (size : rows.length ≤ 5*32*32) :
    reduce (entries z rows) = (rows.map (activation z)).sum := by
  rw [exact _ (activation_fit _ rows size _ [] (List.append_nil _))]
  induction rows with
  | nil => simp [result,entries]
  | cons a xs ih =>
    have h := ih (by simp at size; omega)
    rw [List.map_cons,List.sum_cons,← h]
    rw [entries,List.flatMap_cons]
    change result (two z a.1 a.2 ++ entries z xs) = _
    rw [pieces,sparse,activation]

end
end SignedRows
