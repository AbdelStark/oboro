import WordDot

/-! Build the two block sizes of Ext16M31::dot from the input length.
Every load is in bounds. No separate coverage premise is required. -/
namespace WordSlices
open M31Tower (E16)
open WordDot (Batch Pair)
noncomputable section
set_option maxHeartbeats 650000
set_option maxRecDepth 8192

variable {α : Type}

def part (n : ℕ) (xs : List α) (i : Fin (xs.length / n * n)) :=
  xs[i.val]'(lt_of_lt_of_le i.isLt (Nat.div_mul_le_self xs.length n))

def blocks (n : ℕ) (xs : List α) : List (Fin n → α) :=
  List.ofFn fun i : Fin (xs.length / n) => fun j =>
    part n xs ⟨i.val * n + j.val,
      (Nat.add_lt_add_left j.isLt _).trans_le (by
        rw [← Nat.succ_mul]
        exact Nat.mul_le_mul_right _ i.isLt)⟩

theorem size (n : ℕ) (xs : List α) : (blocks n xs).length = xs.length / n :=
  List.length_ofFn

theorem initial (n : ℕ) (xs : List α) :
    (blocks n xs).flatMap List.ofFn = xs.take (xs.length / n * n) := by
  have eq : List.ofFn (part n xs) = xs.take (xs.length / n * n) := by
    refine List.ext_getElem ?_ ?_
    · rw [List.length_ofFn,List.length_take,min_eq_left (Nat.div_mul_le_self _ _)]
    · intro i _ _
      rw [List.getElem_ofFn,List.getElem_take]
      rfl
  rw [← eq,List.ofFn_mul,blocks,List.flatMap_def,List.map_ofFn]
  rfl

def rest (n : ℕ) (xs : List α) := xs.drop (xs.length / n * n)

theorem covered (n : ℕ) (xs : List α) :
    (blocks n xs).flatMap List.ofFn ++ rest n xs = xs := by
  rw [initial,rest,List.take_append_drop]

theorem length (n : ℕ) (xs : List α) : (rest n xs).length = xs.length % n := by
  rw [rest,List.length_drop,Nat.mod_eq_sub_mul_div,Nat.mul_comm n]

/-- The nonempty remainder after the four-pair chunks contributes once. -/
def scalar (xs : List α) :=
  (blocks 4 xs).map List.ofFn ++ if (rest 4 xs).length = 0 then [] else [rest 4 xs]

theorem rejoin (xs : List α) : (scalar xs).flatten = xs := by
  rw [scalar,List.flatten_append,← List.flatMap_def]
  split
  · next h =>
      have empty := List.length_eq_zero_iff.mp h
      simpa only [empty,List.flatten_nil] using covered 4 xs
  · simpa only [List.flatten_cons,List.flatten_nil,List.append_nil] using covered 4 xs

theorem lengths (xs : List α) :
    (scalar xs).map List.length = List.replicate (xs.length / 4) 4 ++
      if xs.length % 4 = 0 then [] else [xs.length % 4] := by
  rw [scalar,List.map_append,List.map_map,length]
  have four : (List.length ∘ List.ofFn) = fun _ : Fin 4 → α => 4 := by
    funext x
    exact List.length_ofFn
  rw [four,List.map_const',size]
  split <;> simp only [List.map_nil,List.map_cons,length]

theorem few (xs : List α) (h : xs.length < 16) : (scalar xs).length ≤ 4 := by
  rw [scalar,List.length_append,List.length_map,size]
  split <;> simp only [List.length_cons,List.length_nil] <;> omega

theorem small (xs : List α) : ∀ t ∈ scalar xs, t.length ≤ 4 := by
  intro t ht
  rw [scalar,List.mem_append] at ht
  rcases ht with left | right
  · obtain ⟨x,_,rfl⟩ := List.mem_map.mp left
    exact List.length_ofFn.le
  · split at right
    · contradiction
    · rw [List.mem_singleton] at right
      rw [right,length]
      omega

def dot (xs : List Pair) : E16 :=
  ExtProduct.decode (WordDot.finish (blocks 16 xs) (scalar (rest 16 xs)))

theorem exactDot (xs : List Pair) :
    dot xs = (xs.map fun p => p.1 * p.2).sum := by
  have short : (rest 16 xs).length < 16 := by rw [length]; omega
  apply WordDot.exact_dot _ _ (few _ short) (small _)
  rw [rejoin,covered]

theorem fifteen (v : Fin 15 → Pair) :
    blocks 16 (List.ofFn v) = [] ∧
    (scalar (rest 16 (List.ofFn v))).map List.length = [4,4,4,3] ∧
    dot (List.ofFn v) = ∑ i, (v i).1 * (v i).2 := by
  constructor
  · rw [← List.length_eq_zero_iff,size,List.length_ofFn]
  constructor
  · rw [lengths,length,List.length_ofFn]
    rfl
  · rw [exactDot,List.map_ofFn,List.sum_ofFn]
    rfl

end
end WordSlices
