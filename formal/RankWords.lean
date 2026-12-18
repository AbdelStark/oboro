import Std

/-! One component of the indexed terminal's local rank sums. -/
namespace RankWords

set_option maxHeartbeats 450000

abbrev Entry := UInt16 × UInt32

def add (s : Array UInt64) (e : Entry) := s.modify e.1.toNat (· + e.2.toUInt64)

def scatter (k : Nat) (xs : List Entry) : Array UInt64 :=
  xs.foldl add (Array.replicate k 0)

def take (u : Nat) (e : Entry) := if e.1.toNat = u then e.2.toNat else 0

def canonical (xs : List Entry) := ∀ e ∈ xs, e.2.toNat < 2147483647

theorem limit {xs : List Entry} (ok : canonical xs) (u : Nat) :
    (xs.map (take u)).sum ≤ xs.length * 2147483646 := by
  induction xs with
  | nil => simp
  | cons a xs ih =>
    have fit : take u a ≤ 2147483646 := by
      have := ok a (by simp)
      unfold take
      split <;> omega
    have := ih (fun e h => ok e (by simp [h]))
    rw [List.map_cons,List.sum_cons,List.length_cons,Nat.succ_mul]
    omega

theorem size (xs : List Entry) (s : Array UInt64) :
    (xs.foldl add s).size = s.size := by
  induction xs generalizing s with
  | nil => rfl
  | cons a xs ih => rw [List.foldl_cons,ih,add,Array.size_modify]

theorem read (xs : List Entry) (s : Array UInt64) (u : Nat) (x : UInt64)
    (start : s[u]? = some x) (safe : x.toNat + (xs.map (take u)).sum < 2^64) :
    ∃ z, (xs.foldl add s)[u]? = some z ∧ z.toNat = x.toNat + (xs.map (take u)).sum := by
  induction xs generalizing s x with
  | nil => exact ⟨x,start,by simp⟩
  | cons e xs ih =>
    rw [List.map_cons,List.sum_cons,← Nat.add_assoc] at safe
    rw [List.map_cons,List.sum_cons,← Nat.add_assoc,List.foldl_cons]
    by_cases hit : e.1.toNat = u
    · have eq : (x + e.2.toUInt64).toNat = x.toNat + take u e := by
        rw [UInt64.toNat_add,UInt32.toNat_toUInt64]
        rw [take,ite_eq_left hit] at safe ⊢
        exact Nat.mod_eq_of_lt (by omega)
      rw [← eq] at safe ⊢
      exact ih (add s e) _ (by simp [add,Array.getElem?_modify,start,hit]) safe
    · rw [take,ite_eq_right hit,Nat.add_zero] at safe ⊢
      exact ih (add s e) x (by simp [add,Array.getElem?_modify,start,hit]) safe

theorem total {k u : Nat} {xs : List Entry} (ok : canonical xs)
    (count : xs.length ≤ 8192) (slot : u < k) :
    ∃ z, (scatter k xs)[u]? = some z ∧ z.toNat = (xs.map (take u)).sum ∧ z.toNat < 2^44 := by
  have tight : (xs.map (take u)).sum < 2^44 := by
    have := limit ok u
    omega
  obtain ⟨z,hit,value⟩ := read xs (Array.replicate k 0) u 0
    (by simp [slot]) (by simp; omega)
  simp only [UInt64.toNat_zero,Nat.zero_add] at value
  exact ⟨z,hit,value,value.symm ▸ tight⟩

end RankWords
