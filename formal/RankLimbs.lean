import RankWords
import ReceiverSchedules
import RankedFactors

/-! Exact terminal values reconstructed after local rank accumulation. -/
namespace RankLimbs
open M31Tower SignedRows RankWords
open RowBindings (Index)
noncomputable section
set_option maxHeartbeats 650000
set_option maxRecDepth 8192

def atRow (a : Array UInt16) (i : ℕ) := (a[i]?).getD 0

def entries (a : Array UInt16) (w : ℕ → E16) (j : Fin 16) : List RankWords.Entry :=
  (List.range a.size).map fun i => (atRow a i, UInt32.ofNat (limb j (w i)).val)

def wide (a : Array UInt16) (w : ℕ → E16) (k u : ℕ) (j : Fin 16) :=
  ((scatter k (entries a w j))[u]?).getD 0

def value (a : Array UInt16) (w : ℕ → E16) (k u : ℕ) :=
  FieldDraw.join fun j => (MersenneWords.new64 (wide a w k u j).toNat : F)

theorem word (j : Fin 16) (w : E16) :
    (UInt32.ofNat (limb j w).val).toNat = (limb j w).val := by
  exact Nat.mod_eq_of_lt ((narrow j w).trans (by decide : 2^31 < 2^32))

theorem exact (a : Array UInt16) (w : ℕ → E16) {k u : ℕ}
    (cap : a.size ≤ 8192) (slot : u < k) :
    value a w k u =
      ∑ i ∈ Finset.range a.size, if (atRow a i).toNat = u then w i else 0 := by
  rw [value,← FieldDraw.rejoin (∑ i ∈ Finset.range a.size,
    if (atRow a i).toNat = u then w i else 0)]
  apply congrArg FieldDraw.join
  funext j
  have canon : canonical (entries a w j) := by
    intro e mem
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp mem
    rw [word]
    exact ZMod.val_lt _
  obtain ⟨z,hit,equal,bound⟩ := RankWords.total canon (by simpa [entries] using cap) slot
  change (MersenneWords.new64 (wide a w k u j).toNat : F) = limb j _
  rw [wide,hit,Option.getD_some,(MersenneWords.from64 z.toNat
    (bound.trans (by decide))).2.2,ZMod.natCast_mod,equal,entries,List.map_map,
    Nat.cast_list_sum,List.map_map,← List.sum_toFinset _ List.nodup_range,
    List.toFinset_range,map_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [Function.comp_apply,RankWords.take,word]
  split <;> simp

open Finset

def dot (a : Array UInt16) (k : ℕ) (w m : ℕ → E16) :=
  ∑ u ∈ range k, m u * value a w k u

theorem distribute (a : Array UInt16) (k : ℕ) (w m : ℕ → E16)
    (cap : a.size ≤ 8192) (valid : ∀ i, i < a.size → (atRow a i).toNat < k) :
    dot a k w m = ∑ i ∈ range a.size, m (atRow a i).toNat * w i := by
  unfold dot
  have step : ∀ u ∈ range k, m u * value a w k u =
      ∑ i ∈ range a.size, if (atRow a i).toNat = u then m u * w i else 0 := by
    intro u hu
    rw [exact a w cap (mem_range.mp hu),mul_sum]
    simp only [mul_ite,mul_zero]
  rw [sum_congr rfl step,sum_comm]
  exact sum_congr rfl fun i h => by simp [valid _ (mem_range.mp h)]

theorem padded {n : ℕ} (a : Array UInt16) (k : ℕ) (w : Index n → E16)
    (m : ℕ → E16) (mult : Index n → E16) (cap : a.size ≤ 8192) (extent : a.size ≤ 2^n)
    (valid : ∀ i, i < a.size → (atRow a i).toNat < k)
    (agree : ∀ i : Index n, i.val < a.size → m (atRow a i.val).toNat = mult i) :
    dot a k (RankedRows.full w) m =
      ∑ i : Index n, mult i * (if i.val < a.size then w i else 0) := by
  rw [distribute a k _ m cap valid]
  let f := fun i => m (atRow a i).toNat * (if i < a.size then RankedRows.full w i else 0)
  rw [sum_subset_zero_on_sdiff (g := f) (range_mono extent) (by
        intro i h
        simp [f,show ¬i < a.size from mt mem_range.mpr (mem_sdiff.mp h).2])
      (by intro i h; simp [f,mem_range.mp h]),← Fin.sum_univ_eq_sum_range f]
  refine sum_congr rfl fun i _ => ?_
  have eq : Fin.ofNat (2^n) i.val = i :=
    Fin.ext ((Fin.val_ofNat _ _).trans (Nat.mod_eq_of_lt i.isLt))
  by_cases live : i.val < a.size
  · simp only [f,agree i live,RankedRows.full,eq]
  · simp [f,live]

end
end RankLimbs
