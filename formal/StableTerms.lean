import RotaryWords
import SoftmaxRatio

/-! Stable BF16 softmax. Use the first admitted exponential magnitude
for every negative, unclamped shift. -/
namespace StableTerms
open Bf16Grid (Word value exponent magnitude shift negative)
open ProjectionBlock (Vec)
open TensorRows (word)
open SoftmaxSum (Valid)
open SoftmaxRatio (normalized words)
open ResidualAdd (double)
open DirectBF16 (convert)
noncomputable section

set_option maxHeartbeats 850000
set_option exponentiation.threshold 800
set_option maxRecDepth 8192

variable {xs : Vec} {peak : Word} {s : List ℕ}

abbrev Table := Word → Option (ℕ × ℕ)

def gap (peak x : Word) := double ((value x - value peak).natAbs * 2^133)

def representative (table : Table) (peak x : Word) : Option ℕ :=
  if value x = value peak then some 16256
  else if 2^273 ≤ gap peak x then some 0
  else (convert true (gap peak x)).bind fun a => (table (word a)).map Prod.fst

theorem maximal (table : Table) (x : Word) (eq : value x = value peak) :
    representative table peak x = some 16256 := by
  rw [representative,ite_eq_left eq]

theorem same {a b : Word} (eq : value a = value b) (table : Table) :
    representative table a = representative table b := by
  funext x
  simp only [representative,gap,eq]
  rfl

theorem shiftWord (x : Word) (lt : value x < value peak) :
    convert true (gap peak x) = BinaryRounding.finite
      (true,BinaryRounding.rank ((value x-value peak).natAbs * 2^133)) := by
  let y := RotaryWords.negate peak
  have neg : value y = -value peak := (RotaryWords.flip peak).2.2.2.2
  have s : ResidualAdd.sign x y = true := by
    have q : value x + value y < 0 := by omega
    rw [ResidualAdd.signedZero,decide_eq_true q]
    rfl
  have e := ResidualAdd.residual x y
  rw [s,ResidualAdd.actual,ResidualAdd.actual,← add_mul,neg,← sub_eq_add_neg,
    Int.natAbs_mul,Int.natAbs_pow] at e
  exact e

theorem choice {table : Table} {x : Word} {z : ℕ}
    (lt : value x < value peak) (small : gap peak x < 2^273)
    (ev : representative table peak x = some z) :
    ∃ a b, BinaryRounding.finite
      (true,BinaryRounding.rank ((value x-value peak).natAbs * 2^133)) = some a ∧
      table (word a) = some (z,b) := by
  rw [representative,ite_eq_right lt.ne,ite_eq_right (not_le.mpr small),shiftWord x lt,
    Option.bind_eq_some_iff] at ev
  obtain ⟨a,p,q⟩ := ev
  cases h : table (word a) with
  | none => rw [h] at q; contradiction
  | some v =>
    rw [h] at q
    cases q
    exact ⟨a,v.2,p,h⟩

def terms (table : Table) (xs : Vec) : Option (List ℕ) := do
  let m ← xs.argmax value
  xs.mapM (representative table m)

theorem observed {table : Table} (ev : terms table xs = some s) :
    ∃ m ∈ xs, (∀ x ∈ xs, value x ≤ value m) ∧
      List.Forall₂ (fun x z => representative table m x = some z) xs s ∧
      16256 ∈ s := by
  rw [terms,Option.bind_eq_bind,Option.bind_eq_some_iff] at ev
  obtain ⟨m,e,ev⟩ := ev
  have mem : m ∈ xs.argmax value := e
  have h := List.argmax_mem mem
  have r := RotaryWords.mapped ev
  refine ⟨m,h,fun _ p => List.le_of_mem_argmax p mem,r,?_⟩
  obtain ⟨i,p⟩ := List.mem_iff_get.mp h
  have pos := (List.forall₂_iff_get.mp r).2 i.val i.isLt (by rw [← r.length_eq]; exact i.isLt)
  rw [maximal _ _ (by rw [← p])] at pos
  exact List.mem_iff_get.mpr ⟨_,(Option.some.inj pos).symm⟩

def softmax (table : Table) (xs : Vec) : Option Vec :=
  (terms table xs).bind fun ys =>
    if 1 ≤ ys.length ∧ ys.length ≤ 1024 ∧ 16256 ∈ ys ∧ ys.all (· ≤ 16256) then
      some ((words ys).map word)
    else none

theorem packed {ys : List ℕ} (a : Valid ys) :
    ((words ys).map word).map Fin.val = words ys := by
  rw [List.map_map]
  refine Eq.trans (List.map_congr_left (g := id) ?_) (List.map_id _ )
  intro u hu
  obtain ⟨i,e⟩ := List.mem_iff_get.mp hu
  have n := SoftmaxRatio.all a
  have len : i.val < ys.length := by rw [← n.1]; exact i.isLt
  have h : u ≤ 16256 := by rw [← e]; exact (n.2 _ len i.isLt).1
  exact Nat.mod_eq_of_lt (by omega : u < 65536)

theorem normalizedRows {table : Table} {ys : Vec} (ev : softmax table xs = some ys) :
    ys.length = xs.length ∧ ∃ zs, terms table xs = some zs ∧ Valid zs ∧
      ys.map Fin.val = words zs := by
  rw [softmax,Option.bind_eq_some_iff] at ev
  obtain ⟨zs,ok,res⟩ := ev
  split at res
  · rename_i h
    obtain ⟨_,_,_,rows,_⟩ := observed ok
    have a : Valid zs := ⟨h.2.1,h.2.2.1,by simpa using h.2.2.2⟩
    rw [← Option.some.inj res]
    exact ⟨by rw [List.length_map,(SoftmaxRatio.all a).1,rows.length_eq],zs,ok,a,packed a⟩
  · contradiction

end
end StableTerms
