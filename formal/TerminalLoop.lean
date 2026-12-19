import FoldSums
import RowBindings

/-! The 64-word terminal running product and low-bit-first fold.
The points use the same odd coset and binary ladder as the public reader. -/
namespace TerminalLoop
open M31Tower CircleGenerator QuadraticAlgebra
open PublicCircle (embed)
open RowBindings (Index coded)
open ColumnCells (Column)

set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512
section

def next (x : F) : F := x*x + x*x - 1

def double (a : C2) : C2 :=
  ⟨next a.re, a.re*a.im + a.re*a.im⟩

def addPoint (a b : C2) : C2 :=
  ⟨a.re*b.re - a.im*b.im, a.re*b.im + a.im*b.re⟩

theorem doubled (a : C2) (unit : QuadraticAlgebra.norm a = 1) :
    double a = a*a := by
  rw [PublicCircle.product]
  rw [norm_def] at unit
  simp only [zero_mul,add_zero,neg_mul,one_mul,sub_neg_eq_add] at unit
  apply QuadraticAlgebra.ext
  · change a.re*a.re + a.re*a.re - 1 = a.re*a.re - a.im*a.im
    conv_lhs => rhs; rw [← unit]
    ring
  · change a.re*a.im + a.re*a.im = a.re*a.im + a.im*a.re
    rw [mul_comm a.im a.re]

def repeated : ℕ → C2
  | 0 => ⟨1717986917,1288490189⟩
  | n+1 => double (repeated n)

theorem generatorAt (n : ℕ) : repeated n = PublicCircle.g ^ (2^n) := by
  induction n with
  | zero => rw [pow_zero,pow_one]; rfl
  | succ n ih =>
    rw [repeated,doubled _ (by rw [ih,map_pow,PublicCircle.unit,one_pow]),ih,
      pow_succ,pow_mul,pow_two]

def mulScalar : ℕ → ℕ → C2 → C2 → C2
  | 0, _, _, acc => acc
  | k+1, e, g, acc =>
    if e = 0 then acc else
      mulScalar k (e/2) (double g) (if e%2 = 1 then addPoint acc g else acc)

theorem ladder (k e : ℕ) (g acc : C2) (size : e < 2^k)
    (unit : QuadraticAlgebra.norm g = 1) :
    mulScalar k e g acc = acc * g^e := by
  induction k generalizing e g acc with
  | zero =>
    rw [pow_zero] at size
    rw [mulScalar,show e = 0 by omega,pow_zero,mul_one]
  | succ k ih =>
    rw [pow_succ] at size
    rw [mulScalar]
    split
    · subst e; rw [pow_zero,mul_one]
    rw [doubled g unit,ih _ _ _ ((Nat.div_lt_iff_lt_mul (by decide : 0 < 2)).mpr size)
      (by rw [map_mul,unit,one_mul]),← pow_two,← pow_mul]
    split
    · rw [show addPoint acc g = acc*g from (PublicCircle.product acc g).symm,
        mul_assoc,← pow_succ',show 2*(e/2)+1 = e by omega]
    · rw [show 2*(e/2) = e by omega]

def atIndex (i : Index 8) := mulScalar 9 (2*i.val+1) (repeated 22) 1

theorem odd (i : Index 8) : atIndex i = PublicCircle.point 8 i.val := by
  have hi : i.val < 256 := i.isLt
  have room : 2*i.val+1 < 2^9 := by norm_num; omega
  rw [atIndex,ladder _ _ _ _ room (by rw [generatorAt,map_pow,PublicCircle.unit,one_pow]),
    one_mul,generatorAt]
  rfl

theorem scale (k : F) (z : E16) : k • z = embed k * z := by
  rw [Algebra.smul_def]
  rfl

def fold : (n : ℕ) → (Fin (2^n) → E16) → F → F → E16
  | 0, c, _, _ => c 0
  | n+1, c, y, x =>
    let t := next x
    fold n (c ∘ pair n 0) x t + y • fold n (c ∘ pair n 1) x t

private theorem singleton {K : Type} [Field K] (c : Fin (2^0) → K) (y x : K) :
    c 0 = IndexedSteps.dot (gen 0 y x) c := by
  change c 0 = ∑ i : Fin 1, (1 : K) * c i
  rw [Fin.sum_univ_one,one_mul]

theorem strideFold (n : ℕ) (c : Fin (2^n) → E16) (y x : F) :
    fold n c y x = IndexedSteps.dot (gen n (embed y) (embed x)) c := by
  induction n generalizing y x with
  | zero =>
    exact singleton c _ _
  | succ n ih =>
    simp only [fold,stride,ih,scale]
    simp only [next,map_neg,map_one,map_mul,map_add,sub_eq_add_neg,CircleDistance.dbl]

def symbol (c : Column 64) (i : Index 8) :=
  let p := atIndex i
  fold 6 c p.im p.re

theorem atPoint (c : Column 64) (i : Index 8) :
    symbol c i = coded embed 8 6 c i := by
  rw [symbol,odd,strideFold]
  rfl

def check {n : ℕ} (a : E16) (w c : Column 64) (indices : Fin n → Index 8)
    (symbols : Fin n → E16) : Bool :=
  decide (FoldSums.initial 0 c w = a) &&
    (List.finRange n).all fun i => decide (symbols i = symbol c (indices i))

private theorem reversed {K : Type} [Field K] {n : ℕ} (c w : Fin n → K) :
    PcsLevel.running 0 c w = IndexedSteps.dot w c := by
  rw [PcsLevel.running,zero_add,IndexedSteps.dot]
  exact Finset.sum_congr rfl fun i _ => mul_comm (c i) (w i)

theorem checked {n : ℕ} (a : E16) (w c : Column 64) (indices : Fin n → Index 8)
    (symbols : Fin n → E16) : check a w c indices symbols = true ↔
    a = IndexedSteps.dot w c ∧ ∀ i, symbols i = coded embed 8 6 c (indices i) := by
  have dot : FoldSums.initial 0 c w = IndexedSteps.dot w c := by
    exact (FoldSums.start 0 c w).trans (reversed c w)
  rw [check,Bool.and_eq_true,decide_eq_true_eq,dot,eq_comm (a := IndexedSteps.dot w c)]
  simp only [List.all_eq_true,List.mem_finRange,forall_true_left,decide_eq_true_eq,atPoint]

end
end TerminalLoop
