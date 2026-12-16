import Mathlib.Algebra.QuadraticAlgebra.Basic
import Mathlib.NumberTheory.LucasLehmer
import Mathlib.FieldTheory.Finite.Basic
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! The public Ext16 tower as four quadratic extensions. Write z^2=t,
t^2=u and u^2=2+i. This fixes the meaning of all sixteen limbs. -/

namespace M31Tower
open QuadraticAlgebra
abbrev p := 2147483647
abbrev F := ZMod p

theorem prime : Nat.Prime p := lucas_lehmer_sufficiency 31 (by decide) (by norm_num)
instance : Fact p.Prime := ⟨prime⟩

instance : Fact (¬ IsSquare (-1 : F)) := ⟨by
  rw [ZMod.exists_sq_eq_neg_one_iff]
  decide⟩

theorem five : ¬ IsSquare (5 : F) := by
  rintro ⟨a, ha⟩
  have ne : a ≠ 0 := by
    rintro rfl
    have off : (5 : F) ≠ 0 := by decide
    exact off (by simpa using ha)
  have eq := ZMod.pow_card_sub_one_eq_one ne
  have false_eq : (5 : F)^1073741823 ≠ 1 := by decide +kernel
  apply false_eq
  rw [ha, ← pow_two, ← pow_mul]
  exact eq

abbrev C2 := QuadraticAlgebra F (-1) 0
abbrev base : C2 := ⟨2, 1⟩

private theorem fromNorm {R : Type} [CommRing R] {a b : R} {z : QuadraticAlgebra R a b}
    (h : ¬ IsSquare (QuadraticAlgebra.norm z)) : ¬ IsSquare z := by
  rintro ⟨w, rfl⟩
  exact h ⟨_, map_mul (QuadraticAlgebra.norm (a := a) (b := b)) w w⟩

theorem normFive : QuadraticAlgebra.norm base = 5 := by
  rw [norm_def]
  change (2 : F) * 2 + 0 * 2 * 1 - -1 * 1 * 1 = 5
  ring

instance : Fact (¬ IsSquare base) := ⟨fromNorm (by rw [normFive]; exact five)⟩

private theorem lift {R : Type} [Field R] (a : R) (minus : IsSquare (-1 : R))
    [Fact (¬ IsSquare a)] : ¬ IsSquare (ω : QuadraticAlgebra R a 0) := by
  apply fromNorm
  rw [norm_def]
  simp only [re_omega, im_omega, zero_mul, mul_one, add_zero, zero_sub]
  intro neg
  have yes := minus.mul neg
  exact Fact.out (p := ¬ IsSquare a) (by simpa using yes)

theorem iSquared : (ω : C2) * ω = -1 := by
  rw [omega_mul_omega_eq_algebraMap]
  simp

abbrev Q4 := QuadraticAlgebra C2 base 0
abbrev u : Q4 := ω
instance : Fact (¬ IsSquare u) := ⟨lift base ⟨ω, iSquared.symm⟩⟩
abbrev E8 := QuadraticAlgebra Q4 u 0
abbrev t : E8 := ω
instance : Fact (¬ IsSquare t) := ⟨lift u (by
  refine ⟨algebraMap C2 Q4 ω, ?_⟩
  rw [← map_mul, iSquared]
  simp)⟩
abbrev E16 := QuadraticAlgebra E8 t 0
abbrev z : E16 := ω

section Size
variable {R : Type} [CommRing R] (a b : R)

local instance [CharP R p] : CharP (QuadraticAlgebra R a b) p :=
  charP_of_injective_algebraMap (R := R) (A := QuadraticAlgebra R a b)
    (by intro x y h; exact congrArg QuadraticAlgebra.re h) p

omit [CommRing R] in
private theorem double :
    Nat.card (QuadraticAlgebra R a b) = Nat.card R ^ 2 := by
  rw [Nat.card_congr (equivProd a b), Nat.card_prod, sq]

theorem characteristic : CharP E16 p := inferInstance

omit [CommRing R] in
private theorem twice {n : ℕ} (h : Nat.card R = p ^ n) :
    Nat.card (QuadraticAlgebra R a b) = p ^ (n*2) :=
  (double a b).trans ((congrArg (fun x : ℕ => x^2) h).trans (pow_mul p n 2).symm)

theorem cardinality : Nat.card E16 = p ^ 16 :=
  twice t 0 (twice u 0 (twice base 0 (twice (n := 1) (-1 : F) 0
    ((Nat.card_eq_fintype_card.trans (ZMod.card p)).trans (pow_one p).symm))))

end Size

theorem two : (2 : E16) ≠ 0 := by
  have := characteristic
  change ((2 : ℕ) : E16) ≠ 0
  rw [Ne, CharP.cast_eq_zero_iff E16 p]
  decide

/-- The order on the wire is a,b,c,d, each containing four M31 words.
The even z powers live in the first component of the last quadratic. -/
def pack (a b c d : Q4) : E16 := ⟨⟨a, c⟩, ⟨b, d⟩⟩

theorem injective {a b c d e f g h : Q4} (eq : pack a b c d = pack e f g h) :
    a = e ∧ b = f ∧ c = g ∧ d = h := by
  simp only [pack, QuadraticAlgebra.mk.injEq] at eq
  exact ⟨eq.1.1, eq.2.1, eq.1.2, eq.2.2⟩

theorem mul (a b c d e f g h : Q4) :
    pack a b c d * pack e f g h =
      pack (a*e + u*(b*h+c*g+d*f)) (a*f+b*e + u*(c*h+d*g))
           (a*g+b*f+c*e + u*(d*h)) (a*h+b*g+c*f+d*e) := by
  apply QuadraticAlgebra.ext <;> apply QuadraticAlgebra.ext <;>
    simp only [pack, QuadraticAlgebra.re_mul, QuadraticAlgebra.im_mul,
      QuadraticAlgebra.re_add, QuadraticAlgebra.im_add, t, re_omega, im_omega,
      QuadraticAlgebra.re_zero, QuadraticAlgebra.im_zero] <;> ring

theorem power : z ^ 4 = pack u 0 0 0 := by
  rw [show (4 : ℕ) = 2*2 by decide, pow_mul, pow_two, pow_two, z, omega_mul_omega_eq_mk]
  apply QuadraticAlgebra.ext <;> apply QuadraticAlgebra.ext <;>
    simp [pack, t]

theorem finite : Finite E16 :=
  Nat.finite_of_card_ne_zero (by rw [cardinality]; exact pow_ne_zero _ (by decide))

theorem isField : IsField E16 := Field.toIsField E16

end M31Tower

#print axioms M31Tower.isField
#print axioms M31Tower.cardinality
#print axioms M31Tower.mul
