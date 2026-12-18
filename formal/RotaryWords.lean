import ProjectionBlock

/-! Half-split rotary pairs. Products are rounded before the final
addition, including the sign change for the upper lane. -/
namespace RotaryWords
open ProjectionBlock (Vec mul add)
open Bf16Grid (Word negative value exponent magnitude shift)
open TensorRows (word)
open DirectBF16 (convert)
open ResidualAdd (double term sign)
noncomputable section

set_option maxHeartbeats 850000
set_option exponentiation.threshold 800
set_option maxRecDepth 8192

variable {i n : ℕ}

def negate (x : Word) : Word := word (x.val + 32768)

theorem flip (x : Word) :
    (negate x).val = (if x.val < 32768 then x.val+32768 else x.val-32768) ∧
    negative (negate x) = !negative x ∧ exponent (negate x) = exponent x ∧
    magnitude (negate x) = magnitude x ∧ value (negate x) = -value x := by
  have eq : exponent (negate x) = exponent x := by
    unfold exponent negate word
    simp only
    omega
  have mag : magnitude (negate x) = magnitude x := by
    rw [magnitude,magnitude,eq]
    apply congrArg (· + (if exponent x = 0 then 0 else 128))
    unfold negate word
    simp only
    omega
  have neg : negative (negate x) = !negative x := by
    unfold negative negate word
    simp only
    by_cases h : 32768 ≤ x.val
    · rw [decide_eq_true h,decide_eq_false (by omega : ¬32768 ≤ (x.val+32768)%65536)]
      rfl
    · rw [decide_eq_false h,decide_eq_true (by omega : 32768 ≤ (x.val+32768)%65536)]
      rfl
  refine ⟨?_,neg,eq,mag,?_⟩
  · unfold negate word; simp only; split <;> omega
  · simp only [value,neg,mag,shift,eq]
    cases negative x <;> simp

def product (x y : Word) : Option Word :=
  (convert (xor (negative x) (negative y)) (magnitude x*magnitude y*2^(shift x+shift y))).map word

def plus (x y : Word) : Option Word :=
  (convert (sign x y) (double (term x + term y).natAbs)).map word

theorem products : product = mul := by
  funext x y
  rw [product,mul,DirectBF16.product]

theorem sums : plus = add := by
  funext x y
  rw [plus,add,ResidualAdd.residual]

def pair (times combine : Word → Word → Option Word) (a b c s : Word) :
    Option (Word × Word) := do
  let ac ← times a c
  let bs ← times (negate b) s
  let y ← combine ac bs
  let bc ← times b c
  let as ← times a s
  let z ← combine bc as
  return (y,z)

theorem exactPair (a b c s : Word) :
    pair product plus a b c s = pair mul add a b c s := by
  rw [products,sums]

abbrev Table := Fin (2*1024*128) → Fin 256

def coefficient (t : Table) (p : Fin 1024) (j : Fin 128) : Word :=
  let i := 2*(128*p.val+j.val)
  let a := (t ⟨i,by unfold i; omega⟩).val
  let b := (t ⟨i+1,by unfold i; omega⟩).val
  ⟨a+256*b,by unfold a b; omega⟩

def lower (i : ℕ) := 128*(i/128) + i%64

theorem lanes (h : i < n*128) :
    lower i < n*128 ∧ lower i + 64 < n*128 ∧ lower i / 128 = i/128 ∧
    (lower i + 64) / 128 = i/128 ∧
    (if i%128 < 64 then lower i else lower i+64) = i := by
  unfold lower
  split <;> omega

def lane (times combine : Word → Word → Option Word)
    (t : Table) (p : Fin 1024) (v : Vec) (i : ℕ) : Option Word := do
  let a ← v[lower i]?
  let b ← v[lower i+64]?
  let c := coefficient t p ⟨i%64,by omega⟩
  let s := coefficient t p ⟨i%64+64,by omega⟩
  let y ← pair times combine a b c s
  return if i%128 < 64 then y.1 else y.2

def rotate (t : Table) (p : ℕ) (v : Vec) : Option Vec :=
  if h : p < 1024 ∧ v.length%128 = 0 then
    (List.range v.length).mapM (lane mul add t ⟨p,h.1⟩ v)
  else none

theorem components (t : Table) (p : Fin 1024) (v : Vec) (len : v.length = n*128)
    (k : ℕ) (small : k < n) (j : Fin 64) :
    let i := 128*k+j.val
    let a := v[i]?.getD 0
    let b := v[i+64]?.getD 0
    let c := coefficient t p ⟨j.val,by omega⟩
    let s := coefficient t p ⟨j.val+64,by omega⟩
    lane mul add t p v i = (pair product plus a b c s).map Prod.fst ∧
      lane mul add t p v (i+64) = (pair product plus a b c s).map Prod.snd := by
  let i := 128*k+j.val
  have fit : i < v.length := by unfold i; omega
  have endFit : i+64 < v.length := by unfold i; omega
  have one : lower i = i := by unfold lower i; omega
  have two : lower (i+64) = i := by unfold lower i; omega
  have lo : i%128 < 64 := by unfold i; omega
  have hi : ¬ (i+64)%128 < 64 := by unfold i; omega
  have u : i%64 = j.val := by unfold i; omega
  have w : (i+64)%64 = j.val := by unfold i; omega
  unfold i at fit endFit one two lo hi u w
  simp only [lane,exactPair,one,two,List.getElem?_eq_getElem fit,
    List.getElem?_eq_getElem endFit,Option.getD_some,Option.bind_eq_bind,Option.bind_some,
    Option.pure_def,ite_eq_left lo,ite_eq_right hi,u,w]
  constructor <;> cases pair mul add _ _ _ _ <;> rfl

variable {A B : Type}

/-- Every output of a successful elementwise traversal is bound
to the corresponding input. -/
theorem mapped {xs : List A} {ys : List B} {f : A → Option B}
    (ev : xs.mapM f = some ys) : List.Forall₂ (fun a b => f a = some b) xs ys := by
  induction xs generalizing ys with
  | nil => cases ev; exact .nil
  | cons x xs ih =>
    rw [List.mapM_cons] at ev
    simp only [Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq] at ev
    obtain ⟨_,q,_,r,rfl⟩ := ev
    exact .cons q (ih r)

theorem rotated {t : Table} {p : ℕ} {v y : Vec} (ev : rotate t p v = some y) :
    ∃ hp : p < 1024, v.length%128 = 0 ∧ y.length = v.length ∧
    ∀ i (h : i < y.length), lane product plus t ⟨p,hp⟩ v i = some y[i] := by
  unfold rotate at ev
  split at ev
  · rename_i h
    obtain ⟨eq,ok⟩ := List.forall₂_iff_get.mp (mapped ev)
    rw [List.length_range] at eq
    refine ⟨h.1,h.2,eq.symm,fun i hi => ?_⟩
    have e := ok i (by rw [List.length_range,eq]; exact hi) hi
    rw [List.get_eq_getElem,List.get_eq_getElem,List.getElem_range] at e
    rw [products,sums]
    exact e
  · contradiction

end
end RotaryWords
