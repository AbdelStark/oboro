import MagnitudeWords

/-! Scale a nonnegative limb array by a u64 and compare to an
unsigned coefficient at an arbitrary signed binary exponent. -/
namespace SparseOrder
open MagnitudeWords (B read valid radix)
noncomputable section
set_option maxHeartbeats 850000
set_option exponentiation.threshold 1500
set_option maxRecDepth 8192

variable {m c w a b : ℕ} {xs : List ℕ}

def mul (m : ℕ) : ℕ → List ℕ → List ℕ
  | carry, [] => [carry]
  | carry, x :: tail =>
    let z := x*m + carry
    z%B :: mul m (z/B) tail

theorem widened (x : ℕ) (bounded : x < B) (small : m < B) (carry : c < B) :
    x*m+c < 2^128 ∧ (x*m+c)/B < B := by
  have y : x*m ≤ (B-1)*(B-1) := Nat.mul_le_mul (by omega) (by omega)
  unfold B at *
  omega

theorem product (ok : valid xs) (small : m < B) (carry : c < B) :
    MagnitudeWords.read (mul m c xs) = MagnitudeWords.read xs*m+c ∧ valid (mul m c xs) ∧
    (mul m c xs).length = xs.length+1 := by
  induction xs generalizing c with
  | nil => simp [mul,MagnitudeWords.read,valid,carry]
  | cons x xs ih =>
    obtain ⟨bounded,tail⟩ := MagnitudeWords.cons.mp ok
    obtain ⟨eq,v,n⟩ := ih tail (widened x bounded small carry).2
    rw [mul,MagnitudeWords.read,MagnitudeWords.read,eq,MagnitudeWords.cons,List.length_cons,n,List.length_cons]
    refine ⟨?_,⟨Nat.mod_lt _ (by decide),v⟩,rfl⟩
    rw [add_mul,mul_assoc]
    unfold B
    omega

abbrev Digits := List (ℤ × ℕ)
variable {t k l : ℤ} {ds es : Digits}

def weight (t k : ℤ) := B^(k+t).toNat
def eval (t : ℤ) : Digits → ℕ
  | [] => 0
  | (k,x) :: tail => x * weight t k + eval t tail

def fits (t : ℤ) : ℤ → Digits → Prop
  | _, [] => True
  | top, (k,x) :: tail => k < top ∧ 0 ≤ k+t ∧ 0 < x ∧ x < B ∧ fits t k tail

theorem positive (t k : ℤ) : 0 < weight t k := pow_pos (by decide : B > 0) _

theorem next (lo : k < l) (nonneg : 0 ≤ k+t) :
    B*weight t k ≤ weight t l := by
  rw [weight,weight,← pow_succ']
  apply Nat.pow_le_pow_right (by decide)
  omega

theorem bound (ok : fits t k ds) : eval t ds < weight t k := by
  induction ds generalizing k with
  | nil => exact positive _ _
  | cons e ds ih =>
    obtain ⟨j,x⟩ := e
    rw [fits] at ok
    obtain ⟨a,b,_,v,h⟩ := ok
    rw [eval]
    apply lt_of_lt_of_le _ (next a b)
    have s := Nat.mul_le_mul_right (weight t j) v
    rw [Nat.succ_mul] at s
    exact (Nat.add_lt_add_left (ih h) _).trans_le s

theorem leading (pos : 0 < w) (ds : Digits) :
    weight t k ≤ eval t ((k,w)::ds) := by
  have p := Nat.mul_le_mul_right (weight t k) pos
  rw [eval]
  rw [Nat.one_mul] at p
  exact p.trans (Nat.le_add_right _ _)

theorem earlier {p q : ℤ} (u : fits t p ((k,a)::ds)) (v : fits t q ((l,b)::es))
    (h : k < l ∨ (k = l ∧ a < b)) :
    eval t ((k,a)::ds) < eval t ((l,b)::es) := by
  obtain ⟨_,pos,nonzero,small,tail⟩ := u
  obtain ⟨_,_,top,_,_⟩ := v
  rcases h with lo|⟨rfl,lt⟩
  · have f : fits t l ((k,a)::ds) := ⟨lo,pos,nonzero,small,tail⟩
    exact (bound f).trans_le (leading top es)
  · have step := Nat.mul_le_mul_right (weight t k) lt
    rw [Nat.succ_mul] at step
    rw [eval,eval]
    exact (Nat.add_lt_add_left (bound tail) _).trans_le (step.trans (Nat.le_add_right _ _))

def order (x y : ℕ) : Ordering := if x < y then .lt else if y < x then .gt else .eq
def lex : Digits → Digits → Ordering
  | [], [] => .eq
  | [], _ :: _ => .lt
  | _ :: _, [] => .gt
  | (k,x) :: as, (l,y) :: bs =>
    if k < l then .lt else if l < k then .gt
    else if x < y then .lt else if y < x then .gt else lex as bs

theorem compared (u : fits t k ds) (v : fits t l es) :
    lex ds es = order (eval t ds) (eval t es) := by
  induction ds generalizing k l es with
  | nil =>
    cases es with
    | nil => rfl
    | cons e es =>
      obtain ⟨j,b⟩ := e
      have pos := (positive t j).trans_le (leading v.2.2.1 es)
      rw [lex,eval,order,ite_eq_left pos]
  | cons e ds ih =>
    obtain ⟨j,a⟩ := e
    cases es with
    | nil =>
      have pos := (positive t j).trans_le (leading u.2.2.1 ds)
      rw [lex,show eval t [] = 0 by rfl,order,ite_eq_right (not_lt.mpr pos.le),ite_eq_left pos]
    | cons f es =>
      obtain ⟨i,b⟩ := f
      have low (h : j < i ∨ (j = i ∧ a < b)) :
          order (eval t ((j,a)::ds)) (eval t ((i,b)::es)) = .lt := by
        rw [order,ite_eq_left (earlier u v h)]
      have high (h : i < j ∨ (i = j ∧ b < a)) :
          order (eval t ((j,a)::ds)) (eval t ((i,b)::es)) = .gt := by
        have s := earlier v u h
        rw [order,ite_eq_right (not_lt.mpr s.le),ite_eq_left s]
      rw [lex]
      split
      · exact (low (by omega)).symm
      split
      · exact (high (by omega)).symm
      split
      · exact (low (by omega)).symm
      split
      · exact (high (by omega)).symm
      have : i = j := by omega
      have : a = b := by omega
      subst i a
      rw [ih u.2.2.2.2 v.2.2.2.2,eval,eval]
      simp only [order,add_lt_add_iff_left]

def push (k : ℤ) (x : ℕ) (ds : Digits) := if x = 0 then ds else (k,x)::ds

theorem grow (h : fits t k ds) : fits t (k+1) ds := by
  match ds with
  | [] => trivial
  | _::_ => exact ⟨h.1.trans (by omega),h.2⟩

theorem pushed (h : fits t k ds) (lo : 0 ≤ k+t) (ok : w < B) :
    fits t (k+1) (push k w ds) ∧ eval t (push k w ds) = w * weight t k + eval t ds := by
  rw [push]
  split
  · subst w; simp [grow h]
  · exact ⟨⟨by omega,lo,by omega,ok,h⟩,rfl⟩

def occupied : List ℕ → ℤ → Digits → Digits
  | [], _, ds => ds
  | x :: tail, k, ds => occupied tail (k+1) (push k x ds)

theorem sparse (ok : valid xs) (lo : 0 ≤ k+t) (h : fits t k ds) :
    fits t (k+xs.length) (occupied xs k ds) ∧
    eval t (occupied xs k ds) = MagnitudeWords.read xs * weight t k + eval t ds := by
  induction xs generalizing k ds with
  | nil => simp [occupied,MagnitudeWords.read,h]
  | cons x xs ih =>
    obtain ⟨u,v⟩ := MagnitudeWords.cons.mp ok
    obtain ⟨a,b⟩ := pushed h lo u
    obtain ⟨c,d⟩ := ih v (by omega : 0 ≤ k+1+t) a
    have e : weight t (k+1) = B*weight t k := by
      rw [weight,weight,show (k+1+t).toNat = (k+t).toNat + 1 by omega,pow_succ']
    rw [occupied,List.length_cons,show k+((xs.length+1 : ℕ) : ℤ) = k+1+xs.length by omega,
      d,e,b,MagnitudeWords.read]
    exact ⟨c,by ring⟩

def words (x : ℕ) := [x%B,x/B]

theorem pair (h : w < 2^128) : valid (words w) ∧ MagnitudeWords.read (words w) = w := by
  simp only [words,MagnitudeWords.cons,MagnitudeWords.read,mul_zero,add_zero]
  have z : valid [] := by simp [valid]
  unfold B
  exact ⟨⟨by omega,by omega,z⟩,by omega⟩

def mant (w : ℕ) (s : ℤ) := w * 2^(s%64).toNat
theorem aligned (w : ℕ) (small : w < B) (s : ℤ) :
    mant w s < 2^128 := by
  have top : 2^(s%64).toNat ≤ B := by rw [radix];apply Nat.pow_le_pow_right (by decide);omega
  have h : w*B < B*B := Nat.mul_lt_mul_of_pos_right small (by decide)
  have y := Nat.mul_le_mul_left w top
  rw [show (2:ℕ)^128 = B*B by decide]
  exact y.trans_lt h

theorem power (i : ℤ) (lo : 0 ≤ i/64+t) :
    2^(i%64).toNat * weight t (i/64) = 2^(i+64*t).toNat := by
  rw [weight,radix,← pow_mul,← pow_add]
  congr 1
  omega

def cmp (xs : List ℕ) (factor a : ℕ) (s : ℤ) :=
  lex (occupied (mul factor 0 xs) 0 []) (occupied (words (mant a s)) (s/64) [])

theorem compare (ok : valid xs) (factor : m < B) (coef : a < B) (s : ℤ)
    (pos : 0 ≤ t) (lo : 0 ≤ s/64 + t) :
    cmp xs m a s =
      order (MagnitudeWords.read xs*m * 2^(64*t.toNat)) (a * 2^(s+64*t).toNat) := by
  obtain ⟨base,v,_⟩ := product ok factor (show 0 < B by decide)
  obtain ⟨r,val⟩ := pair (aligned a coef s)
  obtain ⟨u,first⟩ := sparse v (k := 0) (t := t) (by omega) (ds := []) trivial
  obtain ⟨q,last⟩ := sparse r lo (ds := []) trivial
  rw [cmp,compared u q,first,last,base,val,eval,add_zero,add_zero,add_zero,mant,
    mul_assoc a,power s lo,weight,zero_add,radix,pow_mul]

end
end SparseOrder
