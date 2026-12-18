import CertifiedWord

/-! Integer fallback for a BF16 dot. Upper and lower tail charges
use the signed omissions on the top 32-bit product window. -/
namespace DotWindow
open Bf16Grid (Word exponent magnitude negative shift value rounded)
open BinaryRounding (rank finite bits order)
noncomputable section

set_option maxHeartbeats 850000
set_option exponentiation.threshold 800
set_option maxRecDepth 8192

structure Product where
  m : ℤ
  e : ℕ

def signed (x : Word) : ℤ := (if negative x then -1 else 1) * magnitude x

def product (x y : Word) : Product := ⟨signed x * signed y,shift x + shift y⟩
def exact (p : Product) := p.m * 2^p.e
def valid (p : Product) := p.m.natAbs ≤ 65025 ∧ p.e ≤ 506

theorem operands (x y : Word) (fx : exponent x ≠ 255) (fy : exponent y ≠ 255) :
    valid (product x y) ∧ exact (product x y) = value x * value y ∧
    (product x y).e + 2 = max (exponent x) 1 + max (exponent y) 1 := by
  have a (v : Word) : (signed v).natAbs ≤ 255 := by
    have := Bf16Grid.finite_width v
    unfold signed
    split <;> simp <;> omega
  have e : shift x+shift y ≤ 506 := by
    unfold shift
    unfold exponent at *
    omega
  refine ⟨⟨?_,e⟩,?_,?_⟩
  · rw [product,Int.natAbs_mul]
    exact Nat.mul_le_mul (a x) (a y)
  · simp only [product,exact,value,signed,pow_add]
    ring
  · simp only [product,shift]
    omega

def top : List Product → ℕ
  | [] => 0
  | p::ps => if p.m = 0 then top ps else max p.e (top ps)

def cutoff (ps : List Product) := top ps - 32

theorem maximum {ps : List Product} {p : Product} (mem : p ∈ ps) (nz : p.m ≠ 0) :
    p.e ≤ top ps := by
  induction ps with
  | nil => contradiction
  | cons q qs h =>
    rcases List.mem_cons.mp mem with rfl | m
    · simp [top,nz]
    · have := h m
      rw [top]
      split <;> omega

theorem anchor {ps : List Product} (ok : ∀ p ∈ ps, valid p) :
    cutoff ps ≤ 474 ∧ max 2 (top ps + 2 - 32) = cutoff ps + 2 ∧
    ∀ p ∈ ps, p.m ≠ 0 → p.e ≤ cutoff ps + 32 := by
  have cap : top ps ≤ 506 := by
    induction ps with
    | nil => simp [top]
    | cons p ps h =>
      have := h (fun u m => ok u (List.mem_cons_of_mem _ m))
      have := (ok p (by simp)).2
      rw [top]
      split <;> omega
  unfold cutoff
  refine ⟨by omega,by omega,?_⟩
  intro p mem nz
  have := maximum mem nz
  omega

def ceil (v d : ℕ) := if v = 0 then 0 else (v-1)/d + 1

theorem ceiling (v : ℕ) {d : ℕ} (pos : 0 < d) :
    ceil v d ≤ v ∧ v ≤ ceil v d * d := by
  unfold ceil
  split
  next z => simp [z]
  next =>
    have := Nat.div_le_self (v-1) d
    have := Nat.div_add_mod (v-1) d
    have := Nat.mod_lt (v-1) pos
    rw [add_mul,one_mul,mul_comm ((v-1)/d)]
    omega

def head (c : ℕ) (p : Product) :=
  if c ≤ p.e then p.m * 2^(p.e-c) else 0
def debt (c : ℕ) (p : Product) : ℤ :=
  if p.e < c then ceil p.m.natAbs (2^min (c-p.e) 16) else 0
def lo (c : ℕ) (p : Product) := head c p - (if p.m < 0 then debt c p else 0)
def hi (c : ℕ) (p : Product) := head c p + (if 0 < p.m then debt c p else 0)
def tail (c : ℕ) (p : Product) := if p.e < c then exact p else 0

theorem restore (p : Product) (c : ℕ) :
    head c p * 2^c + tail c p = exact p := by
  by_cases le : c ≤ p.e
  · rw [head,ite_eq_left le,mul_assoc,← pow_add,Nat.sub_add_cancel le]
    simp [tail,le.not_gt,exact]
  · simp [head,le,tail,lt_of_not_ge le]

theorem paid (p : Product) {c : ℕ} (lt : p.e < c) :
    |exact p| ≤ debt c p * 2^c ∧ 0 ≤ debt c p ∧ debt c p ≤ |p.m| := by
  let d := min (c-p.e) 16
  have pos : 0 < 2^d := by positivity
  obtain ⟨le,ge⟩ := ceiling p.m.natAbs pos
  have charge : |p.m| ≤ debt c p * 2^d := by
    rw [debt,ite_eq_left lt,← Int.natCast_natAbs]
    exact_mod_cast ge
  have nz : 0 ≤ debt c p := by rw [debt,ite_eq_left lt]; positivity
  have mag : |p.m * 2^p.e| = |p.m| * 2^p.e := by
    rw [abs_mul,abs_of_nonneg (by positivity : 0 ≤ (2:ℤ)^p.e)]
  refine ⟨?_,nz,?_⟩
  · rw [exact,mag]
    refine le_trans (mul_le_mul_of_nonneg_right charge (by positivity)) ?_
    rw [mul_assoc,← pow_add]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (by decide)
      (by unfold d; omega)) nz
  · rw [debt,ite_eq_left lt,← Int.natCast_natAbs]
    exact_mod_cast le

theorem interval (p : Product) (c : ℕ) :
    lo c p * 2^c ≤ exact p ∧ exact p ≤ hi c p * 2^c := by
  by_cases low : p.e < c
  · have ⟨charge,_,_⟩ := paid p low
    rw [abs_le] at charge
    have same : head c p = 0 := by simp [head,low.not_ge]
    rcases lt_trichotomy p.m 0 with neg|zero|pos
    · have h : exact p ≤ 0 := mul_nonpos_of_nonpos_of_nonneg neg.le (by positivity)
      simpa [lo,hi,same,neg,neg.not_gt] using And.intro charge.1 h
    · simp [lo,hi,same,exact,zero]
    · have h : 0 ≤ exact p := mul_nonneg pos.le (by positivity)
      simpa [lo,hi,same,pos,pos.not_gt] using And.intro h charge.2
  · have eq := restore p c
    simp [tail,low] at eq
    simp [lo,hi,debt,low,eq]

def charge (c : ℕ) (p : Product) := |head c p| + debt c p

theorem single {p : Product} {c : ℕ} (ok : valid p)
    (wide : p.m ≠ 0 → p.e ≤ c+32) : charge c p ≤ 65025 * 2^32 := by
  have cap : |p.m| ≤ 65025 := by rw [← Int.natCast_natAbs]; exact_mod_cast ok.1
  by_cases lt : p.e < c
  · have := (paid p lt).2.2
    rw [charge,head,ite_eq_right lt.not_ge,abs_zero]
    omega
  · by_cases nz : p.m = 0
    · simp [charge,head,debt,nz,lt]
    have := wide nz
    rw [charge,debt,ite_eq_right lt,add_zero,head,ite_eq_left (le_of_not_gt lt),
      abs_mul,abs_of_nonneg (by positivity : 0 ≤ (2:ℤ)^(p.e-c))]
    exact mul_le_mul cap (pow_le_pow_right₀ (by decide) (by omega))
      (by positivity) (by decide)

def amount (ps : List Product) (f : Product → ℤ) := (ps.map f).sum

theorem charges (ps : List Product) {c : ℕ} (ok : ∀ p ∈ ps, valid p)
    (wide : ∀ p ∈ ps, p.m ≠ 0 → p.e ≤ c+32) :
    amount ps (charge c) ≤ ps.length * (65025 * 2^32) := by
  induction ps with
  | nil => simp [amount]
  | cons p ps ih =>
    have h := ih (fun q m => ok _ (List.mem_cons_of_mem _ m))
      (fun q m => wide _ (List.mem_cons_of_mem _ m))
    have top := single (ok p (by simp)) (wide p (by simp))
    rw [List.length_cons,Nat.cast_succ,add_mul,one_mul,add_comm]
    exact add_le_add top h

theorem bounded {ps : List Product} {c : ℕ}
    (cap : amount ps (charge c) < 2^62) {f : Product → ℤ}
    (h : ∀ p, |f p| ≤ charge c p) : |amount ps f| < 2^62 := by
  refine lt_of_le_of_lt ?_ cap
  clear cap
  induction ps with
  | nil => simp [amount]
  | cons p ps ih => exact (abs_add_le _ _).trans (add_le_add (h p) ih)

theorem noWrap (ps : List Product) {c : ℕ} (ok : ∀ p ∈ ps, valid p)
    (wide : ∀ p ∈ ps, p.m ≠ 0 → p.e ≤ c+32) (size : ps.length ≤ 16384) :
    |amount ps (head c)| < 2^62 ∧ |amount ps (debt c)| < 2^62 ∧
    |amount ps (lo c)| < 2^62 ∧ |amount ps (hi c)| < 2^62 := by
  have cap := charges ps ok wide
  have lim : amount ps (charge c) < 2^62 := by omega
  have pos (p : Product) : 0 ≤ debt c p := by
    unfold debt
    split <;> positivity
  have lower (p : Product) := neg_le_abs (head c p)
  have upper (p : Product) := le_abs_self (head c p)
  refine ⟨bounded lim (fun p => le_add_of_nonneg_right (pos p)),bounded lim ?_,
    bounded lim ?_,bounded lim ?_⟩
  · intro p
    rw [abs_of_nonneg (pos p)]
    exact le_add_of_nonneg_left (abs_nonneg _)
  · intro p
    have := lower p
    have := upper p
    have := pos p
    rw [lo,charge,abs_le]
    split <;> omega
  · intro p
    have := lower p
    have := upper p
    have := pos p
    rw [hi,charge,abs_le]
    split <;> omega

def endpoint (z : ℤ) := (decide (z < 0), min (rank z.natAbs) 32640)

theorem clip (z : ℤ) : finite (endpoint z) = rounded z := by
  simp only [endpoint,rounded,bits,pow_zero,mul_one,finite]
  by_cases lt : rank z.natAbs < 32640
  · simp only [min_eq_left lt.le,lt,↓reduceIte]
  · simp [min_eq_right (le_of_not_gt lt),lt]

theorem agree {x y z : ℤ} (le : x ≤ y) (hi : y ≤ z) (same : endpoint x = endpoint z) :
    endpoint x = endpoint y := by
  simp only [endpoint,Prod.mk.injEq,decide_eq_decide] at same ⊢
  have h := same.1
  refine ⟨by omega,?_⟩
  have up {u v : ℤ} (lt : u.natAbs ≤ v.natAbs) := min_le_min_right 32640 (order lt)
  by_cases neg : x < 0
  · exact le_antisymm (same.2.trans_le (up (u := z) (v := y) (by omega))) (up (by omega))
  · exact le_antisymm (up (by omega)) ((up (u := y) (v := z) (by omega)).trans_eq same.2.symm)

def run (ps : List Product) :=
  let c := cutoff ps
  let a := endpoint (amount ps (lo c) * 2^c)
  let b := endpoint (amount ps (hi c) * 2^c)
  if a = b then finite a
  else rounded (amount ps (head c) * 2^c + amount ps (tail c))

theorem tight (ps : List Product) (c : ℕ) :
    amount ps (lo c) * 2^c ≤ amount ps exact ∧
    amount ps exact ≤ amount ps (hi c) * 2^c := by
  unfold amount
  rw [← List.sum_map_mul_right,← List.sum_map_mul_right]
  exact ⟨List.sum_le_sum (fun p _ => (interval p c).1),
    List.sum_le_sum (fun p _ => (interval p c).2)⟩

theorem complete (ps : List Product) (c : ℕ) :
    amount ps (head c) * 2^c + amount ps (tail c) = amount ps exact := by
  unfold amount
  rw [← List.sum_map_mul_right,← List.sum_map_add]
  simp only [restore]

theorem correct (ps : List Product) : run ps = rounded (amount ps exact) := by
  unfold run
  dsimp only
  split
  next same =>
    obtain ⟨le,hi⟩ := tight ps (cutoff ps)
    rw [agree le hi same,clip]
  next => rw [complete]

theorem sequence (xs : List (Word × Word)) :
    run (xs.map (fun p => product p.1 p.2)) =
      rounded (xs.map (fun p => value p.1 * value p.2)).sum := by
  have eq (x y : Word) : exact (product x y) = value x * value y := by
    simp only [product,exact,value,signed,pow_add]
    ring
  simp [correct,amount,Function.comp_def,eq]

/-- Both sign buckets fit even if all omissions have the same sign. -/
theorem accumulator (ps : List Product) {c : ℕ} (ok : ∀ p ∈ ps, valid p)
    (wide : ∀ p ∈ ps, p.m ≠ 0 → p.e ≤ c+32) (size : ps.length ≤ 16384)
    (height : c ≤ 474) :
    amount ps (fun p => |head c p| * 2^(c+50) + |tail c p| * 2^50) < 2^586 := by
  have cap := charges ps ok wide
  have lim : amount ps (charge c) < 2^62 := by omega
  have lim' : amount ps (charge c) * 2^(c+50) < 2^586 := by
    refine lt_of_lt_of_le (mul_lt_mul_of_pos_right lim (by positivity : 0 < (2:ℤ)^(c+50))) ?_
    rw [← pow_add]
    exact pow_le_pow_right₀ (by decide) (by omega)
  refine lt_of_le_of_lt ?_ lim'
  unfold amount
  rw [← List.sum_map_mul_right]
  apply List.sum_le_sum
  intro p _
  rw [charge,add_mul]
  apply add_le_add le_rfl
  by_cases lt : p.e < c
  · rw [tail,ite_eq_left lt,pow_add,← mul_assoc]
    exact mul_le_mul_of_nonneg_right (paid p lt).1 (by positivity)
  · simp [tail,debt,lt]

theorem safe (xs : List (Word × Word)) (size : xs.length ≤ 16384)
    (ok : ∀ p ∈ xs, exponent p.1 ≠ 255 ∧ exponent p.2 ≠ 255) :
    let ps := xs.map (fun p => product p.1 p.2)
    let c := cutoff ps
    |amount ps (head c)| < 2^62 ∧ |amount ps (debt c)| < 2^62 ∧
    |amount ps (lo c)| < 2^62 ∧ |amount ps (hi c)| < 2^62 ∧
    amount ps (fun p => |head c p| * 2^(c+50) + |tail c p| * 2^50) < 2^586 := by
  let ps := xs.map (fun p => product p.1 p.2)
  have length : ps.length ≤ 16384 := by simpa [ps] using size
  have finite : ∀ p ∈ ps, valid p := by
    intro p mem
    obtain ⟨⟨x,y⟩,hmem,rfl⟩ := List.mem_map.mp mem
    exact (operands x y (ok (x,y) hmem).1 (ok (x,y) hmem).2).1
  obtain ⟨height,_,wide⟩ := anchor finite
  obtain ⟨a,b,c,d⟩ := noWrap ps finite wide length
  exact ⟨a,b,c,d,accumulator ps finite wide length height⟩

theorem correctFast (x : RoundedTree.Tree) (xs : List (Word × Word)) {n : ℕ}
    (pos : 0 < n) (limit : n ≤ 16384) (depth : RoundedTree.height x ≤ n)
    (terms : RoundedTree.total x = (xs.map (fun p => value p.1 * value p.2)).sum) :
    CertifiedWord.resolve x n (run (xs.map (fun p => product p.1 p.2))) =
      rounded (xs.map (fun p => value p.1 * value p.2)).sum := by
  rw [sequence,← terms,CertifiedWord.correct x pos limit depth]

end
end DotWindow
