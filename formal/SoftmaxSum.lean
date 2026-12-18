import ScaledScore

/-! Exact denominator and provisional significand in normalize_bf16_exp_terms.
Each input is a nonnegative BF16 representative no greater than one. -/
namespace SoftmaxSum
open ScaledScore (mant power mag middle)
noncomputable section

set_option maxHeartbeats 850000
set_option exponentiation.threshold 800
set_option maxRecDepth 8192

variable {i d h r m u p n q : ℕ}

def hi (i : ℕ) := if 101 ≤ power i then mant i * 2^(power i-101) else 0
def lo (i : ℕ) := if 101 ≤ power i then 0 else mag i
def sum (xs : List ℕ) := (xs.map mag).sum
def high (xs : List ℕ) := (xs.map hi).sum
def low (xs : List ℕ) := (xs.map lo).sum

theorem unit : mag 16256 = 2^133 := by decide

theorem splitWord (i : ℕ) : hi i * 2^101 + lo i = mag i := by
  unfold hi lo
  split
  · rename_i h
    rw [add_zero,mul_assoc,← pow_add,Nat.sub_add_cancel h]
    rfl
  · simp

theorem splitSum (xs : List ℕ) : high xs * 2^101 + low xs = sum xs := by
  unfold high low sum
  induction xs with
  | nil => simp
  | cons i xs ih =>
    simp only [List.map_cons,List.sum_cons,add_mul]
    rw [add_add_add_comm,splitWord,ih]

theorem lowSmall (i : ℕ) : lo i ≤ 255 * 2^100 := by
  unfold lo
  split
  · exact Nat.zero_le _
  · unfold mag
    exact Nat.mul_le_mul (by have := ScaledScore.limit i; omega)
      (Nat.pow_le_pow_right (by decide) (by omega))

def Valid (xs : List ℕ) := xs.length ≤ 1024 ∧ 16256 ∈ xs ∧ ∀ i ∈ xs, i ≤ 16256
def Fits (d : ℕ) := 2^133 ≤ d ∧ d ≤ 2^143

variable {xs : List ℕ}

theorem size (a : Valid xs) : Fits (sum xs) := by
  have large := List.single_le_sum (l := xs.map mag) (fun _ _ => Nat.zero_le _)
    (mag 16256) (List.mem_map_of_mem a.2.1)
  have small := (xs.map mag).sum_le_length_nsmul (mag 16256) fun y hy => by
    obtain ⟨i,h,rfl⟩ := List.mem_map.mp hy
    exact ScaledScore.increasing.monotone (a.2.2 i h)
  rw [List.length_map,smul_eq_mul] at small
  rw [unit] at large small
  have := a.1
  unfold Fits sum
  omega

theorem carries (a : Valid xs) :
    low xs < 2^118 ∧ high xs ≤ 2^42 ∧
    high xs + low xs / 2^101 = sum xs / 2^101 ∧
    low xs % 2^101 = sum xs % 2^101 := by
  have small := (xs.map lo).sum_le_length_nsmul (255 * 2^100) fun y hy => by
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp hy
    exact lowSmall i
  rw [List.length_map,smul_eq_mul] at small
  change low xs ≤ _ at small
  have := a.1
  have len := (size a).2
  have dec := splitSum xs
  omega

theorem head (a : Fits d) :
    2^32 ≤ d/2^101 ∧ d/2^101 ≤ 2^42 ∧ 32 ≤ (d/2^101).log2 ∧ (d/2^101).log2 ≤ 42 := by
  obtain ⟨a,b⟩ := a
  have nz : d/2^101 ≠ 0 := by omega
  have lower := Nat.log2_lt (k := 32) nz
  have upper := Nat.log2_lt (k := 43) nz
  omega

def initial (h r : ℕ) := power r - (h.log2 - 32 + 1)
def num (r p : ℕ) := mant r * 2^(32+power r-p)

theorem shift (a : Fits d) (eq : h = d/2^101) (hp : p = initial h r) :
    p ≤ power r ∧ 32+power r-p ≤ h.log2+1 ∧ h.log2+1 ≤ 43 ∧
    (p ≠ 0 → 32+power r-p = h.log2+1) := by
  subst h p
  have := head a
  unfold initial
  omega

theorem upper (a : Fits d) (eq : h = d/2^101) (hp : p = initial h r) :
    num r p < 2^51 ∧ num r p / h ≤ 510 := by
  have lim := (shift a eq hp).2
  have mh : 2^32 ≤ h := by rw [eq]; exact (head a).1
  have bound : num r p ≤ 255 * 2^(h.log2+1) :=
    Nat.mul_le_mul (by have := ScaledScore.limit r; omega)
      (Nat.pow_le_pow_right (by decide) lim.1)
  have size := Nat.pow_le_pow_right (n := 2) (by decide) lim.2.1
  rw [pow_succ] at bound
  have below := Nat.log2_self_le (n := h) (by omega)
  rw [pow_succ] at size
  refine ⟨by omega,Nat.le_of_lt_succ ?_⟩
  rw [Nat.div_lt_iff_lt_mul (by omega : 0 < h)]
  omega

theorem lower (a : Fits d) (eq : h = d/2^101) (hp : p = initial h r) (pos : p ≠ 0) :
    128 ≤ num r p / h := by
  have lim := shift a eq hp
  have big : 128 ≤ mant r := by
    have := lim.1
    unfold mant
    unfold power at this
    split <;> omega
  have nz : 0 < h := by rw [eq]; have := head a; omega
  rw [Nat.le_div_iff_mul_le nz,num,lim.2.2.2 pos]
  exact Nat.mul_le_mul big Nat.lt_log2_self.le

theorem normalize (a : Fits d) (eq : h = d/2^101) (hp : p = initial h r)
    (carry : 256 ≤ num r p / h) :
    p+1 ≤ power r ∧ num r (p+1) = num r p / 2 ∧
    num r (p+1)/h = num r p/h/2 ∧ 128 ≤ num r (p+1)/h ∧ num r (p+1)/h < 256 := by
  have lo : 2^32 ≤ h := by rw [eq]; exact (head a).1
  have bound := (upper a eq hp).2
  have le := (shift a eq hp).1
  have lt : p < power r := by
    by_contra! contra
    rw [Nat.le_div_iff_mul_le (by omega : 0 < h),num,
      show 32+power r-p = 32 by omega] at carry
    have := ScaledScore.limit r
    omega
  have twice : num r p = num r (p+1) * 2 := by
    rw [num,num,show 32+power r-p = 32+power r-(p+1)+1 by omega,pow_succ,mul_assoc]
  have half : num r (p+1) = num r p / 2 := by omega
  have div : num r (p+1)/h = num r p/h/2 := by
    rw [half,Nat.div_div_eq_div_mul,Nat.div_div_eq_div_mul,mul_comm 2 h]
  exact ⟨lt,half,div,by omega,by omega⟩

structure Ratio where
  scale : ℕ
  numerator : ℕ
  lower : ℕ

def approx (h r : ℕ) : Ratio :=
  let p := initial h r
  let n := num r p
  let q := n / h
  if 256 ≤ q then ⟨p+1,n/2,q/2⟩ else ⟨p,n,q⟩

structure Format (h r : ℕ) (b : Ratio) : Prop where
  offset : b.scale ≤ power r
  numerator : b.numerator = num r b.scale
  room : b.numerator < 2^51
  floor : b.lower = b.numerator/h
  small : b.lower < 256
  normal : b.scale ≠ 0 → 128 ≤ b.lower

theorem digits (a : Fits d) (eq : h = d/2^101) (r : ℕ) :
    Format h r (approx h r) := by
  let p := initial h r
  obtain ⟨m,_⟩ := upper a eq (show p = initial h r from rfl)
  unfold approx
  dsimp only
  split
  · rename_i b
    obtain ⟨l,u,v,z,y⟩ := normalize a eq (show p = initial h r from rfl) b
    have div : num r p / h / 2 = num r p / 2 / h := by rw [← v,u]
    refine ⟨l,u.symm,?_,div,?_,?_⟩
    · exact lt_of_le_of_lt (Nat.div_le_self _ 2) m
    · rw [← v]; exact y
    · rw [← v]; exact fun _ => z
  · exact ⟨(shift a eq rfl).1,rfl,m,rfl,by dsimp only; omega,lower a eq rfl⟩

theorem grid (hp : p ≤ power r) :
    num r p * 2^101 * 2^p = mag r * 2^133 := by
  rw [num,mag,mul_assoc,mul_assoc,← pow_add,← pow_add,mul_assoc,← pow_add]
  rw [show 32+power r-p+(101+p) = power r+133 by omega]

end
end SoftmaxSum
