import SparseOrder
import ResidualAdd

/-! The exact public RMS denominator in units of 2^-266. Represent
it on the ExactDot grid by shifting left 50 more places. -/
namespace RmsGrid
open Bf16Grid (Word value exponent magnitude shift negative)
open ResidualAdd (signed)
open MagnitudeWords (valid B fill zeros)
noncomputable section
set_option maxHeartbeats 850000
set_option exponentiation.threshold 1500
set_option maxRecDepth 8192

abbrev FloatBits := Fin (2^32)

def field (u : FloatBits) := u.val / 2^23 % 256
def mant (u : FloatBits) := u.val % 2^23 + if field u = 0 then 0 else 2^23
def eps (u : FloatBits) := mant u * 2^(field u - 1 + 117)
def allowed (u : FloatBits) := 0 < u.val ∧ u.val < 0x7f800000

theorem decoded {u : FloatBits} (h : allowed u) :
    (if field u = 0 then -149 else (field u : ℤ)-150)+266 = (field u - 1 : ℕ)+ (117 : ℤ) ∧
    field u < 255 ∧ 0 < mant u ∧ mant u < 2^24 ∧ 0 < eps u ∧ eps u < 2^394 := by
  have d : field u < 255 := by unfold allowed field at *;omega
  have p : 0 < mant u ∧ mant u < 2^24 := by
    unfold mant
    unfold field allowed at *
    split <;> omega
  have a : 2^(field u - 1 + 117) ≤ 2^370 :=
    Nat.pow_le_pow_right (by decide) (by omega)
  have f := (Nat.mul_le_mul_left (mant u) a).trans_lt
    (Nat.mul_lt_mul_of_pos_right p.2 (by decide))
  exact ⟨by split <;> omega,d,p.1,p.2,Nat.mul_pos p.1 (by positivity),by
    rw [show (394 : ℕ) = 24+370 by rfl,pow_add]; exact f⟩

theorem llama : allowed 0x3727c5ac ∧ eps 0x3727c5ac = 10995116*2^226 := by unfold allowed; decide

theorem unpack (x : Word) : value x = signed x * 2^shift x := by
  simp only [value,signed]
  split <;> ring

def sq (x : Word) := (value x).natAbs^2

theorem square (x : Word) (ok : exponent x ≠ 255) :
    shift x ≤ 253 ∧ sq x = magnitude x ^ 2 * 2^(2*shift x) ∧ sq x < 2^522 := by
  have fit : shift x ≤ 253 := by unfold shift;unfold exponent at *;omega
  have e : sq x = magnitude x ^ 2 * 2^(2*shift x) := by
    rw [sq,unpack,Int.natAbs_mul,Int.natAbs_pow,ResidualAdd.size,mul_pow,
      Nat.mul_comm 2 (shift x),pow_mul]
    rfl
  have p : magnitude x ^ 2 < 2^16 :=
    Nat.pow_lt_pow_left (Bf16Grid.finite_width x) (by decide)
  have q : 2^(2*shift x) ≤ 2^506 := Nat.pow_le_pow_right (by decide) (by omega)
  refine ⟨fit,e,?_⟩
  rw [e,show (522:ℕ) = 16+506 by rfl,pow_add]
  exact (Nat.mul_le_mul_left _ q).trans_lt (Nat.mul_lt_mul_of_pos_right p (by positivity))

def denom (u : FloatBits) (xs : List Word) := xs.length * eps u + (xs.map sq).sum
def within (xs : List Word) := 0 < xs.length ∧ xs.length ≤ 16384 ∧ ∀ x ∈ xs, exponent x ≠ 255

variable {xs : List Word} {u : FloatBits}

theorem size (a : allowed u) (h : within xs) : 0 < denom u xs ∧ denom u xs < 2^537 := by
  obtain ⟨len,cap,ok⟩ := h
  obtain ⟨_,_,_,_,pos,lim⟩ := decoded a
  have bound : ∀ ys : List Word, (∀ x ∈ ys, exponent x ≠ 255) →
      (ys.map sq).sum ≤ ys.length * 2^522 := by
    intro ys
    induction ys with
    | nil => simp
    | cons x ys ih =>
      intro e
      have sub := ih (fun y m => e y (List.mem_cons_of_mem _ m))
      have p := (square x (e x (by simp))).2.2
      rw [List.map_cons,List.sum_cons,List.length_cons,Nat.succ_mul]
      omega
  have first := Nat.mul_le_mul cap lim.le
  have rest := bound xs ok
  have k := Nat.mul_le_mul_right (2^522) cap
  have seed := Nat.mul_pos len pos
  unfold denom
  omega

def amounts (u : FloatBits) (xs : List Word) : List ℕ :=
  (xs.length * eps u * 2^50) :: xs.map (fun x => sq x * 2^50)

theorem aligned (u : FloatBits) (xs : List Word) :
    (amounts u xs).sum = denom u xs*2^50 := by
  have e : (xs.map (fun x => sq x * 2^50)).sum = (xs.map sq).sum*2^50 := by
    induction xs with
    | nil => simp
    | cons x xs ih => rw [List.map_cons,List.map_cons,List.sum_cons,List.sum_cons,ih,add_mul]
  rw [amounts,List.sum_cons,e,denom,add_mul]

theorem inserted {zs p n : List ℕ} (a : valid p)
    (cap : MagnitudeWords.read p + zs.sum < B^p.length) :
    ∃ r, fill (zs.map Int.ofNat) p n = some (r,n) ∧ valid r ∧ r.length = p.length ∧
      MagnitudeWords.read r = MagnitudeWords.read p + zs.sum := by
  induction zs generalizing p with
  | nil => exact ⟨p,rfl,a,rfl,by simp⟩
  | cons z zs ih =>
    rw [List.sum_cons] at cap
    obtain ⟨eq,ok⟩ := MagnitudeWords.addExact p z (by omega)
    obtain ⟨b,l⟩ := MagnitudeWords.addSize p z 0
    obtain ⟨r,h,v,s,g⟩ := ih b (by rw [eq,l];omega)
    refine ⟨r,?_,v,s.trans l,?_⟩
    · simp only [List.map_cons,fill,Int.ofNat_eq_natCast,Int.natCast_nonneg,
        not_lt.mpr,ite_false,Int.natAbs_natCast,ok,ite_true]
      exact h
    · rw [g,eq,List.sum_cons,add_assoc]

def build (u : FloatBits) (xs : List Word) :=
  fill ((amounts u xs).map Int.ofNat) (zeros 10) (zeros 10)

theorem stored (a : allowed u) (h : within xs) :
    ∃ r, build u xs = some (r,zeros 10) ∧ valid r ∧ r.length = 10 ∧
      MagnitudeWords.read r = denom u xs * 2^50 := by
  obtain ⟨v,e,w⟩ := MagnitudeWords.empty 10
  have cap := (size a h).2
  have p := inserted (zs := amounts u xs) (n := zeros 10) v
  obtain ⟨r,c,b,s,t⟩ := p (by rw [e,w,aligned];unfold B;omega)
  exact ⟨r,c,b,s.trans w,by rw [t,e,zero_add,aligned]⟩

def factors (x g : Word) : ℤ := signed x * signed g
def offset (x g y : Word) : ℤ :=
  2 * ((shift x : ℤ) + shift g - shift y - 133) + 316

theorem limits (x g y : Word) (d : ℕ) (cap : d ≤ 16384) (j : ℤ)
    (ex : exponent x ≠ 255) (eg : exponent g ≠ 255) (ey : exponent y ≠ 255) (range : signed y-1 ≤ j ∧ j ≤ signed y+1) :
    j.natAbs^2 < B ∧ (factors x g).natAbs^2*d < B ∧ -456 ≤ offset x g y ∧
      offset x g y ≤ 1062 := by
  have v := Bf16Grid.finite_width y
  have p := ResidualAdd.size y
  have q : j.natAbs ≤ 256 := by omega
  have b : (factors x g).natAbs ≤ 255*255 := by
    rw [factors,Int.natAbs_mul,ResidualAdd.size,ResidualAdd.size]
    exact Nat.mul_le_mul (Nat.le_of_lt_succ (Bf16Grid.finite_width x))
      (Nat.le_of_lt_succ (Bf16Grid.finite_width g))
  have lhs := Nat.pow_le_pow_left q 2
  have rhs := Nat.mul_le_mul (Nat.pow_le_pow_left b 2) cap
  unfold B offset shift exponent at *
  omega

def endpoint (y : Word) (j : ℤ) := j * (2:ℤ)^shift y
def lhs (den : ℕ) (y : Word) (j : ℤ) := den * (endpoint y j).natAbs^2
def rhs (d : ℕ) (x g : Word) := (value x * value g).natAbs^2*d

theorem same (a b k : ℕ) (h : 0 < k) :
    SparseOrder.order (a*k) (b*k) = SparseOrder.order a b := by
  simp only [SparseOrder.order,mul_lt_mul_iff_left₀ h]

theorem left (den : ℕ) (y : Word) (j : ℤ) :
    den*2^50*j.natAbs^2*2^512 = lhs den y j*2^(562-2*shift y) := by
  have e : 2*shift y + (562-2*shift y) = 562 := by unfold shift exponent;omega
  rw [lhs,endpoint,Int.natAbs_mul,Int.natAbs_pow,mul_pow,← pow_mul,
    show (2:ℤ).natAbs = 2 by rfl,Nat.mul_comm (shift y) 2]
  calc
    _ = den*j.natAbs^2*2^(562:ℕ) := by ring
    _ = _ := by
      conv => lhs;rw [← e,pow_add]
      ring

theorem right (d : ℕ) (x g y : Word) :
    (factors x g).natAbs^2*d * 2^(offset x g y+64*8).toNat =
    rhs d x g*2^(562-2*shift y) := by
  have e : (offset x g y+64*8).toNat = (shift x+shift g)*2 + (562-2*shift y) := by
    unfold offset shift exponent;omega
  have q : value x*value g = factors x g * 2^(shift x+shift g) := by
    rw [unpack,unpack,factors,pow_add];ring
  rw [e,rhs,q,Int.natAbs_mul,Int.natAbs_pow,mul_pow,← pow_mul,
    show (2:ℤ).natAbs = 2 by rfl,pow_add]
  ring

theorem exactCmp (r : List ℕ) (ok : valid r) (den : ℕ)
    (read : MagnitudeWords.read r = den*2^50)
    (x g y : Word) (d : ℕ) (cap : d ≤ 16384) (j : ℤ)
    (ex : exponent x ≠ 255) (eg : exponent g ≠ 255) (ey : exponent y ≠ 255)
    (range : signed y-1 ≤ j ∧ j ≤ signed y+1) :
    SparseOrder.cmp r (j.natAbs^2) ((factors x g).natAbs^2*d) (offset x g y) =
      SparseOrder.order (lhs den y j) (rhs d x g) := by
  obtain ⟨f,c,v,_⟩ := limits x g y d cap j ex eg ey range
  rw [SparseOrder.compare (t:=8) ok f c _ (by decide) (by omega),read,
    show 64*(8:ℤ).toNat = 512 by decide,left,right,same _ _ _ (by positivity)]

end
end RmsGrid
