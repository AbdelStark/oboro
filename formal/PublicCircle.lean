import CircleSteps
import M31Tower

/-! Regularity of the public M31 twin coset, including the fixed generator.
The resulting domain works over any field receiving the M31 coordinates. -/

namespace PublicCircle
open M31Tower CircleSteps QuadraticAlgebra
noncomputable section

set_option maxRecDepth 8192
set_option maxHeartbeats 900000
set_option exponentiation.threshold 512

def g : C2 := ⟨1717986917,1288490189⟩

private def doublings : ℕ → ℕ × ℕ
  | 0 => (1717986917,1288490189)
  | n+1 =>
    let w := doublings n
    ((w.1*w.1 + (p-1)*w.2*w.2) % p, (2*w.1*w.2) % p)

theorem unit : QuadraticAlgebra.norm g = 1 := by
  rw [norm_def]
  decide +kernel

theorem product (a b : C2) :
    a * b = ⟨a.re*b.re - a.im*b.im, a.re*b.im + a.im*b.re⟩ := by
  apply QuadraticAlgebra.ext <;> simp only [re_mul, im_mul] <;> ring

private theorem agrees (n : ℕ) :
    g ^ (2^n) = (⟨(doublings n).1, (doublings n).2⟩ : C2) := by
  induction n with
  | zero => rw [pow_zero, pow_one]; rfl
  | succ n ih =>
    rw [pow_succ, pow_mul, pow_two, ih, product, doublings]
    apply QuadraticAlgebra.ext <;>
      simp only [ZMod.natCast_mod, Nat.cast_add, Nat.cast_mul, Nat.cast_sub (by decide : 1 ≤ p),
        Nat.cast_two, Nat.cast_one, ZMod.natCast_self] <;> ring

theorem antipode : g^(2^30) = -1 := by
  have final : doublings 30 = (p-1,0) := by decide +kernel
  rw [agrees, final]
  apply QuadraticAlgebra.ext <;> decide +kernel

theorem primitive : IsPrimitiveRoot g (2^31) := by
  have ord : orderOf g = 2^(30+1) := by
    refine orderOf_eq_prime_pow (x := g) (n := 30) (p := 2) ?_ ?_
    · rw [antipode]
      intro h
      have ne : (-1 : F) ≠ 1 := by decide +kernel
      exact ne (by simpa using congrArg QuadraticAlgebra.re h)
    · rw [pow_succ, pow_mul, antipode]
      norm_num
  exact ord ▸ IsPrimitiveRoot.orderOf g

/-- Odd shift of the subgroup of order 2^n. -/
def root (n : ℕ) := g^(2^(30-n))
def point (n j : ℕ) := root n ^ (2*j+1)

theorem shift (n : ℕ) (small : n ≤ 30) : IsPrimitiveRoot (root n) (2^(n+1)) := by
  have pos : 0 < 2^(30-n) := by positivity
  have size : 2^31 = 2^(30-n) * 2^(n+1) := by
    rw [← pow_add, show 30-n+(n+1) = 31 by omega]
  have dvd : 2^(30-n) ∣ 2^31 := ⟨_, size⟩
  have gen := primitive.pow_of_dvd pos.ne' dvd
  exact (Nat.div_eq_of_eq_mul_right pos size) ▸ gen

theorem half (n : ℕ) (small : n ≤ 30) : root n ^ (2^n) = -1 := by
  rw [root, ← pow_mul, Nat.pow_sub_mul_pow _ small, antipode]

theorem square (n j : ℕ) (small : n+1 ≤ 30) :
    point (n+1) j ^ 2 = point n j := by
  have d : root (n+1)^2 = root n := by
    rw [root, root, ← pow_mul, ← pow_succ, show 30-(n+1)+1 = 30-n by omega]
  rw [point, ← pow_mul, mul_comm, pow_mul, d, point]

theorem next (n j : ℕ) (small : n ≤ 30) :
    point n (j+1) = point n j * g^(2^(31-n)) := by
  rw [point, point, show 2*(j+1)+1 = 2*j+1+2 by omega, pow_add, root, ← pow_mul g _ 2,
      ← pow_succ, show 30-n+1 = 31-n by omega]

theorem faithful (n : ℕ) (small : n ≤ 30) (i j : ℕ) (hi : i < 2^n) (hj : j < 2^n)
    (same : point n i = point n j) : i = j := by
  have eq := (shift n small).pow_inj (i := 2*i+1) (j := 2*j+1)
    (by rw [pow_succ]; omega) (by rw [pow_succ]; omega) same
  omega

theorem circle (n j : ℕ) : QuadraticAlgebra.norm (point n j) = 1 := by
  rw [point, root, map_pow, map_pow, unit, one_pow, one_pow]

theorem coordinates (n j : ℕ) : (point n j).re^2 + (point n j).im^2 = 1 := by
  have eq := circle n j
  rw [norm_def] at eq
  calc
    _ = (point n j).re * (point n j).re + 0 * (point n j).re * (point n j).im -
        (-1 : F) * (point n j).im * (point n j).im := by ring
    _ = _ := eq

theorem mirror (n j : ℕ) (small : n ≤ 30) (hj : j < 2^n) :
    point n (2^n-1-j) = star (point n j) := by
  have inv : point n j * point n (2^n-1-j) = 1 := by
    rw [point, point, ← pow_add, show 2*j+1+(2*(2^n-1-j)+1) = 2^(n+1) by rw [pow_succ]; omega]
    exact (shift n small).pow_eq_one
  have conj := algebraMap_norm_eq_mul_star (point n j)
  rw [circle, map_one] at conj
  exact mul_left_cancel₀ (left_ne_zero_of_mul_eq_one inv) (inv.trans conj)

theorem opposite (n j : ℕ) (small : n+1 ≤ 30) :
    point (n+1) (j+2^n) = -point (n+1) j := by
  have e : 2*(j+2^n)+1 = 2*j+1+2^(n+1) := by rw [pow_succ]; omega
  rw [point, point, e, pow_add, half _ small, mul_neg_one]

theorem different (n j : ℕ) (small : n ≤ 30) (pos : 0 < n) (hj : j < 2^n) :
    (point n j).im ≠ -(point n j).im := by
  intro eq
  have same : point n j = point n (2^n-1-j) := by
    rw [mirror _ _ small hj]
    exact QuadraticAlgebra.ext (by rw [re_star, zero_mul, add_zero]) (by rw [im_star]; exact eq)
  have he := faithful n small _ _ hj (by omega) same
  obtain ⟨r,rfl⟩ := Nat.exists_eq_succ_of_ne_zero pos.ne'
  rw [pow_succ] at hj he
  omega

theorem no_pole (n j : ℕ) (small : n ≤ 30) (pos : 0 < n) (hj : j < 2^n) :
    1 + (point n j).re ≠ 0 := by
  intro eq
  have bad : (point n j).re = -1 := eq_neg_of_add_eq_zero_right eq
  have circ := coordinates n j
  rw [bad, neg_sq, one_pow, add_eq_left] at circ
  have z := eq_zero_of_pow_eq_zero circ
  exact different n j small pos hj (by rw [z,neg_zero])

theorem cross (n j : ℕ) (small : n+1 ≤ 30) (pos : 0 < n) (hj : j < 2^n) :
    (point (n+1) j).re ≠ -(point (n+1) j).re := by
  intro eq
  have prod : (point n j).im = 0 := by
    rw [← square n j small, pow_two, product]
    dsimp only
    rw [mul_comm _ (point (n+1) j).re, ← add_mul, ← sub_neg_eq_add, sub_eq_zero.mpr eq,zero_mul]
  exact different n j (by omega) pos hj (by rw [prod,neg_zero])

theorem recurrence (n j : ℕ) (small : n+1 ≤ 30) :
    CircleDistance.dbl (point (n+1) j).re = (point n j).re := by
  rw [← square n j small, pow_two, product]
  dsimp only [CircleDistance.dbl]
  have sum := coordinates (n+1) j
  have y := eq_sub_of_add_eq' sum
  rw [← pow_two (point (n+1) j).im,y]
  ring

open CircleDistance
variable {K : Type} [Field K]

private theorem inverse (x y : K) (two : (2 : K) ≠ 0) (on : x^2+y^2=1)
    (np : 1+x ≠ 0) :
    let t := y / (1+x)
    den t ≠ 0 ∧ X t = x ∧ Y t = y := by
  let t := y / (1+x)
  have hy : t*(1+x) = y := div_mul_cancel₀ _ np
  have eq : den t * (1+x) = 2 := by
    apply mul_right_cancel₀ np
    calc
      _ = 1+2*x+(x^2 + (t*(1+x))^2) := by unfold den; ring
      _ = _ := by rw [hy, on]; ring
  have nz : den t ≠ 0 := left_ne_zero_of_mul_eq_one
    (show den t * ((1+x) / 2) = 1 by rw [← mul_div_assoc, eq, div_self two])
  refine ⟨nz, (div_eq_iff nz).mpr ?_, (div_eq_iff nz).mpr ?_⟩
  · apply mul_right_cancel₀ np
    change (1 + -1 * (t*t)) * (1+x) = x * den t * (1+x)
    calc
      _ = 2*(1+x)-den t*(1+x) := by unfold den; ring
      _ = _ := by rw [mul_assoc x, eq]; ring
  · apply mul_right_cancel₀ np
    change (t+t)*(1+x) = y * den t * (1+x)
    rw [add_mul, hy, mul_assoc y, eq, mul_two]

variable (ι : F →+* K)

def params (n : ℕ) (j : Fin (2^n)) : K :=
  ι ((point n j.val).im / (1+(point n j.val).re))

theorem recover (n : ℕ) (small : n ≤ 30) (pos : 0 < n) (j : Fin (2^n)) :
    den (params ι n j) ≠ 0 ∧ X (params ι n j) = ι (point n j.val).re ∧
    Y (params ι n j) = ι (point n j.val).im := by
  have nz : (2 : K) ≠ 0 := by
    simpa only [map_ofNat] using (map_ne_zero_iff ι ι.injective).mpr (by decide +kernel : (2 : F) ≠ 0)
  rw [params, map_div₀, map_add, map_one]
  exact inverse _ _ nz (by rw [← map_pow, ← map_pow, ← map_add, coordinates, map_one])
    (by rw [← map_one ι, ← map_add]; exact (map_ne_zero_iff ι ι.injective).mpr (no_pole _ _ small pos j.isLt))

theorem distinct (n : ℕ) (small : n ≤ 30) (pos : 0 < n) :
    Function.Injective (params ι n) := by
  intro i j eq
  have a := (recover ι _ small pos i).2
  have b := (recover ι _ small pos j).2
  rw [eq] at a
  exact Fin.ext (faithful _ small _ _ i.isLt j.isLt (QuadraticAlgebra.ext
    (ι.injective (a.1.symm.trans b.1)) (ι.injective (a.2.symm.trans b.2))))

private theorem reflects (n : ℕ) (small : n ≤ 30) (pos : 0 < n) :
    ∀ j < 2^n, YPair (cols (params ι n)) (ι (point n j).re) := by
  intro j hj
  let left : Fin (2^n) := ⟨j,hj⟩
  let right : Fin (2^n) := ⟨2^n-1-j,by omega⟩
  have inside (i : Fin (2^n)) : params ι n i ∈ cols (params ι n) :=
    List.mem_map.mpr ⟨i, Finset.mem_toList.mpr (Finset.mem_univ _), rfl⟩
  have a := (recover ι _ small pos left).2
  have b := (recover ι _ small pos right).2
  refine ⟨_, inside left, _, inside right, a.1, ?_, ?_⟩
  · rw [b.1, show right.val = 2^n-1-j from rfl, mirror _ _ small hj, re_star,
      zero_mul, add_zero]
  · rw [a.2, b.2, show right.val = 2^n-1-j from rfl, mirror _ _ small hj, im_star]
    exact fun eq => different _ _ small pos hj (ι.injective eq)

theorem pairs (d n : ℕ) (small : n ≤ 30) (width : d < n) (q : K → Prop)
    (all : ∀ j < 2^n, q (ι (point n j).re)) : Paired d q := by
  induction d generalizing n q with
  | zero => exact ⟨_,all 0 (by positivity)⟩
  | succ d ih =>
    cases n with
    | zero => omega
    | succ n =>
      apply ih n (by omega) (by omega)
      intro j hj
      have ne : ι (point (n+1) j).re ≠ -ι (point (n+1) j).re := by
        rw [← map_neg]
        exact fun eq => cross n j small (by omega) hj (ι.injective eq)
      refine ⟨_,ne, all j (by rw [pow_succ]; omega), ?_, ?_⟩
      · have sign := all (j + 2^n) (by rw [pow_succ]; omega)
        rw [opposite _ _ small, re_neg, map_neg] at sign
        exact sign
      · rw [← recurrence _ _ small]
        simp only [dbl, map_add, map_neg, map_mul, map_one]

theorem domain {d n e : ℕ} (size : n ≤ 30) (dim : d < n)
    (radius : 3*e < 2^n - 2^(d+1)) : Domain (params ι n) d e where
  inj := distinct ι n size (by omega)
  regular := by
    intro x h
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp h
    exact (recover ι _ size (by omega) i).1
  paired := pairs ι d n size dim _ (reflects ι _ size (by omega))
  radius := by rwa [Fintype.card_fin]

def embed : F →+* E16 :=
  (algebraMap E8 E16).comp ((algebraMap Q4 E8).comp
    ((algebraMap C2 Q4).comp (algebraMap F C2)))

/-- The four registered levels, with the largest permitted integral radii. -/
theorem levels :
    Domain (params embed 19) 17 87381 ∧
    Domain (params embed 16) 13 16383 ∧
    Domain (params embed 12) 9 1023 ∧
    Domain (params embed 8) 5 63 :=
  ⟨domain _ (by decide) (by decide) (by decide),
   domain _ (by decide) (by decide) (by decide),
   domain _ (by decide) (by decide) (by decide),
   domain _ (by decide) (by decide) (by decide)⟩

private def lowRow (c : K) : (d : ℕ) → Row K d
  | 0 => c
  | d+1 => (lowRow c d, lowRow (0 : K) d)

private def topRow : (d : ℕ) → Row K d
  | 0 => (1 : K)
  | d+1 => (lowRow (0 : K) d, topRow d)

private theorem low (c : K) (d : ℕ) (x : K) : rest d (lowRow c d) x = c := by
  induction d generalizing c x with
  | zero => rfl
  | succ d ih => simp only [lowRow, rest, ih, mul_zero, add_zero]

private theorem nonzero (d : ℕ) : topRow d ≠ lowRow (0 : K) d := by
  induction d with
  | zero => exact one_ne_zero (α := K)
  | succ d ih => exact fun eq => ih (congrArg Prod.snd eq)

-- Multiplying by the last basis product tracks the imaginary part on each
-- successive squared coset, with one factor of two per step.
private theorem top (r d j : ℕ) (small : r+d ≤ 30) :
    2^d * (ι (point (r+d) j).im * rest d (topRow d) (ι (point (r+d) j).re)) =
    ι (point r j).im := by
  induction d with
  | zero => simp only [Nat.add_zero, pow_zero, topRow, rest, one_mul, mul_one]
  | succ d ih =>
    have step : ι (point (r+d) j).im =
        2 * ι (point (r+d+1) j).re * ι (point (r+d+1) j).im := by
      rw [← square (r+d) j small, pow_two, product]
      dsimp only
      rw [map_add, map_mul, map_mul]
      ring
    have tw : dbl (ι (point (r+d+1) j).re) = ι (point (r+d) j).re := by
      rw [← recurrence (r+d) j small]
      simp only [dbl, map_add, map_neg, map_mul, map_one]
    rw [← ih (by omega), step, topRow, rest, low, ← Nat.add_assoc r d 1, tw, pow_succ]
    ring

private def offset (r : ℕ) (b : Bool) : Fin (2^(r+1)) :=
  ⟨if b then 2^r-1 else 0, by have := Nat.two_pow_pos r; rw [pow_succ]; split <;> omega⟩

private def copy (r d : ℕ) (x : Fin (2^d) × Bool) : Fin (2^(r+1+d)) :=
  Fin.cast (show 2^d * 2^(r+1) = 2^(r+1+d) by rw [mul_comm, ← pow_add])
    (finProdFinEquiv (x.1, offset r x.2))

private theorem copies (r d : ℕ) (pos : 0 < r) : Function.Injective (copy r d) := by
  have two := Nat.one_lt_pow (by omega : r ≠ 0) (by decide : 1 < 2)
  have different : Function.Injective (offset r) := by
    intro b c eq
    have := congrArg Fin.val eq
    cases b <;> cases c <;> simp only [offset, Bool.false_eq_true, ↓reduceIte] at this ⊢ <;> omega
  exact (Fin.cast_injective _).comp
    (finProdFinEquiv.injective.comp (Function.injective_id.prodMap different))

private theorem repeated (n j k : ℕ) (small : n ≤ 30) :
    point n (j+2^n*k) = point n j := by
  have exp : 2*(j+2^n*k)+1 = 2*j+1+2^(n+1)*k := by rw [pow_succ]; ring
  rw [point, point, exp, pow_add, pow_mul, (shift n small).pow_eq_one, one_pow, mul_one]

private theorem agreesAt (r d : ℕ) (small : r+1 ≤ 30) (x : Fin (2^d) × Bool) :
    (point (r+1) (copy r d x).val).im = (point (r+1) 0).im := by
  change (point (r+1) (finProdFinEquiv (x.1, offset r x.2)).val).im = _
  rw [finProdFinEquiv_apply_val, repeated _ _ _ small]
  have mirrored := mirror (r+1) 0 small (Nat.two_pow_pos _)
  rw [show 2^(r+1)-1-0 = 2^r-1+2^r by have := Nat.two_pow_pos r; rw [pow_succ]; omega,
      opposite _ _ small] at mirrored
  have same := congrArg QuadraticAlgebra.im mirrored
  rw [im_neg, im_star, neg_inj] at same
  simp only [offset]
  split
  · exact same
  · rfl

open Finset
open scoped Classical in
def distanceOn (n d : ℕ) (a b : Row K d × Row K d) :=
  (univ.filter fun i : Fin (2^n) => eval d a (params ι n i) ≠ eval d b (params ι n i)).card

theorem lower {n d e : ℕ} (dom : Domain (params ι n) d e)
    (a b : Row K d × Row K d) (ne : a ≠ b) :
    2^n - 2^(d+1) ≤ distanceOn ι n d a b := by
  classical
  have nd : (cols (params ι n)).Nodup := List.Nodup.map dom.inj (nodup_toList _)
  have bound := CircleDistance.distance d _ nd dom.regular dom.paired ne
  unfold cols at bound
  rw [List.filter_map, List.length_map, List.length_map, length_toList, card_univ,
      Fintype.card_fin] at bound
  let p := fun i : Fin (2^n) => eval d a (params ι n i) ≠ eval d b (params ι n i)
  have nodes := (nodup_toList (univ : Finset _)).sublist
    (List.filter_sublist (p := fun i => decide (p i)))
  change 2^n - 2^(d+1) ≤ ((univ : Finset _).toList.filter (fun i => decide (p i))).length at bound
  rw [← List.toFinset_card_of_nodup nodes, List.toFinset_filter, toList_toFinset] at bound
  simp only [decide_eq_true_eq] at bound
  exact bound

/-- Attained by the last coefficient minus its value at column zero, exactly
the test vector used by the independent Rust FFT check. -/
theorem tight (r d : ℕ) (small : r+1+d ≤ 30) (pos : 0 < r) :
    ∃ a b : Row K d × Row K d, a ≠ b ∧
      distanceOn ι (r+1+d) d a b = 2^(r+1+d) - 2^(d+1) := by
  classical
  let n := r+1+d
  let z := ι (point n 0).im * rest d (topRow d) (ι (point n 0).re)
  let a := (lowRow (-z) d, topRow (K := K) d)
  let b := (lowRow (0 : K) d, lowRow (0 : K) d)
  have ne : a ≠ b := fun eq => nonzero d (congrArg Prod.snd eq)
  refine ⟨a,b,ne,le_antisymm ?_ ?_⟩
  · have nz : (2 : K) ≠ 0 := by
      simpa only [map_ofNat] using
        (map_ne_zero_iff ι ι.injective).mpr (by decide +kernel : (2 : F) ≠ 0)
    let equal := fun i : Fin (2^n) => eval d a (params ι n i) = eval d b (params ι n i)
    have sub : univ.image (copy r d) ⊆ univ.filter equal := by
      intro i hi
      obtain ⟨j,_,rfl⟩ := mem_image.mp hi
      have val : ι (point n (copy r d j).val).im *
          rest d (topRow d) (ι (point n (copy r d j).val).re) = z := by
        apply mul_left_cancel₀ (pow_ne_zero d nz)
        dsimp only [z,n]
        rw [top ι (r+1) d _ small, top ι (r+1) d _ small, agreesAt _ _ (by omega)]
      obtain ⟨_,hx,hy⟩ := recover ι n small (by omega) (copy r d j)
      apply mem_filter.mpr
      refine ⟨mem_univ _, ?_⟩
      simp only [equal,a,b,eval,low,hx,hy,val,neg_add_cancel,mul_zero,add_zero]
    have count := card_le_card sub
    rw [card_image_of_injective _ (copies r d pos), card_univ, Fintype.card_prod,
      Fintype.card_fin, Fintype.card_bool, ← pow_succ] at count
    have split := card_filter_add_card_filter_not (s := univ) equal
    rw [card_univ, Fintype.card_fin] at split
    change (univ.filter fun i => ¬ equal i).card ≤ 2^n - 2^(d+1)
    omega
  · have rad : 3*0 < 2^n - 2^(d+1) := by
      have h := Nat.pow_lt_pow_right (by decide : 1 < 2) (by omega : d+1 < n)
      omega
    exact lower ι (domain ι small (by omega) rad) _ _ ne

end
end PublicCircle

#print axioms PublicCircle.levels
#print axioms PublicCircle.lower
#print axioms PublicCircle.tight
