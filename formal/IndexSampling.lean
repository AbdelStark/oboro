import Std

/-! A counting lemma for one layer of the public index expansion.
There are n independently filled addresses, each with M possible outputs.
Exactly b outputs are marked. No quantum or cryptographic assumptions. -/

namespace IndexSampling

private def fall (x : Nat) : Nat → Nat
  | 0 => 1
  | r + 1 => x * fall (x - 1) r

private theorem next (x r : Nat) :
    fall (x + 1) (r + 1) = fall x (r + 1) + (r + 1) * fall x r := by
  induction r generalizing x with
  | zero => simp [fall]
  | succ r ih =>
    cases x with
    | zero => simp [fall]
    | succ y =>
      have h := ih y
      have j : fall (y + 1) (r + 1) = (y + 1) * fall y r := rfl
      change (y + 2) * fall (y + 1) (r + 1) =
        (y + 1) * fall y (r + 1) + (r + 2) * fall (y + 1) (r + 1)
      grind

/-- Sum of f(number of marked draws) with multiplicity over all table fillings. -/
def total (M b : Nat) : Nat → (Nat → Nat) → Nat
  | 0, f => f 0
  | n + 1, f => b * total M b n (fun x => f (x + 1)) + (M - b) * total M b n f

/-- Sum over every vector of n table outputs in the given alphabet, weighting a
vector with f applied to its number of marked entries. -/
def fillings {α : Type} (alphabet : List α) (marked : α → Bool) : Nat → (Nat → Nat) → Nat
  | 0, f => f 0
  | n + 1, f => (alphabet.map fun y =>
      fillings alphabet marked n (fun x => if marked y then f (x + 1) else f x)).sum

private theorem choices {α : Type} (alphabet : List α) (marked : α → Bool) (a b : Nat) :
    (alphabet.map (fun y => if marked y then a else b)).sum =
    (alphabet.filter marked).length * a + (alphabet.length - (alphabet.filter marked).length) * b := by
  induction alphabet with
  | nil => simp
  | cons y ys ih =>
    have h := List.length_filter_le marked ys
    cases mask : marked y with
    | false =>
      have rem : ys.length + 1 - (ys.filter marked).length =
          ys.length - (ys.filter marked).length + 1 := by omega
      simp [mask, ih, rem]
      grind
    | true =>
      simp [mask, ih]
      grind

/-- Grouping each draw by membership gives exactly the binomial count. -/
theorem count {α : Type} (alphabet : List α) (marked : α → Bool) (n : Nat) (f : Nat → Nat) :
    fillings alphabet marked n f = total alphabet.length (alphabet.filter marked).length n f := by
  induction n generalizing f with
  | zero => rfl
  | succ n ih =>
    rw [fillings, total, ← choices]
    congr 1
    apply List.map_congr_left
    intro y _
    cases marked y <;> simp [ih]

private theorem linear (M b n k : Nat) (f g : Nat → Nat) :
    total M b n (fun x => f x + k * g x) = total M b n f + k * total M b n g := by
  induction n generalizing f g with
  | zero => rfl
  | succ n ih =>
    simp only [total, ih]
    grind

private theorem moment {M b : Nat} (hb : b ≤ M) (n r : Nat) :
    M ^ r * total M b n (fun x => fall x r) = M ^ n * fall n r * b ^ r := by
  induction n generalizing r with
  | zero =>
    cases r <;> simp [total, fall]
  | succ n ih =>
    have add : b + (M - b) = M := by omega
    cases r with
    | zero =>
      have p := ih 0
      simp only [Nat.pow_zero, fall, Nat.mul_one, Nat.one_mul] at p
      simp only [total, Nat.pow_zero, fall, Nat.mul_one, Nat.one_mul, Nat.pow_succ]
      rw [← Nat.add_mul, add, p, Nat.mul_comm]
    | succ r =>
      have step : total M b (n + 1) (fun x => fall x (r + 1)) =
          M * total M b n (fun x => fall x (r + 1)) +
          b * (r + 1) * total M b n (fun x => fall x r) := by
        rw [total]
        simp only [next]
        rw [linear M b n (r + 1) (fun x => fall x (r + 1)) (fun x => fall x r)]
        grind
      rw [step, Nat.mul_add, next n r]
      have h := ih (r + 1)
      have j := ih r
      rw [Nat.mul_left_comm _ M, h, Nat.pow_succ M r, Nat.pow_succ M n, Nat.pow_succ b r]
      rw [show M ^ r * M * (b * (r + 1) * total M b n (fun x => fall x r)) =
        M * b * (r + 1) * (M ^ r * total M b n (fun x => fall x r)) by ac_rfl, j]
      grind

private theorem double (k : Nat) (hk : k > 0) : 2 * k ^ k ≤ (k + 1) ^ k := by
  have grow (n : Nat) : (k + n) * k ^ n ≤ k * (k + 1) ^ n := by
    induction n with
    | zero => simp
    | succ n ih =>
      have h := Nat.mul_le_mul_right (k + 1) ih
      rw [Nat.pow_succ, Nat.pow_succ]
      grind
  apply Nat.le_of_mul_le_mul_left _ hk
  have h := grow k
  grind

private theorem upper (x r : Nat) : fall x r ≤ x ^ r := by
  induction r generalizing x with
  | zero => simp [fall]
  | succ r ih =>
    rw [fall, Nat.pow_succ, Nat.mul_comm _ x]
    exact Nat.mul_le_mul_left x (Nat.le_trans (ih (x - 1))
      (Nat.pow_le_pow_left (Nat.sub_le x 1) r))

private theorem lower (x r t : Nat) (h : t + r ≤ x) : t ^ r ≤ fall x r := by
  induction r generalizing x with
  | zero => simp [fall]
  | succ r ih =>
    rw [fall, Nat.pow_succ, Nat.mul_comm _ t]
    exact Nat.mul_le_mul (by omega) (ih (x - 1) (by omega))

private theorem scale (M b n a : Nat) (f g : Nat → Nat)
    (h : ∀ x, a * f x ≤ g x) :
    a * total M b n f ≤ total M b n g := by
  induction n generalizing f g with
  | zero => exact h 0
  | succ n ih =>
    simp only [total, Nat.mul_add a, Nat.mul_left_comm a b, Nat.mul_left_comm a (M - b)]
    exact Nat.add_le_add (Nat.mul_le_mul_left _ (ih _ _ (fun x => h (x + 1))))
      (Nat.mul_le_mul_left _ (ih _ _ h))

private theorem power {n b M t k : Nat} (hk : k > 0) (s : Nat)
    (h : n * b * (k + 1) ≤ M * t * k) :
    (n * b) ^ (k * s) * 2 ^ s ≤ (M * t) ^ (k * s) := by
  have one : (n * b) ^ k * 2 ≤ (M * t) ^ k := by
    apply Nat.le_of_mul_le_mul_left _ (Nat.pow_pos (n := k) hk)
    calc
      _ = (n * b) ^ k * (2 * k ^ k) := by ac_rfl
      _ ≤ (n * b) ^ k * (k + 1) ^ k := Nat.mul_le_mul_left _ (double k hk)
      _ = (n * b * (k + 1)) ^ k := (Nat.mul_pow _ _ _).symm
      _ ≤ (M * t * k) ^ k := Nat.pow_le_pow_left h k
      _ = _ := by rw [Nat.mul_pow, Nat.mul_comm]
  rw [Nat.pow_mul, Nat.pow_mul, ← Nat.mul_pow]
  exact Nat.pow_le_pow_left one s

/-- If t is at least (1 + 1/k) times the mean, the fraction of assignments
with at least t + k*s marks is at most 2^(-s). -/
theorem tail {n M b k t : Nat} (s : Nat) (hm : M > 0) (hb : b ≤ M)
    (hk : k > 0) (ht : t > 0) (h : n * b * (k + 1) ≤ M * t * k) :
    2 ^ s * total M b n (fun x => if t + k * s ≤ x then 1 else 0) ≤ M ^ n := by
  let r := k * s
  let event := fun x => if t + r ≤ x then 1 else 0
  have comp : t ^ r * total M b n event ≤ total M b n (fun x => fall x r) := by
    apply scale
    intro x
    unfold event
    split
    · simpa only [Nat.mul_one] using lower x r t (by assumption)
    · simp
  have est : (M * t) ^ r * total M b n event ≤ M ^ n * (n * b) ^ r := by
    rw [Nat.mul_pow, Nat.mul_assoc]
    apply Nat.le_trans (Nat.mul_le_mul_left (M ^ r) comp)
    rw [moment hb, Nat.mul_pow, ← Nat.mul_assoc]
    exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ (upper _ _))
  apply Nat.le_of_mul_le_mul_left _ (Nat.pow_pos (n := r) (Nat.mul_pos hm ht))
  calc
    _ = ((M * t) ^ r * total M b n event) * 2 ^ s := by unfold r event; ac_rfl
    _ ≤ M ^ n * (n * b) ^ r * 2 ^ s := Nat.mul_le_mul_right _ est
    _ = M ^ n * ((n * b) ^ r * 2 ^ s) := Nat.mul_assoc _ _ _
    _ ≤ M ^ n * (M * t) ^ r := Nat.mul_le_mul_left _ (power hk s h)
    _ = _ := Nat.mul_comm _ _

/-- Bound the number of child assignments when tracing one endpoint backwards. -/
theorem point {M b j L : Nat} (hL : L > 0) (hm : M > 0) (hb : b ≤ M) (hj : j > 0)
    (bound : b ≤ L * j ^ 2) :
    2 ^ L * total M b M (fun x => if L * (j + 1) ^ 2 ≤ x then 1 else 0) ≤ M ^ M := by
  let t := L * (j * (j + 1) + 1)
  have cut : L * (j + 1) ^ 2 = t + j * L := by unfold t; grind
  have ratio : M * b * (j + 1) ≤ M * t * j := by
    have h := Nat.mul_le_mul_right (j + 1) (Nat.mul_le_mul_left M bound)
    unfold t
    grind
  rw [cut]
  exact tail L hm hb hj (Nat.mul_pos hL (Nat.succ_pos _)) ratio

/-- A threshold at least (1 + 2/k) times the mean and at least k*s*(k+2)
is attained on at most a 2^(-s) fraction of assignments. -/
theorem misses {n M b T k s : Nat} (hm : M > 0) (hb : b ≤ M) (hk : k > 0) (hs : s > 0)
    (size : k * s * (k + 2) ≤ T) (mean : n * b * (k + 2) ≤ M * T * k) :
    2 ^ s * total M b n (fun x => if T ≤ x then 1 else 0) ≤ M ^ n := by
  let t := T - k * s
  have large : k * s < T := by
    have := Nat.mul_pos hk hs
    rw [Nat.mul_add, Nat.mul_two] at size
    omega
  have cut : T = t + k * s := by unfold t; omega
  have ratio : n * b * (k + 1) ≤ M * t * k := by
    have u := Nat.mul_le_mul_right (k + 1) mean
    have v := Nat.mul_le_mul_left (M * k) size
    rw [cut] at u v
    apply Nat.le_of_mul_le_mul_left _ (Nat.succ_pos (k + 1))
    grind
  rw [cut]
  exact tail s hm hb hk (by unfold t; omega) ratio

end IndexSampling
