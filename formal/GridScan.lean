import DigitSupport

/-! The two scans for an exact, minimal BF16 digit grid.
All exponents in this file are shifted by 133. -/
namespace GridScan
open Bf16Grid
noncomputable section

set_option maxHeartbeats 650000
set_option exponentiation.threshold 512
set_option maxRecDepth 8192

variable {x y : Word} {xs : List Word} {t g n : ℕ}

def mag (x : Word) := x.val % 32768
def significand (m : ℕ) := m % 128 + if m < 128 then 0 else 128
def base (m : ℕ) := m / 128 - 1
def trailing (m : ℕ) := Nat.findGreatest (fun t => 2^t ∣ significand m) 7
def lo (m : ℕ) := base m + trailing m
def hi (m : ℕ) := if m < 128 then Nat.log 2 m else m / 128 + 6

theorem raw (x : Word) :
    exponent x = mag x / 128 ∧ shift x = base (mag x) ∧ magnitude x = significand (mag x) := by
  unfold base significand mag magnitude shift exponent
  split_ifs <;> omega

theorem zero : significand n = 0 ↔ n = 0 := by
  unfold significand
  split <;> omega

theorem finite : exponent x ≠ 255 ↔ mag x < 32640 := by
  rw [(raw x).1]
  unfold mag
  omega

theorem exactly (n : ℕ) : 2^trailing n ∣ significand n :=
  Nat.findGreatest_spec (P := fun t => 2^t ∣ significand n)
    (m := 0) (by decide) (by simp)

theorem highest (m : ℕ) : hi m = base m + Nat.log 2 (significand m) := by
  by_cases lt : m < 128
  · have eq : significand m = m := by unfold significand; rw [ite_eq_left lt,Nat.mod_eq_of_lt lt,add_zero]
    rw [hi,ite_eq_left lt,base,Nat.div_eq_of_lt lt,eq]; simp
  · have h : 128 ≤ significand m ∧ significand m < 256 := by
      unfold significand; rw [ite_eq_right lt]; omega
    have low : 7 ≤ Nat.log 2 (significand m) := Nat.le_log_of_pow_le (by decide) h.1
    have high : Nat.log 2 (significand m) < 8 := Nat.log_lt_of_lt_pow (by omega) h.2
    rw [hi,ite_eq_right lt,base]
    omega

theorem high_mono {m : ℕ} (le : m ≤ n) : hi m ≤ hi n := by
  unfold hi
  split_ifs
  · exact Nat.log_mono_right le
  · next bound =>
    have h : Nat.log 2 m < 7 := by
      by_cases z : m = 0
      · rw [z]; decide
      · exact Nat.log_lt_of_lt_pow z (by omega)
    omega
  · omega
  · omega

theorem width (nz : n ≠ 0) : lo n ≤ hi n := by
  rw [lo,highest]
  exact Nat.add_le_add_left (Nat.le_log_of_pow_le (by decide)
    (Nat.le_of_dvd (Nat.pos_of_ne_zero (mt zero.mp nz)) (exactly n))) _

theorem small (h : n < 32640) : hi n ≤ 260 :=
  (high_mono (Nat.le_of_lt_succ h)).trans (by decide)

theorem maximal (nz : n ≠ 0) (div : 2^t ∣ significand n) : t ≤ trailing n := by
  have b : significand n < 256 := by unfold significand; split <;> omega
  have u := Nat.le_of_dvd (Nat.pos_of_ne_zero (mt zero.mp nz)) div
  have t8 : t < 8 := (Nat.pow_lt_pow_iff_right (by decide : 1 < 2)).mp (u.trans_lt (b : significand n < 2^8))
  exact Nat.le_findGreatest (P := fun k => 2^k ∣ significand n) (by omega) div

def high (xs : List Word) := (xs.map mag).foldl max 0

def low (xs : List Word) :=
  ((xs.map mag).map fun m => if m = 0 then 65535 else m).foldl min 65535

def passes (xs : List Word) :=
  xs.foldl (fun (p : ℕ × ℕ) v =>
    (max p.1 (mag v),min p.2 (if mag v = 0 then 65535 else mag v))) (0,65535)

theorem first (xs : List Word) : passes xs = (high xs,low xs) := by
  suffices h : ∀ a b : ℕ,
      xs.foldl (fun (p : ℕ × ℕ) v =>
        (max p.1 (mag v),min p.2 (if mag v = 0 then 65535 else mag v))) (a,b) =
      ((xs.map mag).foldl max a,((xs.map mag).map fun m =>
        if m = 0 then 65535 else m).foldl min b) from h 0 65535
  induction xs with
  | nil => intros; rfl
  | cons v xs ih =>
    intro a b
    rw [List.foldl_cons,List.map_cons,List.map_cons,List.foldl_cons,List.foldl_cons]
    exact ih _ _

theorem upper (ne : xs ≠ []) : high xs ∈ xs.map mag ∧ ∀ m ∈ xs.map mag, m ≤ high xs := by
  rw [high,List.foldl_max]
  cases h : (xs.map mag).max? with
  | none => exact (ne (List.map_eq_nil_iff.mp (List.max?_eq_none_iff.mp h))).elim
  | some m =>
    change max 0 m ∈ _ ∧ ∀ k ∈ _, k ≤ max 0 m
    rw [max_eq_right (Nat.zero_le _)]
    exact List.max?_eq_some_iff.mp h

theorem lower (ne : xs ≠ []) :
    (low xs = 65535 ∧ ∀ m ∈ xs.map mag, m = 0) ∨
    (low xs ∈ xs.map mag ∧ low xs ≠ 0 ∧ low xs < 32768 ∧
      ∀ m ∈ xs.map mag, m ≠ 0 → low xs ≤ m) := by
  let f := fun m : ℕ => if m = 0 then 65535 else m
  have bound : ∀ m ∈ xs.map mag, m < 32768 := by
    intro m mem
    obtain ⟨v,_,rfl⟩ := List.mem_map.mp mem
    exact Nat.mod_lt _ (by decide)
  have aux : ∃ k, (xs.map mag |>.map f).min? = some k := by
    cases h : ((xs.map mag).map f).min? with
    | none => exact (ne (List.map_eq_nil_iff.mp (List.map_eq_nil_iff.mp
        (List.min?_eq_none_iff.mp h)))).elim
    | some k => exact ⟨k,rfl⟩
  obtain ⟨k,h⟩ := aux
  obtain ⟨mem,le⟩ := List.min?_eq_some_iff.mp h
  obtain ⟨a,ma,rfl⟩ := List.mem_map.mp mem
  have atMost (m : ℕ) (hm : m ∈ xs.map mag) : f a ≤ f m :=
    le _ (List.mem_map_of_mem hm)
  have size := bound a ma
  have eq : low xs = f a := by
    change ((xs.map mag).map f).foldl min 65535 = f a
    rw [List.foldl_min,h,Option.getD_some]
    apply min_eq_right; unfold f; split <;> omega
  by_cases z : a = 0
  · left
    refine ⟨eq.trans (by simp [f,z]),?_⟩
    intro m hm
    by_contra nz
    have hle := atMost m hm
    have mb := bound m hm
    simp only [f,z,ite_eq_left rfl,ite_eq_right nz] at hle
    omega
  · right
    rw [eq,show f a = a from ite_eq_right z]
    refine ⟨ma,z,size,fun m hm nz => ?_⟩
    simpa only [f,ite_eq_right z,ite_eq_right nz] using atMost m hm

def refineAt (initial : ℕ) (xs : List Word) (start : ℕ) :=
  xs.foldl (fun low x =>
    if mag x ≠ 0 ∧ mag x < (initial+1)*128 then min low (lo (mag x)) else low) start

def floorBit (xs : List Word) (m : ℕ) :=
  if base m < lo m then refineAt (lo m) xs (lo m) else lo m

theorem limit (nz : n ≠ 0) (finite : n < 32640) : (lo n+1)*128 < 65536 := by
  have := (width nz).trans (small finite)
  omega

private theorem reduces (x : Word) (t : ℕ) (early : lo (mag x) < t) :
    mag x < (t+1)*128 := by
  unfold lo base at early
  omega

private theorem below (init z : ℕ) (h : z ≤ init) (ys : List Word) :
    refineAt init ys z ≤ z ∧ ∀ m ∈ ys.map mag, m ≠ 0 → refineAt init ys z ≤ lo m := by
  induction ys generalizing z with
  | nil => simp [refineAt]
  | cons v ys ih =>
    let k := if mag v ≠ 0 ∧ mag v < (init+1)*128 then min z (lo (mag v)) else z
    have le : k ≤ z := by unfold k; split <;> omega
    obtain ⟨step,later⟩ := ih k (le.trans h)
    change refineAt init ys k ≤ z ∧ ∀ m ∈ (v::ys).map mag, m ≠ 0 → refineAt init ys k ≤ lo m
    refine ⟨step.trans le,?_⟩
    rw [List.map_cons]
    intro m hm nz
    rcases List.mem_cons.mp hm with rfl|tail
    · by_cases less : lo (mag v) < init
      · have take := reduces v init less
        exact step.trans (by unfold k; rw [ite_eq_left ⟨nz,take⟩]; exact min_le_right _ _)
      · omega
    · exact later m tail nz

private theorem attained (init z : ℕ) (ys : List Word) : refineAt init ys z = z ∨
    ∃ m ∈ ys.map mag, m ≠ 0 ∧ refineAt init ys z = lo m := by
  induction ys generalizing z with
  | nil => exact .inl rfl
  | cons v ys ih =>
    let k := if mag v ≠ 0 ∧ mag v < (init+1)*128 then min z (lo (mag v)) else z
    rw [List.map_cons]
    change refineAt init ys k = z ∨ ∃ m ∈ mag v :: ys.map mag, m ≠ 0 ∧ refineAt init ys k = lo m
    rcases ih k with eq|⟨m,mem,nz,got⟩
    · rw [eq]
      unfold k
      split
      · next h =>
        rcases le_total z (lo (mag v)) with left|right
        · exact .inl (min_eq_left left)
        · exact .inr ⟨_,List.mem_cons_self,h.1,min_eq_right right⟩
      · exact .inl rfl
    · exact .inr ⟨m,List.mem_cons_of_mem _ mem,nz,got⟩

theorem second (hit : n ∈ xs.map mag) (nz : n ≠ 0)
    (least : ∀ m ∈ xs.map mag, m ≠ 0 → n ≤ m) :
    (∃ m ∈ xs.map mag, m ≠ 0 ∧ floorBit xs n = lo m) ∧
    ∀ m ∈ xs.map mag, m ≠ 0 → floorBit xs n ≤ lo m := by
  rw [floorBit]
  split
  · have baseCase := attained (lo n) (lo n) xs
    refine ⟨?_,(below _ _ (le_refl _) xs).2⟩
    rcases baseCase with eq | ready
    · exact ⟨n,hit,nz,eq⟩
    · exact ready
  · next skipped =>
    refine ⟨⟨n,hit,nz,rfl⟩,?_⟩
    intro m mem nonzero
    have le := least m mem nonzero
    unfold lo base at *
    omega

def scan (xs : List Word) : Option (ℕ × ℕ) :=
  if xs.isEmpty then none else
  let pair := passes xs
  if 32640 ≤ pair.1 then none
  else if pair.2 = 65535 then some (133,1)
  else
    let l := floorBit xs pair.2
    some (l, 1 + (hi pair.1 - l)/7)

def Covers (xs : List Word) (g d : ℕ) : Prop :=
  ∀ m ∈ xs.map mag, m ≠ 0 → g ≤ lo m ∧ hi m < g+7*d

def Tight (xs : List Word) (g d : ℕ) : Prop :=
  ((∀ m ∈ xs.map mag, m = 0) ∧ g = 133 ∧ d = 1) ∨
    ((∃ m ∈ xs.map mag, m ≠ 0 ∧ g = lo m) ∧
      ∃ m ∈ xs.map mag, m ≠ 0 ∧ g+7*(d-1) ≤ hi m)

structure Valid (xs : List Word) (g d : ℕ) : Prop where
  live : xs ≠ []
  finite : ∀ x ∈ xs, exponent x ≠ 255
  start : g ≤ 260
  width : 1 ≤ d ∧ d ≤ 1 + (260-g)/7
  fit : Covers xs g d
  exact : Tight xs g d

variable {d : ℕ}

theorem finite_iff (ne : xs ≠ []) : high xs < 32640 ↔ ∀ x ∈ xs, exponent x ≠ 255 := by
  obtain ⟨hit,top⟩ := upper ne
  exact ⟨fun h x hx => finite.mpr ((top _ (List.mem_map_of_mem hx)).trans_lt h),
    fun all => by
      obtain ⟨x,hx,eq⟩ := List.mem_map.mp hit
      rw [← eq]; exact finite.mp (all x hx)⟩

theorem accepted : (scan xs).isSome ↔ xs ≠ [] ∧ ∀ x ∈ xs, exponent x ≠ 255 := by
  by_cases ne : xs = []
  · subst xs; simp [scan]
  · have no : xs.isEmpty = false := by simpa using ne
    rw [scan,no,first,← finite_iff ne]
    simp only [ne,ne_eq,not_false_eq_true,true_and,Bool.false_eq_true,ite_false]
    split
    · next no => simp [not_lt.mpr no]
    · next yes => split <;> simp [lt_of_not_ge yes]

theorem valid (read : scan xs = some (g,d)) : Valid xs g d := by
  obtain ⟨ne,ok⟩ := accepted.mp (by rw [read]; rfl : (scan xs).isSome)
  have no : xs.isEmpty = false := by simpa using ne
  have cap := (finite_iff ne).mpr ok
  have bound := small cap
  simp only [scan,no,Bool.false_eq_true,ite_false,first,ite_eq_right (not_le.mpr cap)] at read
  rcases lower ne with ⟨eq,zero⟩|⟨hit,nz,le,least⟩
  · rw [ite_eq_left eq] at read
    cases read
    exact ⟨ne,ok,by decide,by decide,fun m h w => (w (zero m h)).elim,
      .inl ⟨zero,rfl,rfl⟩⟩
  · rw [ite_eq_right (by omega)] at read
    cases read
    obtain ⟨loHit,bot⟩ := second hit nz least
    obtain ⟨hiHit,top⟩ := upper ne
    have nonzero : high xs ≠ 0 := by have := top _ hit; omega
    have le' := (bot _ hit nz).trans ((width nz).trans (high_mono (top _ hit)))
    refine ⟨ne,ok,by omega,by omega,?_,.inr ⟨loHit,_,hiHit,nonzero,by omega⟩⟩
    intro m mem mne
    have := high_mono (top _ mem)
    exact ⟨bot _ mem mne,by omega⟩

theorem minimal (read : scan xs = some (g,d)) (live : ∃ m ∈ xs.map mag, m ≠ 0)
    {g' d' : ℕ} (other : Covers xs g' d') : g' ≤ g ∧ d ≤ d' := by
  rcases (valid read).exact with ⟨all,_,_⟩ | ⟨⟨m,hit,nz,low⟩,k,mem,ne,high⟩
  · obtain ⟨v,h,n⟩ := live
    exact (n (all v h)).elim
  · have := (other m hit nz).1
    have hi := (other k mem ne).2
    omega

theorem upperWord (x : Word) : magnitude x * 2^shift x < 2^(hi (mag x)+1) := by
  rw [highest,← (raw x).2.2,← (raw x).2.1,add_assoc,add_comm (shift x),pow_add]
  exact Nat.mul_lt_mul_of_pos_right (Nat.lt_pow_succ_log_self (by decide) _) (by positivity)

theorem fits (read : scan xs = some (g,d)) (mem : x ∈ xs) :
    exponent x ≠ 255 ∧ DigitSupport.within x g d ∧
    (magnitude x ≠ 0 → g ≤ shift x + trailing (mag x) ∧
      2^trailing (mag x) ∣ magnitude x) := by
  have checks := valid read
  refine ⟨checks.finite x mem,?_⟩
  by_cases z : magnitude x = 0
  · simp [DigitSupport.within,z]
  have magne := mt zero.mpr (show significand (mag x) ≠ 0 from (raw x).2.2 ▸ z)
  obtain ⟨lo,hi⟩ := checks.fit _ (List.mem_map_of_mem mem) magne
  refine ⟨(upperWord x).trans_le (Nat.pow_le_pow_right (by decide) hi),fun _ => ?_⟩
  rw [(raw x).2.1,(raw x).2.2]
  exact ⟨lo,exactly _⟩

theorem planes (read : scan xs = some (g,d)) (cap : d ≤ 8) (mem : x ∈ xs) :
    ∃ p q, Bf16Grid.decode x g (trailing (mag x)) = some p ∧
      Bf16Grid.decode x g (g-shift x) = some q ∧
      PlaneBounds.digit p = PlaneBounds.digit q ∧
      ∀ a : Fin 8, d ≤ a.val → PlaneBounds.digit q a = 0 := by
  obtain ⟨finite,hi,h⟩ := fits read mem
  exact DigitSupport.align finite cap hi h

end
end GridScan
