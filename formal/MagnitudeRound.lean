import MagnitudeWords

/-! Guard and sticky tests for an ExactDot magnitude. -/
namespace MagnitudeRound
open MagnitudeWords (B read valid)
open BinaryRounding (rank finite bits order unit nearest pack bump)
noncomputable section

set_option maxHeartbeats 850000
set_option exponentiation.threshold 800
set_option maxRecDepth 8192

theorem low {x : ℕ} (a : x < B) (xs : List ℕ) :
    read (x::xs) % 2^64 = x := by
  rw [← MagnitudeWords.radix,MagnitudeWords.read,Nat.add_mul_mod_self_left,Nat.mod_eq_of_lt a]

theorem high {x : ℕ} (a : x < B) (xs : List ℕ) :
    read (x::xs) / 2^64 = read xs := by
  rw [← MagnitudeWords.radix,MagnitudeWords.read,Nat.add_mul_div_left _ _ (by decide : B > 0),
    Nat.div_eq_of_lt a,Nat.zero_add]

def bit : List ℕ → ℕ → Bool
  | [], _ => false
  | x :: xs, i => if i < 64 then x.testBit i else bit xs (i-64)

theorem atBit {xs : List ℕ} (a : valid xs) (i : ℕ) :
    bit xs i = (read xs).testBit i := by
  induction xs generalizing i with
  | nil => simp [bit,MagnitudeWords.read]
  | cons x xs ih =>
    obtain ⟨le,t⟩ := MagnitudeWords.cons.mp a
    rw [bit]
    split
    next h =>
      have he := Nat.testBit_mod_two_pow (read (x::xs)) 64 i
      simpa only [low le,h,decide_true,Bool.true_and] using he
    next h =>
      rw [ih t,← high le xs,Nat.testBit_div_two_pow,Nat.sub_add_cancel (by omega)]

def anyBelow : List ℕ → ℕ → Bool
  | [], _ => false
  | x :: xs, i =>
    if i < 64 then decide (x &&& (2^i-1) ≠ 0)
    else decide (x ≠ 0) || anyBelow xs (i-64)

theorem remainder (x y : ℕ) (lc : x < B) (k : ℕ) :
    (x+B*y) % (B*2^k) = x + B*(y%2^k) := by
  refine ((Nat.div_mod_unique (a := x+B*y) (d := y/2^k) (by unfold B; positivity)).mpr ?_).2
  constructor
  · have := Nat.mod_add_div y (2^k)
    rw [mul_assoc]
    unfold B at *
    omega
  · have := Nat.mod_lt y (by positivity : 0 < 2^k)
    unfold B at *
    omega

theorem sticky {xs : List ℕ} (a : valid xs) (i : ℕ) :
    anyBelow xs i = decide (read xs % 2^i ≠ 0) := by
  induction xs generalizing i with
  | nil => simp [anyBelow,MagnitudeWords.read]
  | cons x xs ih =>
    obtain ⟨le,t⟩ := MagnitudeWords.cons.mp a
    rw [anyBelow]
    split
    next h =>
      have he := Nat.mod_mod_of_dvd (read (x::xs)) (pow_dvd_pow 2 h.le)
      rw [low le xs] at he
      rw [Nat.and_two_pow_sub_one_eq_mod,he]
    next h =>
      have p : 2^i = B*2^(i-64) := by
        rw [MagnitudeWords.radix,← pow_add,Nat.add_sub_of_le (by omega)]
      rw [ih t,MagnitudeWords.read,p,remainder x _ le]
      apply Bool.eq_iff_iff.mpr
      simp only [Bool.or_eq_true,decide_eq_true_eq]
      unfold B
      omega

def leading : List ℕ → ℕ
  | [] => 0
  | x :: xs => if read xs = 0 then x.log2 else leading xs + 64

theorem top {xs : List ℕ} (a : valid xs) :
    leading xs = (read xs).log2 := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨le,t⟩ := MagnitudeWords.cons.mp a
    have d := high le xs
    rw [leading]
    split
    next eq => simp [MagnitudeWords.read,eq]
    next nz =>
      have pos : read (x::xs) ≠ 0 := by intro h; rw [h,Nat.zero_div] at d; exact nz d.symm
      rw [ih t]
      apply Nat.le_antisymm
      · rw [Nat.le_log2 pos,pow_add,← Nat.le_div_iff_mul_le (by positivity : 0 < 2^64),d]
        exact Nat.log2_self_le nz
      · rw [← Nat.lt_succ_iff,Nat.log2_lt pos,show ((read xs).log2+64).succ =
          (read xs).log2+1+64 by omega,pow_add,
          ← Nat.div_lt_iff_lt_mul (by positivity : 0 < 2^64),d]
        exact Nat.lt_log2_self

def gather (xs : List ℕ) (i : ℕ) : ℕ → ℕ
  | 0 => 0
  | k+1 => (bit xs i).toNat + 2 * gather xs (i+1) k

theorem nextBit (m k : ℕ) : m%2 + 2*(m/2 % 2^k) = m % 2^(k+1) := by
  rw [pow_succ']
  symm
  refine ((Nat.div_mod_unique (a := m) (d := m/2/2^k) (by positivity)).mpr ?_).2
  constructor
  · have := Nat.mod_add_div (m/2) (2^k)
    rw [mul_assoc]
    omega
  · have := Nat.mod_lt (m/2) (by positivity : 0 < 2^k)
    omega

theorem span {xs : List ℕ} (a : valid xs) (i k : ℕ) :
    gather xs i k = read xs / 2^i % 2^k := by
  induction k generalizing i with
  | zero => simp [gather,Nat.mod_one]
  | succ k ih =>
    rw [gather,ih,atBit a,Nat.testBit_eq_decide_div_mod_eq,pow_succ,
      ← Nat.div_div_eq_div_mul,← nextBit]
    by_cases h : read xs / 2^i % 2 = 1
    · simp [h]
    · have z : read xs / 2^i % 2 = 0 := by omega
      simp [z]

def shift (m : ℕ) := max (m.log2-7) 183

theorem small (m : ℕ) : m/2^shift m < 2^8 := by
  rw [Nat.div_lt_iff_lt_mul (by positivity),← pow_add]
  exact lt_of_lt_of_le Nat.lt_log2_self (pow_le_pow_right₀ (by decide)
    (by unfold shift; omega))

theorem byte {xs : List ℕ} (a : valid xs) :
    gather xs (shift (read xs)) 8 = read xs / 2^shift (read xs) := by
  rw [span a,Nat.mod_eq_of_lt (small _)]

theorem inRange {xs : List ℕ} (a : valid xs) (len : xs.length = 10) :
    1 ≤ shift (read xs) ∧ shift (read xs)+7 < 640 := by
  have cap := MagnitudeWords.bound a
  rw [len,MagnitudeWords.radix,← pow_mul] at cap
  by_cases z : read xs = 0
  · rw [z]
    decide
  have h := (Nat.log2_lt z).mpr cap
  unfold shift
  omega

def adjust (q : ℕ) (half below profile : Bool) :=
  let tail := half && (profile || decide (q%2 = 0)) && below
  let up := half && (decide (q%2 = 1) || tail)
  (q + up.toNat, profile && half && !tail)

theorem correctGuard (q m d : ℕ) (pos : 0 < d) (profile : Bool) :
    adjust q (decide (m/d%2 = 1)) (decide (m%d ≠ 0)) profile =
    (q + bump q (m%(d*2)) (d*2), profile && decide (2*(m%(d*2)) = d*2)) := by
  have v := Nat.mod_add_div (m%(d*2)) d
  rw [Nat.mod_mod_of_dvd _ (dvd_mul_right _ _),Nat.mod_mul_right_div_self] at v
  have l := Nat.mod_lt m pos
  by_cases bit : m/d%2 = 1
  · rw [bit,mul_one] at v
    by_cases zero : m%d = 0
    · have eq : 2*(m%(d*2)) = d*2 := by omega
      simp only [adjust,bump,bit,zero,eq]
      by_cases odd : q%2 = 1
      · simp [odd]
      · simp [show q%2 = 0 by omega]
    · have gt : d*2 < 2*(m%(d*2)) := by omega
      by_cases odd : q%2 = 1
      · simp [adjust,bump,bit,gt,zero,odd,gt.ne']
      · simp [adjust,bump,bit,gt,zero,gt.ne',show q%2 = 0 by omega]
  · rw [show m/d%2 = 0 by omega,mul_zero] at v
    have lt : 2*(m%(d*2)) < d*2 := by omega
    simp [adjust,bump,bit,lt.ne,lt.not_gt]

def extract (xs : List ℕ) (profile : Bool) :=
  let s := max (leading xs - 7) 183
  adjust (gather xs s 8) (bit xs (s-1)) (anyBelow xs (s-1)) profile

theorem extracted {xs : List ℕ} (a : valid xs) (profile : Bool) :
    let m := read xs
    let d := 2^shift m
    extract xs profile = (nearest m d, profile && decide (2*(m%d) = d)) := by
  simp only [extract,top a]
  change adjust (gather xs (shift (read xs)) 8) (bit xs (shift (read xs)-1))
    (anyBelow xs (shift (read xs)-1)) profile = _
  rw [byte a,atBit a,Nat.testBit_eq_decide_div_mod_eq,sticky a,
    correctGuard _ _ _ (by positivity)]
  have eq : 2^(shift (read xs)-1) * 2 = 2^shift (read xs) := by
    rw [← pow_succ,Nat.sub_add_cancel (by unfold shift; omega)]
  simp only [eq,nearest]

theorem scaleShift (m : ℕ) : shift (m*2^50) = unit m + 50 := by
  by_cases z : m = 0
  · rw [z]
    decide
  unfold shift unit
  rw [BinaryRounding.log_shift z]
  omega

def rounded (neg : Bool) (xs : List ℕ) (profile : Bool) :=
  pack neg (extract xs profile).1 (max (leading xs - 7) 183 - 50)

theorem encoded {xs : List ℕ} (a : valid xs) (neg profile : Bool) (m : ℕ)
    (scaled : read xs = m * 2^50) :
    rounded neg xs profile = finite (neg,rank m) := by
  unfold rounded
  rw [top a,extracted a]
  change pack neg (nearest (read xs) (2^shift (read xs))) (shift (read xs)-50) = _
  rw [scaled,scaleShift,pow_add,BinaryRounding.scale _ _ (by positivity),
    Nat.add_sub_cancel,BinaryRounding.packed]

def signed (p n : List ℕ) (profile : Bool) :=
  match MagnitudeWords.cmp p n with
  | .eq => some 0
  | .lt => rounded true (MagnitudeWords.sub n p 0).1 profile
  | .gt => rounded false (MagnitudeWords.sub p n 0).1 profile

theorem correct {p n : List ℕ} (a : valid p) (b : valid n)
    (len : p.length = n.length) (profile : Bool) (z : ℤ)
    (value : (read p : ℤ) - read n = z * 2^50) :
    signed p n profile = Bf16Grid.rounded z := by
  simp only [signed,MagnitudeWords.compared a b len,Bf16Grid.rounded,bits,pow_zero,mul_one]
  cases h : compare (read p) (read n) with
  | eq =>
    have := compare_eq_iff_eq.mp h
    have eq : z = 0 := by omega
    rw [eq]
    exact BinaryRounding.packed_zero.symm
  | lt =>
    have := compare_lt_iff_lt.mp h
    have ok := (MagnitudeWords.subValue b a len.symm (show 0 ≤ 1 by decide)).1
    have ez := (MagnitudeWords.subExact b a len.symm this.le).1
    have v : read (MagnitudeWords.sub n p 0).1 = z.natAbs * 2^50 := by omega
    simp only [encoded ok true profile _ v,show z < 0 by omega,decide_true]
  | gt =>
    have := compare_gt_iff_gt.mp h
    have ok := (MagnitudeWords.subValue a b len (show 0 ≤ 1 by decide)).1
    have ez := (MagnitudeWords.subExact a b len this.le).1
    have v : read (MagnitudeWords.sub p n 0).1 = z.natAbs * 2^50 := by omega
    simp only [encoded ok false profile _ v,show ¬z < 0 by omega,decide_false]

open MagnitudeWords (zeros fill charge feed)
open DotWindow (Product amount cutoff lo hi)

def eval (zs : List ℤ) (profile : Bool) :=
  (fill zs (zeros 10) (zeros 10)).map fun p => signed p.1 p.2 profile

theorem exactWord {zs : List ℤ} {z : ℤ} (profile : Bool)
    (cap : charge zs < 2^640) (value : zs.sum = z * 2^50) :
    eval zs profile = some (Bf16Grid.rounded z) := by
  obtain ⟨ok,v,len⟩ := MagnitudeWords.empty 10
  have fit : read (zeros 10)+read (zeros 10)+charge zs < B^(zeros 10).length := by
    rw [v,len,MagnitudeWords.radix,← pow_mul]
    simpa using cap
  obtain ⟨x,y,t,ax,ay,l,m,g⟩ := MagnitudeWords.filled ok ok rfl fit
  rw [v,value] at g
  simp only [Nat.cast_zero,sub_zero,zero_add] at g
  simp only [eval,t,Option.map_some,correct ax ay (l.trans m.symm) profile z g]

def edge (z : ℤ) (c : ℕ) (profile : Bool) :=
  (eval [z * 2^(c+50)] profile).map fun w =>
    w.getD (if z < 0 then 65408 else 32640)

def raw (p : Bool × ℕ) := BinaryRounding.sign p.1 + p.2

theorem endpoint {h : ℤ} {c : ℕ} (size : |h| < 2^62) (height : c ≤ 474) (profile : Bool) :
    edge h c profile = some (raw (DotWindow.endpoint (h*2^c))) := by
  have hlim : h.natAbs < 2^62 := by
    rw [← Int.natCast_natAbs] at size
    exact_mod_cast size
  have limit : h.natAbs * 2^(c+50) < 2^640 := by
    refine lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hlim (by positivity : 0 < 2^(c+50))) ?_
    rw [← pow_add]
    exact pow_le_pow_right₀ (by decide) (by omega)
  have cap : charge [h * 2^(c+50)] < 2^640 := by
    simpa [charge,Int.natAbs_mul,Int.natAbs_pow] using limit
  have sign : h*2^c < 0 ↔ h < 0 := by
    constructor
    · intro lt
      by_contra! ge
      exact lt.not_ge (mul_nonneg ge (by positivity))
    · exact fun lt => mul_neg_of_neg_of_pos lt (by positivity)
  rw [edge,exactWord profile cap (z := h*2^c) (by rw [List.sum_singleton,pow_add,mul_assoc]),
    Option.map_some,← DotWindow.clip]
  simp only [DotWindow.endpoint,raw,finite,BinaryRounding.sign,sign]
  by_cases lt : rank (h*2^c).natAbs < 32640
  · simp [min_eq_left lt.le,lt]
  · by_cases s : h < 0 <;> simp [min_eq_right (le_of_not_gt lt),s]

theorem same {x y : ℤ} (h : raw (DotWindow.endpoint x) = raw (DotWindow.endpoint y)) :
    DotWindow.endpoint x = DotWindow.endpoint y := by
  simp only [raw,DotWindow.endpoint,BinaryRounding.sign,decide_eq_true_eq] at h
  simp only [DotWindow.endpoint,Prod.mk.injEq,decide_eq_decide]
  split_ifs at h <;> omega

/-- Outer failure denotes an accumulator bound error. The inner
option distinguishes finite BF16 from a rounded overflow. -/
def run (ps : List Product) (profile : Bool) : Option (Option ℕ) := do
  let c := cutoff ps
  let a ← edge (amount ps (lo c)) c profile
  let b ← edge (amount ps (hi c)) c profile
  if a = b then return if a%32768 = 32640 then none else some a
  else eval (feed ps c) profile

theorem rawValue (z : ℤ) :
    let a := raw (DotWindow.endpoint z)
    (if a%32768 = 32640 then none else some a) = Bf16Grid.rounded z := by
  rw [← DotWindow.clip]
  have valid (p : Bool × ℕ) (cap : p.2 ≤ 32640) :
      (if raw p % 32768 = 32640 then none else some (raw p)) = finite p := by
    rcases p with ⟨neg,v⟩
    change v ≤ 32640 at cap
    cases neg <;> simp only [raw,finite,BinaryRounding.sign,Bool.false_eq_true,↓reduceIte]
    all_goals split_ifs <;> first | rfl | omega
  exact valid _ (min_le_right _ _)

theorem result {ps : List Product} (ok : ∀ p ∈ ps, DotWindow.valid p)
    (size : ps.length ≤ 16384) (profile : Bool) :
    run ps profile = some (Bf16Grid.rounded (amount ps DotWindow.exact)) := by
  obtain ⟨height,_,wide⟩ := DotWindow.anchor ok
  obtain ⟨_,_,a,b⟩ := DotWindow.noWrap ps ok wide size
  simp only [run,endpoint a height,endpoint b height,Option.bind_eq_bind,Option.bind_some,
    pure]
  split
  next h =>
    obtain ⟨l,u⟩ := DotWindow.tight ps (cutoff ps)
    rw [DotWindow.agree l u (same h),rawValue]
  next =>
    have cap := (MagnitudeWords.feedBound ps (cutoff ps)).trans_lt
      (DotWindow.accumulator ps ok wide size height)
    exact exactWord profile (by omega) (MagnitudeWords.feedValue ps (cutoff ps))

theorem resolve (x : RoundedTree.Tree) (xs : List (Bf16Grid.Word × Bf16Grid.Word))
    (ok : ∀ p ∈ xs, Bf16Grid.exponent p.1 ≠ 255 ∧ Bf16Grid.exponent p.2 ≠ 255)
    (pos : 0 < xs.length) (size : xs.length ≤ 16384)
    (depth : RoundedTree.height x ≤ xs.length) (profile : Bool)
    (terms : RoundedTree.total x = (xs.map (fun p =>
      Bf16Grid.value p.1 * Bf16Grid.value p.2)).sum) :
    (run (xs.map (fun p => DotWindow.product p.1 p.2)) profile).map
      (CertifiedWord.resolve x xs.length) = some (Bf16Grid.rounded (RoundedTree.total x)) := by
  let ps := xs.map (fun p => DotWindow.product p.1 p.2)
  have finite : ∀ p ∈ ps, DotWindow.valid p := by
    intro p mem
    obtain ⟨⟨a,b⟩,hmem,rfl⟩ := List.mem_map.mp mem
    exact (DotWindow.operands a b (ok (a,b) hmem).1 (ok (a,b) hmem).2).1
  have length : ps.length ≤ 16384 := by simpa [ps] using size
  change (run ps profile).map _ = _
  rw [result finite length,← DotWindow.correct,Option.map_some]
  exact congrArg some ((DotWindow.correctFast x xs pos size depth terms).trans
    (congrArg Bf16Grid.rounded terms.symm))

end
end MagnitudeRound
