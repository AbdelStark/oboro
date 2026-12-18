import DotWindow

/-! Unsigned limbs for the ExactDot path used by BF16. -/
namespace MagnitudeWords
noncomputable section

set_option maxHeartbeats 850000
set_option exponentiation.threshold 800
set_option maxRecDepth 8192

def B : ℕ := 18446744073709551616

theorem radix : B = 2^64 := by decide

def read : List ℕ → ℕ
  | [] => 0
  | x :: xs => x + B * read xs

def valid (xs : List ℕ) := ∀ x ∈ xs, x < B

theorem cons {x : ℕ} {xs : List ℕ} :
    valid (x :: xs) ↔ x < B ∧ valid xs := by simp [valid]

theorem bound {xs : List ℕ} (ok : valid xs) : read xs < B^xs.length := by
  induction xs with
  | nil => simp [read]
  | cons x xs ih =>
    obtain ⟨b,h⟩ := cons.mp ok
    have := ih h
    rw [read,List.length_cons,pow_succ']
    unfold B at *
    omega

/-- The extra word at exhaustion records any unconsumed addend or carry. -/
def add : List ℕ → ℕ → ℕ → List ℕ × ℕ
  | [], a, c => ([], a+c)
  | x :: xs, a, c =>
    let w := c + x + a%B
    let tail := add xs (a/B) (w/B)
    (w%B :: tail.1, tail.2)

theorem word {x c : ℕ} (a : ℕ) (ok : x < B) (bit : c ≤ 1) :
    c + x + a%B < 2^128 ∧ (c + x + a%B)/B ≤ 1 := by
  unfold B at *
  omega

theorem addValue (xs : List ℕ) (a c : ℕ) :
    read (add xs a c).1 + B^xs.length * (add xs a c).2 = read xs + a + c := by
  induction xs generalizing a c with
  | nil => simp [add,read]
  | cons x xs ih =>
    have h := ih (a/B) ((c+x+a%B)/B)
    simp only [add,read,List.length_cons,pow_succ',mul_assoc]
    unfold B at *
    omega

theorem addSize (xs : List ℕ) (a c : ℕ) :
    valid (add xs a c).1 ∧ (add xs a c).1.length = xs.length := by
  induction xs generalizing a c with
  | nil => simp [add,valid]
  | cons x xs ih =>
    obtain ⟨ok,len⟩ := ih (a/B) ((c+x+a%B)/B)
    simp only [add,cons,List.length_cons,len,ok,Nat.mod_lt _ (by decide : B > 0),
      and_self]

theorem addExact (xs : List ℕ) (a : ℕ) (cap : read xs + a < B^xs.length) :
    read (add xs a 0).1 = read xs + a ∧ (add xs a 0).2 = 0 := by
  have v := addValue xs a 0
  by_cases z : (add xs a 0).2 = 0
  · simp [z] at v
    exact ⟨v,z⟩
  have m := Nat.mul_le_mul_left (B^xs.length) (show 1 ≤ (add xs a 0).2 by omega)
  omega

theorem finish {xs : List ℕ} (ok : valid xs) : add xs 0 0 = (xs,0) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨le,t⟩ := cons.mp ok
    simp [add,Nat.mod_eq_of_lt le,Nat.div_eq_of_lt le,ih t]

theorem skip (lo hi : List ℕ) (a : ℕ) (ok : valid lo) :
    add (lo ++ hi) (B^lo.length*a) 0 =
      (lo ++ (add hi a 0).1,(add hi a 0).2) := by
  induction lo with
  | nil => simp
  | cons x xs ih =>
    obtain ⟨le,t⟩ := cons.mp ok
    simp only [List.cons_append,List.length_cons,pow_succ',mul_assoc,add,
      Nat.mul_mod_right,Nat.mul_div_cancel_left _ (by decide : B > 0),
      Nat.add_zero,Nat.zero_add,Nat.mod_eq_of_lt le,Nat.div_eq_of_lt le,ih t]

/-- Every BF16 head and omitted coefficient fits in a single low limb.
After an intra-word shift there are at most two nonzero parts. -/
theorem parts {a : ℕ} (small : a < B) (s : ℕ) :
    let k := s%64
    let x := a * 2^k
    a*2^s = B^(s/64)*x ∧ x/B = a / 2^(64-k) ∧ x/B < B ∧ x/B/B = 0 := by
  have lt : s%64 < 64 := Nat.mod_lt _ (by decide)
  have f : a*2^(s%64)/B = a / 2^(64-s%64) := by
    have e : B = 2^(64-s%64) * 2^(s%64) := by
      rw [← pow_add,Nat.sub_add_cancel lt.le,radix]
    rw [e,Nat.mul_div_mul_right _ _ (by positivity)]
  have l := lt_of_le_of_lt (Nat.div_le_self a (2^(64-s%64))) small
  refine ⟨?_,f,f.trans_lt l,Nat.div_eq_of_lt (f.trans_lt l)⟩
  rw [radix,← pow_mul,mul_left_comm,← pow_add,Nat.div_add_mod]

def cmp : List ℕ → List ℕ → Ordering
  | x :: xs, y :: ys =>
    match cmp xs ys with
    | .eq => compare x y
    | ord => ord
  | _, _ => .eq

theorem compared {xs ys : List ℕ} (a : valid xs) (b : valid ys)
    (len : xs.length = ys.length) : cmp xs ys = compare (read xs) (read ys) := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp_all [cmp,read]
  | cons x xs ih =>
    cases ys with
    | nil => simp at len
    | cons y ys =>
      obtain ⟨hx,ax⟩ := cons.mp a
      obtain ⟨hy,ay⟩ := cons.mp b
      rw [cmp,ih ax ay (by simpa using len),read,read]
      cases he : compare (read xs) (read ys) with
      | lt =>
        have := compare_lt_iff_lt.mp he
        exact (compare_lt_iff_lt.mpr (by unfold B at *; omega)).symm
      | gt =>
        have := compare_gt_iff_gt.mp he
        exact (compare_gt_iff_gt.mpr (by unfold B at *; omega)).symm
      | eq =>
        have := compare_eq_iff_eq.mp he
        change compare x y = _
        rw [this]
        cases h : compare x y with
        | lt => exact (compare_lt_iff_lt.mpr (Nat.add_lt_add_right (compare_lt_iff_lt.mp h) _)).symm
        | gt => exact (compare_gt_iff_gt.mpr (Nat.add_lt_add_right (compare_gt_iff_gt.mp h) _)).symm
        | eq => simp [compare_eq_iff_eq.mp h]

def wrap (x y : ℕ) := if x < y then x+B-y else x-y

def borrowed (x y c : ℕ) := if x < y ∨ wrap x y < c then 1 else 0

theorem wordSub {x y c : ℕ} (a : x < B) (b : y < B) (bit : c ≤ 1) :
    wrap (wrap x y) c < B ∧ borrowed x y c ≤ 1 ∧
    wrap (wrap x y) c + y + c = x + B * borrowed x y c := by
  unfold borrowed wrap B at *
  split_ifs <;> omega

def sub : List ℕ → List ℕ → ℕ → List ℕ × ℕ
  | x :: xs, y :: ys, c =>
    let tail := sub xs ys (borrowed x y c)
    (wrap (wrap x y) c :: tail.1, tail.2)
  | _, _, c => ([],c)

theorem subValue {xs ys : List ℕ} {c : ℕ} (a : valid xs) (b : valid ys)
    (len : xs.length = ys.length) (bit : c ≤ 1) :
    valid (sub xs ys c).1 ∧ (sub xs ys c).1.length = xs.length ∧
    read (sub xs ys c).1 + read ys + c = read xs + B^xs.length * (sub xs ys c).2 := by
  induction xs generalizing ys c with
  | nil => cases ys <;> simp_all [valid,sub,read]
  | cons x xs ih =>
    cases ys with
    | nil => simp at len
    | cons y ys =>
      obtain ⟨hx,ax⟩ := cons.mp a
      obtain ⟨hy,ay⟩ := cons.mp b
      obtain ⟨out,nxt,v⟩ := wordSub hx hy bit
      obtain ⟨ok,s,h⟩ := ih ax ay (by simpa using len) nxt
      simp only [sub,cons,ok,out,List.length_cons,s,true_and,read,pow_succ',mul_assoc]
      unfold B at *
      omega

theorem subExact {xs ys : List ℕ} (a : valid xs) (b : valid ys)
    (len : xs.length = ys.length) (le : read ys ≤ read xs) :
    read (sub xs ys 0).1 = read xs - read ys ∧ (sub xs ys 0).2 = 0 := by
  obtain ⟨ok,s,h⟩ := subValue a b len (show 0 ≤ 1 by decide)
  have l := bound ok
  rw [s] at l
  by_cases z : (sub xs ys 0).2 = 0
  · rw [z,mul_zero] at h
    omega
  have := Nat.mul_le_mul_left (B^xs.length) (show 1 ≤ (sub xs ys 0).2 by omega)
  omega

def fill : List ℤ → List ℕ → List ℕ → Option (List ℕ × List ℕ)
  | [], p, n => some (p,n)
  | z :: zs, p, n =>
    let r := add (if z < 0 then n else p) z.natAbs 0
    if r.2 = 0 then
      if z < 0 then fill zs p r.1 else fill zs r.1 n
    else none

def charge (zs : List ℤ) := (zs.map Int.natAbs).sum

theorem filled {zs : List ℤ} {p n : List ℕ}
    (a : valid p) (b : valid n) (len : p.length = n.length)
    (cap : read p + read n + charge zs < B^p.length) :
    ∃ x y, fill zs p n = some (x,y) ∧ valid x ∧ valid y ∧
      x.length = p.length ∧ y.length = p.length ∧
      (read x : ℤ) - read y = read p - (read n : ℤ) + zs.sum := by
  induction zs generalizing p n with
  | nil => exact ⟨p,n,rfl,a,b,rfl,len.symm,by simp⟩
  | cons z zs ih =>
    have step : charge (z :: zs) = z.natAbs + charge zs := by simp [charge]
    rw [step] at cap
    by_cases neg : z < 0
    · obtain ⟨ok,s⟩ := addSize n z.natAbs 0
      obtain ⟨v,h⟩ := addExact n z.natAbs (by rw [← len]; omega)
      obtain ⟨x,y,t,ax,ay,l,m,g⟩ := ih a ok (len.trans s.symm) (by omega)
      refine ⟨x,y,?_,ax,ay,l,m,?_⟩
      · simpa only [fill,neg,↓reduceIte,h] using t
      · rw [g,List.sum_cons,v]
        omega
    · obtain ⟨ok,s⟩ := addSize p z.natAbs 0
      obtain ⟨v,h⟩ := addExact p z.natAbs (by omega)
      obtain ⟨x,y,t,ax,ay,l,m,g⟩ := ih ok b (s.trans len) (by rw [s]; omega)
      refine ⟨x,y,?_,ax,ay,l.trans s,m.trans s,?_⟩
      · simpa only [fill,neg,↓reduceIte,h] using t
      · rw [g,List.sum_cons,v]
        omega

def zeros (k : ℕ) := List.replicate k 0

theorem empty (k : ℕ) : valid (zeros k) ∧ read (zeros k) = 0 ∧ (zeros k).length = k := by
  induction k with
  | zero => simp [zeros,valid,read]
  | succ k h =>
    rw [show zeros (k+1) = 0 :: zeros k by rfl]
    simp only [cons,read,List.length_cons,h.1,h.2.1,h.2.2,mul_zero,Nat.add_zero,
      and_true]
    decide

def signed (p n : List ℕ) : ℤ :=
  match cmp p n with
  | .eq => 0
  | .lt => -(read (sub n p 0).1 : ℤ)
  | .gt => read (sub p n 0).1

theorem difference {p n : List ℕ} (a : valid p) (b : valid n)
    (len : p.length = n.length) :
    signed p n = (read p : ℤ) - read n := by
  rw [signed,compared a b len]
  cases h : compare (read p) (read n) with
  | eq =>
    have := compare_eq_iff_eq.mp h
    simp [this]
  | lt =>
    have := compare_lt_iff_lt.mp h
    simp only [(subExact b a len.symm this.le).1]
    omega
  | gt =>
    have := compare_gt_iff_gt.mp h
    simp only [(subExact a b len this.le).1]
    omega

def run (zs : List ℤ) := (fill zs (zeros 10) (zeros 10)).map fun p => signed p.1 p.2

theorem computed {zs : List ℤ} (cap : charge zs < 2^640) : run zs = some zs.sum := by
  obtain ⟨ok,v,len⟩ := empty 10
  have fit : read (zeros 10)+read (zeros 10)+charge zs < B^(zeros 10).length := by
    rw [v,len,radix,← pow_mul]
    simpa using cap
  obtain ⟨x,y,t,ax,ay,l,m,g⟩ := filled ok ok rfl fit
  rw [v] at g
  simp [run,t,difference ax ay (l.trans m.symm),g]

open DotWindow (Product amount head tail cutoff)

def feed (ps : List Product) (c : ℕ) :=
  amount ps (head c) * 2^(c+50) :: ps.map (fun p => tail c p * 2^50)

theorem feedBound (ps : List Product) (c : ℕ) :
    (charge (feed ps c) : ℤ) ≤
      amount ps (fun p => |head c p| * 2^(c+50) + |tail c p| * 2^50) := by
  induction ps with
  | nil => simp [charge,feed,amount]
  | cons p ps ih =>
    simp only [charge,feed,amount,List.map_cons,List.sum_cons,Nat.cast_add,
      Int.natCast_natAbs,abs_mul,abs_pow,abs_of_pos (show (0:ℤ) < 2 by decide)] at *
    have := mul_le_mul_of_nonneg_right (abs_add_le (head c p) (amount ps (head c)))
      (by positivity : 0 ≤ (2:ℤ)^(c+50))
    rw [add_mul] at this
    unfold amount at this
    omega

theorem feedValue (ps : List Product) (c : ℕ) :
    (feed ps c).sum = amount ps DotWindow.exact * 2^50 := by
  rw [feed,List.sum_cons,← DotWindow.complete ps c,add_mul,pow_add,mul_assoc]
  unfold amount
  rw [List.sum_map_mul_right]

theorem retry {ps : List Product} {c : ℕ} (ok : ∀ p ∈ ps, DotWindow.valid p)
    (wide : ∀ p ∈ ps, p.m ≠ 0 → p.e ≤ c+32) (size : ps.length ≤ 16384)
    (height : c ≤ 474) :
    run (feed ps c) = some (amount ps DotWindow.exact * 2^50) := by
  have cap := (feedBound ps c).trans_lt (DotWindow.accumulator ps ok wide size height)
  rw [computed (by omega : charge (feed ps c) < 2^640),feedValue]

theorem endpoint {h : ℤ} {c : ℕ} (size : |h| < 2^62) (height : c ≤ 474) :
    run [h * 2^(c+50)] = some (h * 2^c * 2^50) := by
  have hlim : h.natAbs < 2^62 := by
    rw [← Int.natCast_natAbs] at size
    exact_mod_cast size
  have limit : h.natAbs * 2^(c+50) < 2^640 := by
    refine lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hlim (by positivity : 0 < 2^(c+50))) ?_
    rw [← pow_add]
    exact pow_le_pow_right₀ (by decide) (by omega)
  have cap : charge [h * 2^(c+50)] < 2^640 := by
    simpa [charge,Int.natAbs_mul,Int.natAbs_pow] using limit
  rw [computed cap,List.sum_singleton,pow_add,mul_assoc]

end
end MagnitudeWords
