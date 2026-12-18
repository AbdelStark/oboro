import CausalHeads

/-! Compact unary table. The registered artifact fixes a run relation
on each of the six domains of finite BF16 magnitudes. -/
namespace UnaryRuns
open Bf16Grid (Word value exponent negative)
open BinaryRounding (sign)
open TensorRows (word)
set_option maxHeartbeats 850000
set_option exponentiation.threshold 800
set_option maxRecDepth 8192

section

abbrev Entry := Option (ℕ × ℕ)
abbrev Range := List Entry
structure Run where
  stop : ℕ
  low : ℕ
  high : ℕ
  stride : ℤ

def cap := 32640
def empty := 65535
def amount (r : Run) (start : ℕ) := r.stop - start

def valid (start : ℕ) (r : Run) : Bool :=
  decide (start < r.stop ∧ r.stop ≤ cap) &&
  if r.low = empty then decide (r.high = empty ∧ r.stride = 0)
  else
    let d := ((r.stop - start - 1 : ℕ) : ℤ)*r.stride
    decide (r.low ≤ r.high ∧ r.high < cap ∧ r.high - r.low ≤ 1 ∧
      -1 ≤ r.stride ∧ r.stride ≤ 1 ∧ 0 ≤ (r.low : ℤ)+d ∧ (r.high : ℤ)+d < cap)

def cell (r : Run) (delta : ℕ) : Entry :=
  if r.low = empty then none else
    let d := (delta : ℤ)*r.stride
    some (((r.low : ℤ)+d).toNat,((r.high : ℤ)+d).toNat)

variable {r : Run} {s d i j : ℕ} {a b : ℕ} {rs : List Run} {xs : Range}

def Admitted (x : Entry) := ∀ l h, x = some (l,h) → l ≤ h ∧ h < cap ∧ h - l ≤ 1

theorem limits (ok : valid s r = true) :
    s < r.stop ∧ r.stop ≤ cap := by
  exact of_decide_eq_true (Bool.and_eq_true_iff.mp ok).1

theorem safe (ok : valid s r = true) (fit : d < amount r s)
    (ev : cell r d = some (a,b)) :
    (a : ℤ) = r.low + (d : ℤ)*r.stride ∧
    (b : ℤ) = r.high + (d : ℤ)*r.stride ∧
    a ≤ b ∧ b < cap ∧ b - a ≤ 1 := by
  rw [cell] at ev
  split at ev
  · contradiction
  · rename_i h
    have e := (Bool.and_eq_true_iff.mp ok).2
    rw [ite_eq_right h] at e
    simp only [decide_eq_true_eq] at e
    simp only [Option.some.injEq,Prod.mk.injEq] at ev
    unfold amount at fit
    have steps : r.stride = -1 ∨ r.stride = 0 ∨ r.stride = 1 := by omega
    rcases steps with f|f|f <;> simp only [f,mul_neg_one,mul_one,mul_zero] at * <;> omega

def expand : ℕ → List Run → Option Range
  | start, [] => if start = cap then some [] else none
  | start, r :: rest => if valid start r then
      (expand r.stop rest).map (((List.range (amount r start)).map (cell r)) ++ ·)
    else none

theorem coverage (ev : expand s rs = some xs) :
    s ≤ cap ∧ xs.length = cap-s ∧ ∀ x ∈ xs, Admitted x := by
  induction rs generalizing s xs with
  | nil =>
    rw [expand] at ev
    split at ev
    · subst s; cases ev; simp
    · contradiction
  | cons r rs ih =>
    rw [expand] at ev
    split at ev
    · rename_i h
      obtain ⟨ys,e,rfl⟩ := Option.map_eq_some_iff.mp ev
      obtain ⟨_,len,rest⟩ := ih e
      have u := limits h
      refine ⟨by omega,?_,?_⟩
      · rw [List.length_append,List.length_map,List.length_range,len,amount]
        omega
      · intro x mem
        rcases List.mem_append.mp mem with a|a
        · obtain ⟨j,l,rfl⟩ := List.mem_map.mp a
          exact fun _ _ f => (safe h (List.mem_range.mp l) f).2.2
        · exact rest x a
    · contradiction

/-- Identify the exact contributing run even when its entry is empty. -/
theorem located (ev : expand s rs = some xs) (low : s ≤ i) (fit : i < cap) :
    ∃ start r, r ∈ rs ∧ s ≤ start ∧ start ≤ i ∧ i < r.stop ∧
      valid start r ∧ xs[i-s]? = some (cell r (i-start)) := by
  induction rs generalizing s xs with
  | nil =>
    rw [expand] at ev
    split at ev <;> first | contradiction | omega
  | cons r rs ih =>
    rw [expand] at ev
    split at ev
    · rename_i h
      obtain ⟨ys,e,rfl⟩ := Option.map_eq_some_iff.mp ev
      have u := limits h
      by_cases endAt : i < r.stop
      · refine ⟨s,r,by simp,le_rfl,low,endAt,h,?_⟩
        rw [List.getElem?_append_left (by simp only [List.length_map,List.length_range,amount];omega)]
        rw [List.getElem?_map,List.getElem?_eq_getElem (by rw [List.length_range,amount];omega),
          List.getElem_range,Option.map_some]
      · obtain ⟨start,z,m,p,q,w,a,d⟩ := ih e (by omega)
        refine ⟨start,z,List.mem_cons_of_mem _ m,by omega,q,w,a,?_⟩
        rw [List.getElem?_append_right (by simp only [List.length_map,List.length_range,amount];omega),
          List.length_map,List.length_range,amount,show i-s-(r.stop-s) = i-r.stop by omega]
        exact d
    · contradiction

def tag := ("OBORO/BF16-unary-half-ulp-v1".toUTF8.push 0)
abbrev Image := ByteArray
def byte (z : Image) (pos : ℕ) := if h : pos < z.size then z[pos].toNat else 0
def read16 (z : Image) (pos : ℕ) := byte z pos + 256*byte z (pos+1)
def offset (z : Image) (n : ℕ) :=
  let p := tag.size + 4*n
  read16 z p + 65536*read16 z (p+2)
def first := tag.size + 28
def record (z : Image) (n : ℕ) : Run :=
  let p := first + 7*n
  let u := byte z (p+6)
  ⟨read16 z p,read16 z (p+2),read16 z (p+4),if u < 128 then (u : ℤ) else (u : ℤ)-256⟩
def records (z : Image) (i : ℕ) :=
  (List.range' (offset z i) (offset z (i+1)-offset z i)).map (record z)

def read (z : Image) (i : ℕ) : Option Range :=
  if offset z i < offset z (i+1) ∧ first+7*offset z (i+1) ≤ z.size then
    expand 0 (records z i)
  else none

def parse (z : Image) : Option (List Range) :=
  if z.extract 0 tag.size == tag && decide (offset z 0 = 0 ∧ first+7*offset z 6 = z.size) then
    (List.range 6).mapM (read z)
  else none

variable {z : Image} {ranges : List Range}

theorem header (h : parse z = some ranges) :
    z.extract 0 tag.size == tag ∧ offset z 0 = 0 ∧ first+7*offset z 6 = z.size ∧
    ranges.length = 6 ∧ ∀ i, i < 6 → ∃ xs, ranges[i]? = some xs ∧
      offset z i < offset z (i+1) ∧ first+7*offset z (i+1) ≤ z.size ∧
      expand 0 (records z i) = some xs := by
  rw [parse] at h
  split at h
  · rename_i e
    simp only [Bool.and_eq_true,decide_eq_true_eq] at e
    obtain ⟨eq,a⟩ := List.forall₂_iff_get.mp (RotaryWords.mapped h)
    rw [List.length_range] at eq
    refine ⟨e.1,e.2.1,e.2.2,eq.symm,fun i hi => ?_⟩
    have fit : i < ranges.length := by omega
    have ev := a i (by simpa only [List.length_range]) fit
    rw [List.get_eq_getElem,List.get_eq_getElem,List.getElem_range,read] at ev
    split at ev
    · rename_i c
      exact ⟨_,List.getElem?_eq_getElem fit,c.1,c.2,ev⟩
    · contradiction
  · contradiction

def code (op : Fin 3) (x : Word) := 2*op.val + x.val/32768
def mag (x : Word) := x.val%32768

def lookup (ranges : List Range) (op : Fin 3) (x : Word) : Entry := do
  let row ← ranges[code op x]?
  let e ← row[mag x]?
  e

theorem finite (x : Word) : mag x < cap ↔ exponent x ≠ 255 := by
  unfold mag cap exponent
  omega

theorem found (h : parse z = some ranges) (op : Fin 3) (x : Word)
    (ok : exponent x ≠ 255) :
    ∃ start r, r ∈ records z (code op x) ∧ start ≤ mag x ∧ mag x < r.stop ∧
      valid start r ∧ lookup ranges op x = cell r (mag x-start) := by
  have fit : code op x < 6 := by unfold code; omega
  obtain ⟨row,pos,_,_,e⟩ := (header h).2.2.2.2 _ fit
  obtain ⟨s,t,m,_,l,r,v,w⟩ := located e (Nat.zero_le _) ((finite x).mpr ok)
  refine ⟨s,t,m,l,r,v,?_⟩
  rw [Nat.sub_zero] at w
  simp only [lookup,pos,Option.bind_eq_bind,Option.bind_some,w]

theorem accepted (h : parse z = some ranges) (op : Fin 3) (x : Word)
    (ans : lookup ranges op x = some (a,b)) :
    exponent x ≠ 255 ∧ a ≤ b ∧ b < cap ∧ b-a ≤ 1 := by
  have fit : code op x < 6 := by unfold code; omega
  obtain ⟨row,pos,_,_,e⟩ := (header h).2.2.2.2 _ fit
  obtain ⟨_,len,m⟩ := coverage e
  simp only [lookup,pos,Option.bind_eq_bind,Option.bind_some,Option.bind_eq_some_iff] at ans
  obtain ⟨_,p,rfl⟩ := ans
  obtain ⟨l,r⟩ := List.getElem?_eq_some_iff.mp p
  exact ⟨(finite x).mp (by omega),m _ (List.getElem_mem l) _ _ r⟩

def silu (ranges : List Range) (x : Word) : Option Word :=
  (lookup ranges 2 x).map fun p => word (sign (negative x)+p.1)

theorem low (h : parse z = some ranges) (x y : Word)
    (ans : silu ranges x = some y) :
    exponent x ≠ 255 ∧ exponent y ≠ 255 ∧ negative y = negative x ∧
    ∃ high, lookup ranges 2 x = some (mag y,high) ∧ mag y ≤ high ∧ high ≤ mag y+1 := by
  obtain ⟨⟨a,b⟩,v,rfl⟩ := Option.map_eq_some_iff.mp ans
  have u := accepted h _ _ v
  have g : BinaryRounding.finite (negative x,a) = some (sign (negative x)+a) := by
    have ok : a < 32640 := u.2.1.trans_lt u.2.2.1
    simp only [BinaryRounding.finite,ite_eq_left ok]
  obtain ⟨eq,f,n,m⟩ := AttentionDot.packed g
  have e : mag (word (sign (negative x)+a)) = a := by rw [mag,eq];exact m
  refine ⟨u.1,f,n,b,?_⟩
  simp only [e]
  exact ⟨v,u.2.1,by omega⟩

def exp (ranges : List Range) := lookup ranges 0

def cached (ranges : List Range) := ranges.map List.toArray

def get (rs : List (Array Entry)) (op : Fin 3) (x : Word) : Entry := do
  let row ← rs[code op x]?
  let e ← row[mag x]?
  e

theorem same (ranges : List Range) (op : Fin 3) (x : Word) :
    get (cached ranges) op x = lookup ranges op x := by
  simp only [get,lookup,cached,List.getElem?_map]
  cases ranges[code op x]? <;> simp

theorem rejected (h : parse z = some ranges) (op : Fin 3) (x : Word)
    (bad : exponent x = 255) : lookup ranges op x = none := by
  cases e : lookup ranges op x with
  | none => rfl
  | some p => exact ((accepted h op x e).1 bad).elim

noncomputable def operators (rot : RotaryWords.Table) (ranges : List Range)
    (rms : ProjectionBlock.Vec → EmbeddingPaths.Row → Option ProjectionBlock.Vec) :=
  CausalHeads.ops rot (exp ranges) rms (silu ranges)

end
end UnaryRuns
