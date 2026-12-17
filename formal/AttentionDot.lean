import MagnitudeRound
import ScaledScore
import ProjectionBlock

/-! Exact inner products for grouped-query attention. Model the four
running sums for scores and the zero-skipping loop for values. -/
namespace AttentionDot
open Bf16Grid (Word value exponent rounded negative)
open BinaryRounding (sign finite)
open TensorRows (word)
open RoundedTree (Tree height total)
noncomputable section

set_option maxHeartbeats 850000
set_option exponentiation.threshold 800
set_option maxRecDepth 8192

abbrev Pair := Word × Word
abbrev Four := Tree × Tree × Tree × Tree
def zero := Tree.term 0
def product (p : Pair) : ℤ := value p.1 * value p.2
def sum (xs : List Pair) := (xs.map product).sum
def add (t : Tree) (p : Pair) : Tree := .add t (.term (product p))

def values (t : Tree) : List Pair → Tree
  | [] => t
  | p :: ps => values (if p.1.val = 0 then t else add t p) ps

theorem skip (p : Pair) (h : p.1.val = 0) : product p = 0 := by
  have eq : p.1 = 0 := Fin.ext h
  rw [product,eq]
  have z : value 0 = 0 := by decide
  rw [z,zero_mul]

theorem valueLoop (t : Tree) (ps : List Pair) :
    total (values t ps) = total t + sum ps ∧ height (values t ps) ≤ height t + ps.length := by
  induction ps generalizing t with
  | nil => simp [values,sum]
  | cons p ps ih =>
    rw [values]
    split
    · rename_i h
      simpa [sum,skip p h,Nat.add_assoc] using
        And.intro (ih t).1 ((ih t).2.trans (Nat.le_succ _))
    · obtain ⟨eq,a⟩ := ih (add t p)
      simp only [add,total,height,Nat.max_zero] at eq a ⊢
      refine ⟨?_,by rw [List.length_cons]; omega⟩
      rw [eq,sum,sum,List.map_cons,List.sum_cons,add_assoc]

def four (t : Four) : List Pair → Four
  | a :: b :: c :: d :: ps =>
    four (add t.1 a,add t.2.1 b,add t.2.2.1 c,add t.2.2.2 d) ps
  | _ => t

def join (t : Four) : Tree := .add (.add t.1 t.2.1) (.add t.2.2.1 t.2.2.2)

theorem scoreLoop (t : Four) (ps : List Pair) (h : ps.length%4 = 0) :
    total (join (four t ps)) = total (join t) + sum ps ∧
    height (join (four t ps)) ≤ height (join t) + ps.length/4 := by
  induction t, ps using four.induct with
  | case1 t a b c d ps ih =>
    rw [four]
    simp only [List.length_cons] at h ⊢
    obtain ⟨eq,le⟩ := ih (by omega)
    constructor
    · rw [eq,sum,sum]
      simp only [join,add,total,List.map_cons,List.sum_cons]
      ring
    · simp only [join,add,height,Nat.max_zero,max_add_add_right] at le ⊢
      omega
  | case2 l t h' =>
    match l with
    | [] => simp [four,sum]
    | [_] | [_,_] | [_,_,_] => simp at h
    | _::_::_::_::_ => exact (h' _ _ _ _ _ rfl).elim

def score (ps : List Pair) := join (four (zero,zero,zero,zero) ps)
def tree (qk : Bool) (ps : List Pair) := if qk then score ps else values zero ps

def valid (qk : Bool) (ps : List Pair) :=
  (if qk then ps.length = 128 else 0 < ps.length ∧ ps.length ≤ 1024) ∧
  ∀ p ∈ ps, exponent p.1 ≠ 255 ∧ exponent p.2 ≠ 255

theorem limits {qk : Bool} {ps : List Pair} (h : valid qk ps) :
    total (tree qk ps) = sum ps ∧ height (tree qk ps) ≤ ps.length ∧
    0 < ps.length ∧ ps.length ≤ 1024 := by
  have a := h.1
  cases qk
  · have b := valueLoop zero ps
    simp [tree,zero,total,height] at a b ⊢
    exact ⟨b.1,b.2,a⟩
  · change ps.length = 128 at a
    obtain ⟨b,c⟩ := scoreLoop (zero,zero,zero,zero) ps (by rw [a])
    change total (score ps) = _ at b
    change height (score ps) ≤ _ at c
    have d : total (join (zero,zero,zero,zero)) = 0 := by decide
    have e : height (join (zero,zero,zero,zero)) = 2 := by decide
    rw [d,zero_add] at b
    rw [e] at c
    change total (score ps) = _ ∧ height (score ps) ≤ _ ∧ _
    exact ⟨b,by omega,by omega,by omega⟩

def compute (qk profile : Bool) (ps : List Pair) :=
  (MagnitudeRound.run (ps.map (fun p => DotWindow.product p.1 p.2)) profile).map
    (CertifiedWord.resolve (tree qk ps) ps.length)

theorem exactDot {qk : Bool} {ps : List Pair} (h : valid qk ps) (profile : Bool) :
    compute qk profile ps = some (rounded (sum ps)) := by
  obtain ⟨e,depth,pos,size⟩ := limits h
  exact (MagnitudeRound.resolve _ ps h.2 pos (by omega) depth profile e).trans
    (congrArg (fun z => some (rounded z)) e)

def dot (xs ys : List Word) : Option Word :=
  if xs.length = ys.length then (rounded (sum (xs.zip ys))).map word else none

theorem checked {qk : Bool} {xs ys : List Word} (len : xs.length = ys.length)
    (h : valid qk (xs.zip ys)) (profile : Bool) :
    (compute qk profile (xs.zip ys)).map (fun r => r.map word) = some (dot xs ys) := by
  rw [exactDot h,dot,ite_eq_left len,Option.map_some]

theorem packed {a : Bool × ℕ} {u : ℕ} (h : finite a = some u) :
    (word u).val = u ∧ exponent (word u) ≠ 255 ∧
    negative (word u) = a.1 ∧ u%32768 = a.2 := by
  rcases a with ⟨b,k⟩
  simp only [finite,sign] at h
  unfold exponent negative word
  simp only
  cases b <;> simp at h ⊢ <;> omega

theorem finiteDot {xs ys : List Word} {z : Word} (ev : dot xs ys = some z) :
    exponent z ≠ 255 ∧ ∃ v, rounded (sum (xs.zip ys)) = some v ∧ z.val = v := by
  rw [dot] at ev
  split at ev
  · obtain ⟨u,h,rfl⟩ := Option.map_eq_some_iff.mp ev
    exact ⟨(packed h).2.1,_,h,(packed h).1⟩
  · contradiction

def scale (x : Word) : Word :=
  word (sign (negative x) + (ScaledScore.scaled ⟨x.val%32768,by omega⟩ 128).2)

theorem signedScale (x : Word) (ok : exponent x ≠ 255) :
    negative (scale x) = negative x ∧ exponent (scale x) ≠ 255 ∧
    ∀ i, i < (scale x).val%32768 ↔
      (ScaledScore.middle i : ℝ)/2 < (value x).natAbs / Real.sqrt 128 ∨
      ((value x).natAbs : ℝ) / Real.sqrt 128 = (ScaledScore.middle i : ℝ)/2 ∧ i % 2 = 1 := by
  have fit := (ScaledScore.rounds x ok (by decide : 0 < 128)).2.2.2
  have t := ScaledScore.table x
  have ev : finite (ScaledScore.scaled x 128) = some (scale x).val := by
    have e : finite (ScaledScore.scaled x 128) = some
        (sign (negative x) + (ScaledScore.scaled ⟨x.val%32768,by omega⟩ 128).2) := by
      rw [finite,ite_eq_left fit,t]
    exact e.trans (congrArg some (packed e).1.symm)
  obtain ⟨_,f,g,r⟩ := packed ev
  have narrow : word (scale x).val = scale x := Fin.ext (Nat.mod_eq_of_lt (scale x).isLt)
  rw [narrow] at f g
  exact ⟨g,f,fun i => by
    rw [r]
    exact ScaledScore.correct x ok (by decide : 0 < 128) i⟩

end
end AttentionDot
