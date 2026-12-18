import RmsWord
import UnaryRuns

/-! Indexed public BF16. Compute the candidate once and reject
a failed check. Do not select any other one-ULP representative. -/
namespace RmsRow
open Bf16Grid (Word value exponent)
open RmsGrid RmsDivision RmsWord RmsEndpoint
open ProjectionBlock (Vec)
noncomputable section
set_option maxHeartbeats 850000
set_option exponentiation.threshold 1600
set_option maxRecDepth 8192

variable {xs gs ys : Vec} {u : FloatBits}

def finite (xs : Vec) := xs.all fun x => exponent x != 255

def valid (u : FloatBits) (xs gs : Vec) : Bool :=
  0 < u.val && u.val < 0x7f800000 && 0 < xs.length && xs.length ≤ 16384 &&
    gs.length == xs.length && finite xs && finite gs

def words (xs gs : Vec) (d : ℕ) := (xs.zip gs).map fun (x,g) => candidate d x g
def checked (r : List ℕ) (xs gs : Vec) (d : ℕ) :=
  (xs.zip gs).all (fun (x,g) => verdict r xs.length x g (candidate d x g))
def admitted (u : FloatBits) (xs gs : Vec) (d : ℕ) :=
  ∀ p ∈ xs.zip gs, accepts (denom u xs) xs.length p.1 p.2 (candidate d p.1 p.2)

def run (u : FloatBits) (xs gs : Vec) : Option Vec :=
  if valid u xs gs then
    match build u xs with
    | none => none
    | some (r,_) =>
      let d := divisor u xs
      if checked r xs gs d then some (words xs gs d) else none
  else none

theorem shape : valid u xs gs = true ↔
    allowed u ∧ within xs ∧ gs.length = xs.length ∧ ∀ g ∈ gs, exponent g ≠ 255 := by
  simp only [valid,finite,allowed,within,Bool.and_eq_true,decide_eq_true_eq,
    beq_iff_eq,List.all_eq_true,bne_iff_ne]
  tauto

def result (u : FloatBits) (xs gs ys : Vec) :=
  valid u xs gs = true ∧ admitted u xs gs (divisor u xs) ∧ ys = words xs gs (divisor u xs)

theorem conditional {p : Prop} {b : Bool} (h : b = true ↔ p) (x y : Vec) :
    (if b then some x else none) = some y ↔ p ∧ y = x := by
  rw [← h]
  cases b <;> simp [eq_comm]


theorem agree (ok : valid u xs gs = true) :
    ∃ r, build u xs = some (r,MagnitudeWords.zeros 10) ∧
    (checked r xs gs (divisor u xs) = true ↔ admitted u xs gs (divisor u xs)) := by
  obtain ⟨a,h,_,e⟩ := shape.mp ok
  obtain ⟨r,b,_,v⟩ := RmsEndpoint.exact a h
  refine ⟨r,b,?_⟩
  rw [checked,admitted,List.all_eq_true]
  refine forall_congr' fun ⟨x,g⟩ => forall_congr' fun m => ?_
  obtain ⟨x0,g0⟩ := List.of_mem_zip m
  have c := RmsWord.word a h (h.2.2 x x0) (e g g0)
  exact v x x0 g _ (e g g0) c.2.1

theorem exact : run u xs gs = some ys ↔ result u xs gs ys := by
  by_cases ok : valid u xs gs = true
  · obtain ⟨r,b,t⟩ := agree ok
    rw [run,ite_eq_left ok,b,result,and_iff_right ok]
    exact conditional t (words xs gs (divisor u xs)) ys
  rw [run,ite_eq_right ok,result]
  exact ⟨by nofun,fun t => (ok t.1).elim⟩

theorem mapped {A B : Type} {ps : List A} {x : A} {y : B} (f : A → B)
    (m : (x,y) ∈ ps.zip (ps.map f)) : y = f x := by
  induction ps with
  | nil => simp at m
  | cons a ps ih =>
    rw [List.map_cons,List.zip_cons_cons,List.mem_cons] at m
    rcases m with e | e
    · cases e; rfl
    exact ih e

theorem served (h : run u xs gs = some ys) :
    ys.length = xs.length ∧
    ∀ x g y, ((x,g),y) ∈ (xs.zip gs).zip ys →
    y = candidate (divisor u xs) x g ∧
    exponent y ≠ 255 ∧ accepts (denom u xs) xs.length x g y := by
  obtain ⟨ok,v,rfl⟩ := exact.mp h
  obtain ⟨a,l,t,e⟩ := shape.mp ok
  refine ⟨by simp [words,t],?_⟩
  intro x g y m
  have pair := (List.of_mem_zip m).1
  obtain ⟨i,j⟩ := List.of_mem_zip pair
  have eq : y = candidate (divisor u xs) x g :=
    mapped (ps := xs.zip gs) (fun p => candidate (divisor u xs) p.1 p.2) m
  have c := RmsWord.word a l (l.2.2 x i) (e g j)
  subst y
  exact ⟨rfl,c.2.1,v (x,g) pair⟩

def norm (xs : Vec) (gamma : EmbeddingPaths.Row) :=
  run 0x3727c5ac xs (List.ofFn gamma)

def operators (rot : RotaryWords.Table) (ranges : List UnaryRuns.Range) :=
  UnaryRuns.operators rot ranges norm

theorem concrete (rot : RotaryWords.Table) (ranges : List UnaryRuns.Range)
    (xs : Vec) (gamma : EmbeddingPaths.Row) :
    (operators rot ranges).rms xs gamma = some ys ↔
      result 0x3727c5ac xs (List.ofFn gamma) ys :=
  exact

end
end RmsRow
